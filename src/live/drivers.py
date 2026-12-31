"""Wind, solar and demand history from Elexon, to explain price surprises (not to predict prices).

These are ACTUAL outturn figures, known only after the hour. They are used to describe what the grid looked like when
the price surprised the forecast. They must never be used as inputs to a forecast made the day before: that would be
peeking. (A forecast input would use the day-ahead forecasts of wind and demand instead, which are published the evening
before; that is a separate, later step.)

What the real API does (checked with `python -m src.live.elexon --probe-drivers`):
  * /generation/actual/per-type/wind-and-solar  takes from/to, at most 7 days per call, back to at least 2018.
    Records: startTime, psrType (Wind Onshore, Wind Offshore, Solar), quantity in MW, half-hourly.
  * /demand/outturn IGNORES from/to (it returns the latest records). Use settlementDateFrom/settlementDateTo (UK dates).
    Records: startTime, initialTransmissionSystemDemandOutturn in MW, half-hourly.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .elexon import _get, _iso, _utc
from .features import TZ

ROOT = Path(__file__).resolve().parents[2]
DRIVERS_FILE = ROOT / "data" / "drivers_hourly.csv"
WIND_PATH = "/generation/actual/per-type/wind-and-solar"
DEMAND_PATH = "/demand/outturn"
CHUNK_DAYS = 6                      # the API allows 7 days inclusive; 6 leaves a safety margin


def _data(payload):
    return (payload.get("data") if isinstance(payload, dict) else payload) or []


def fetch_wind_solar(start, end, session=None, chunk_days=CHUNK_DAYS):
    """Hourly wind and solar output in MW (UTC index). wind = onshore + offshore."""
    session = session or requests.Session()
    start, end = _utc(start), _utc(end)
    rows, cursor = [], start
    while cursor < end:
        stop = min(cursor + pd.Timedelta(days=chunk_days), end)
        rows += _data(_get(session, WIND_PATH, {"from": _iso(cursor), "to": _iso(stop), "format": "json"}))
        cursor = stop
    cols = ["wind", "solar"]
    if not rows:
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], tz="UTC", name="time"))
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["startTime"], utc=True)
    df["quantity"] = pd.to_numeric(df["quantity"])
    df = df.sort_values("publishTime").drop_duplicates(["time", "psrType"], keep="last")      # keep the latest revision
    df["hour"] = df["time"].dt.floor("h")
    per_type = df.groupby(["hour", "psrType"])["quantity"].mean().unstack("psrType")
    wind_cols = [c for c in per_type.columns if str(c).startswith("Wind")]
    out = pd.DataFrame({"wind": per_type[wind_cols].sum(axis=1, min_count=1) if wind_cols else np.nan,
                        "solar": per_type["Solar"] if "Solar" in per_type.columns else np.nan})
    out.index.name = "time"
    return out


def fetch_demand(start, end, session=None, chunk_days=CHUNK_DAYS):
    """Hourly transmission-system demand outturn in MW (UTC index), as column load_actual."""
    session = session or requests.Session()
    first = _utc(start).tz_convert(TZ).normalize().tz_localize(None)
    last = _utc(end).tz_convert(TZ).normalize().tz_localize(None)
    rows, d = [], first
    while d <= last:
        e = min(d + pd.Timedelta(days=chunk_days - 1), last)
        rows += _data(_get(session, DEMAND_PATH, {"settlementDateFrom": f"{d:%Y-%m-%d}", "settlementDateTo": f"{e:%Y-%m-%d}",
                                                  "format": "json"}))
        d = e + pd.Timedelta(days=1)
    if not rows:
        return pd.DataFrame(columns=["load_actual"], index=pd.DatetimeIndex([], tz="UTC", name="time"))
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["startTime"], utc=True)
    df = df.sort_values("publishTime").drop_duplicates("time", keep="last")
    df["load_actual"] = pd.to_numeric(df["initialTransmissionSystemDemandOutturn"])
    out = df.groupby(df["time"].dt.floor("h"))[["load_actual"]].mean()
    out.index.name = "time"
    return out[(out.index >= _utc(start)) & (out.index <= _utc(end))]


def load_drivers(path=DRIVERS_FILE):
    df = pd.read_csv(path, parse_dates=["time"]).set_index("time")
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
    return df


def update_drivers(since, now, path=DRIVERS_FILE, session=None):
    """Download only what is new (re-reading the last 3 days, which can be revised) and save it."""
    path = Path(path)
    end = _utc(now).floor("h")
    old = load_drivers(path) if path.exists() else None
    start = _utc(since) if old is None else max(old.index.max() - pd.Timedelta(days=3), _utc(since))
    new = fetch_wind_solar(start, end, session).join(fetch_demand(start, end, session), how="outer")
    new = new[new.index < end]
    out = new if old is None else pd.concat([old[old.index < start], new])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.sort_index().round(1).to_csv(path)
    return out.sort_index()


def _usual_demand(load):
    """What demand normally is at this hour: the average of the same hour on the same kind of day (weekday or weekend)
    over the previous four weeks. Uses only earlier days, so it is a fair yardstick for the hour being studied."""
    d = load.dropna()
    local = d.index.tz_convert(TZ)
    weekend = np.asarray(local.weekday >= 5)
    hour = np.asarray(local.hour)
    out = pd.Series(np.nan, index=d.index)
    for flag, window in ((False, 20), (True, 8)):
        m = weekend == flag
        out[m] = d[m].groupby(hour[m]).transform(lambda x: x.shift(1).rolling(window, min_periods=window // 2).mean())
    return out.reindex(load.index)


def add_driver_columns(df, drivers):
    """Attach wind, solar, demand, wind relative to its own 30-day average, and demand's usual level to an hourly table."""
    d = drivers.sort_index()
    full = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="h", tz="UTC"))
    wind_norm = full["wind"].shift(1).rolling(720, min_periods=360).mean()          # previous 30 days, this hour excluded
    usual = _usual_demand(full["load_actual"])
    j = full.reindex(df.index)
    df = df.copy()
    df["wind"], df["solar"], df["load_actual"] = j["wind"], j["solar"], j["load_actual"]
    df["wind_vs_30d"] = (j["wind"] / wind_norm.reindex(df.index)).round(2)
    df["load_forecast"] = usual.reindex(df.index).round(0)                            # "usual level", see dashboard wording
    return df


def summarise(df):
    """One honest sentence worth of numbers: were unusually expensive hours also low-wind hours?"""
    ok = df[df["wind_vs_30d"].notna()]
    hi = ok[ok["flag"] & (ok["miss"] > 0)]
    if len(hi) < 10 or len(ok) < 1000:
        return None
    low = lambda x: float((x["wind_vs_30d"] < 0.7).mean())
    return {"high_flagged_hours": int(len(hi)), "low_wind_share_in_high_flagged": round(low(hi), 3),
            "low_wind_share_all": round(low(ok), 3)}
