"""The daily job: update prices, forecast tomorrow with a range, keep an honest record, score past forecasts.

Files written (all small CSV/JSON, committed to git so the dashboard can read them):
    data/mid_hourly.csv               hourly prices (UTC): the history the model learns from
    live_outputs/forecast_log.csv     every forecast ever issued, written ONCE per day and never edited afterwards
    live_outputs/forecast_latest.csv  the most recent forecast (what the dashboard shows as "tomorrow")
    live_outputs/scoreboard.csv       the log joined with the prices that actually happened
    live_outputs/live_metrics.json    accuracy of the live forecasts so far
    live_outputs/backtest.csv + backtest_metrics.json   a 'dress rehearsal' over the last 90 days, so numbers exist on day one
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .elexon import fetch_mid, hourly_price
from .features import TZ, build_table
from .analysis import run_analysis
from .drivers import DRIVERS_FILE, load_drivers, update_drivers
from .model import METHOD, TARGET_COVERAGE, backtest, evaluate, forecast_day, method_description

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "mid_hourly.csv"
OUT_DIR = ROOT / "live_outputs"
LOG_COLS = ["target_date", "issued_at", "time", "p10", "p50", "p90", "lag_2d", "lag_7d"]


def load_history(path=DATA_FILE):
    df = pd.read_csv(path, parse_dates=["time"]).set_index("time")
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
    return df


def update_history(since, now, path=DATA_FILE, session=None, fetch=fetch_mid):
    """Download only what is new (re-reading the last 3 days in case early figures were revised) and save it."""
    path = Path(path)
    end = pd.Timestamp(now).tz_convert("UTC").floor("h")
    old = load_history(path) if path.exists() else None
    start = pd.Timestamp(since, tz="UTC") if old is None else max(old.index.max() - pd.Timedelta(days=3), pd.Timestamp(since, tz="UTC"))
    new = hourly_price(fetch(start, end, session))
    new = new[new.index < end]                                   # the current hour is not finished yet
    out = new if old is None else pd.concat([old[old.index < start], new])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.sort_index().to_csv(path)
    return out.sort_index()


def _append_log(log_path, rows, force):
    log = pd.read_csv(log_path, parse_dates=["time"]) if log_path.exists() else pd.DataFrame(columns=LOG_COLS)
    day = rows["target_date"].iloc[0]
    if (log["target_date"].astype(str) == day).any():
        if not force:
            print(f"  forecast for {day} already in the log, keeping the original (use --force to replace)")
            return log
        log = log[log["target_date"].astype(str) != day]
    log = pd.concat([log, rows], ignore_index=True)
    log.to_csv(log_path, index=False)
    return log


def forecast_tomorrow(price, target_date, now, force=False):
    target = pd.Timestamp(target_date).normalize()
    need = (target - pd.Timedelta(days=1)).tz_localize(TZ).tz_convert("UTC") - pd.Timedelta(hours=1)
    if price.index.max() < need:
        raise RuntimeError(f"Price history ends {price.index.max()}, too old to forecast {target:%Y-%m-%d}. "
                           "Run the data update first.")
    table = build_table(price, last_day=target)
    day, shift = forecast_day(table, target)
    rows = pd.DataFrame({"target_date": f"{target:%Y-%m-%d}", "issued_at": pd.Timestamp(now).tz_convert("UTC").isoformat(timespec="seconds"),
                         "time": day.index, "p10": day["p10"].round(2).to_numpy(), "p50": day["p50"].round(2).to_numpy(),
                         "p90": day["p90"].round(2).to_numpy(), "lag_2d": day["lag_2d"].round(2).to_numpy(),
                         "lag_7d": day["lag_7d"].round(2).to_numpy()})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = _append_log(OUT_DIR / "forecast_log.csv", rows, force)
    latest = log[log["target_date"].astype(str) == f"{target:%Y-%m-%d}"]
    latest.to_csv(OUT_DIR / "forecast_latest.csv", index=False)
    return latest, float(shift)


def score_log(price):
    """Join every logged forecast with the price that really happened, and summarise the recent record."""
    log_path = OUT_DIR / "forecast_log.csv"
    if not log_path.exists():
        return None
    log = pd.read_csv(log_path, parse_dates=["time"])
    log["time"] = pd.DatetimeIndex(log["time"]).tz_convert("UTC") if log["time"].dt.tz is not None else log["time"].dt.tz_localize("UTC")
    sb = log.assign(actual=price.reindex(pd.DatetimeIndex(log["time"])).to_numpy())
    sb.to_csv(OUT_DIR / "scoreboard.csv", index=False)
    done = sb.dropna(subset=["actual", "lag_2d"])
    done = done[pd.to_datetime(done["target_date"]) > pd.to_datetime(done["target_date"]).max() - pd.Timedelta(days=30)]
    metrics = {"window_days": 30, "days_scored": int(done["target_date"].nunique()), "hours_scored": int(len(done)),
               "target_coverage": TARGET_COVERAGE}
    if len(done):
        metrics.update({
            "mae_model": float((done["actual"] - done["p50"]).abs().mean()),
            "mae_same_as_2d_ago": float((done["actual"] - done["lag_2d"]).abs().mean()),
            "coverage": float(((done["actual"] >= done["p10"]) & (done["actual"] <= done["p90"])).mean()),
            "mean_band_width": float((done["p90"] - done["p10"]).mean())})
    (OUT_DIR / "live_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def run_backtest(price, days=90):
    last = price.index.max().tz_convert(TZ).normalize().tz_localize(None) - pd.Timedelta(days=1)   # last complete day
    first = last - pd.Timedelta(days=days - 1)
    table = build_table(price)
    wf = backtest(table, first, last)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wf[["y", "p10", "p50", "p90", "lag_2d"]].round(2).rename_axis("time").to_csv(OUT_DIR / "backtest.csv")
    metrics = evaluate(wf)
    metrics.update({"first_day": f"{first:%Y-%m-%d}", "last_day": f"{last:%Y-%m-%d}"})
    (OUT_DIR / "backtest_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def run_daily(since="2022-01-01", now=None, target_date=None, offline=False, force=False, backtest_days=90,
              analysis=False, drivers=True, drivers_file=DRIVERS_FILE, session=None, fetch=fetch_mid, data_file=DATA_FILE):
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    hist = load_history(data_file) if offline else update_history(since, now, data_file, session, fetch)
    price = hist["price"]
    print(f"history: {len(price):,} hours, {price.index.min():%Y-%m-%d} to {price.index.max():%Y-%m-%d %H:%M} UTC")
    target = pd.Timestamp(target_date) if target_date else (now.tz_convert(TZ).normalize().tz_localize(None) + pd.Timedelta(days=1))
    latest, shift = forecast_tomorrow(price, target, now, force)
    print(f"forecast for {target:%a %d %b %Y}: median £{latest['p50'].mean():.0f} average, range +/- £{shift:.0f} "
          f"({METHOD})")
    live = score_log(price)
    bt = run_backtest(price, backtest_days) if backtest_days else None
    if analysis:
        drv = None
        if drivers:
            try:
                drv = update_drivers(since, now, drivers_file, session)
            except Exception as exc:                                  # wind/demand failing must not stop the daily forecast
                print(f"  WARNING: wind and demand not updated ({exc}); using what is saved")
                drv = load_drivers(drivers_file) if Path(drivers_file).exists() else None
        _, ev, am = run_analysis(price, drivers=drv)
        print(f"analysis: {len(ev)} unusual events since {am['first_day']}, overall {am['overall_gain_pct']}% closer than 'same as 2 days ago'")
    (OUT_DIR / "live_meta.json").write_text(json.dumps({
        "last_run": now.isoformat(timespec="seconds"), "target_date": f"{target:%Y-%m-%d}",
        "data_through": price.index.max().isoformat(), "range_half_width": round(shift, 2),
        "method": METHOD, "method_description": method_description(),
        "source": "Elexon Insights, Market Index Data (MID). Contains BMRS data (c) Elexon Limited copyright and database right."}, indent=2))
    return {"latest": latest, "live": live, "backtest": bt}
