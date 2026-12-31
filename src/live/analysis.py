"""Study the live price history the way the 2019-2020 notebook studied the old one.

The notebook (stage 1) is where the method was developed on 2015-2020 data. This module applies the same idea to the
live Elexon Market Index history:

  1. Replay every past day exactly as the live job would have forecast it (only prices at least 48 hours old,
     range measured from the rule's own earlier errors). No hour is ever forecast with knowledge of its own day.
  2. Compare each real price with that forecast. The gap is the "miss".
  3. Flag an hour as unusual when its miss is much bigger than the typical miss of the previous four weeks.
  4. Group consecutive flagged hours into events.

Output goes to live_outputs/analysis/ in the same file layout as echo_outputs/ (hourly.csv, events.csv, metrics.json),
so the dashboard reads both with the same code.

    python -m src.live.analysis            # rebuild from data/mid_hourly.csv (no API calls)
"""
import argparse
import json
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

from .drivers import add_driver_columns, summarise
from .features import TZ, build_table
from .model import RULE_BASE, RULE_CAL_DAYS, backtest

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = ROOT / "live_outputs" / "analysis"
WARMUP_DAYS = 75              # the rule needs a week of lags plus ~60 days of its own errors before its range is meaningful
TYPICAL_WINDOW = 28 * 24      # "typical miss" = average absolute miss over the previous four weeks...
TYPICAL_LAG = 48              # ...ending 48 hours before the hour, so it is known when the forecast is made
MAX_FLAG_RATE = 0.03          # pick the flag bar so at most about 3% of hours are flagged (the 2020 study flagged 1-3%)
K_GRID = (2.5, 3, 3.5, 4, 5, 6, 8, 10)


def _flag_k(z):
    """Smallest bar on the grid that flags at most MAX_FLAG_RATE of hours."""
    a = z.abs().dropna()
    for k in K_GRID:
        if (a >= k).mean() <= MAX_FLAG_RATE:
            return float(k)
    return float(K_GRID[-1])


def _round25(x, floor):
    return float(max(floor, round(x / 25.0) * 25))


def build_analysis(price, drivers=None):
    """price: hourly Series (UTC index). drivers: optional hourly table of wind, solar and load_actual (explains surprises,
    never used to make the forecast). Returns (hourly, events, metrics)."""
    table = build_table(price)
    last = price.index.max().tz_convert(TZ).normalize().tz_localize(None) - pd.Timedelta(days=1)    # last complete day
    first = price.index.min().tz_convert(TZ).normalize().tz_localize(None) + pd.Timedelta(days=WARMUP_DAYS)
    if first >= last:
        raise ValueError("not enough history for the analysis (needs more than %d days)" % WARMUP_DAYS)
    wf = backtest(table, first, last)
    wf = wf[wf["y"].notna()]

    local = wf.index.tz_convert(TZ)
    hol = holidays.country_holidays("GB", subdiv="ENG", years=sorted(set(local.year)))
    df = pd.DataFrame({
        "price": wf["y"].to_numpy(), "hour": local.hour, "forecast": wf["p50"].to_numpy(),
        "p10": wf["p10"].to_numpy(), "p90": wf["p90"].to_numpy(), "lag_2d": wf["lag_2d"].to_numpy(),
        "weekday": local.day_name(), "bank_holiday": [hol.get(d, "") for d in local.date]}, index=wf.index)
    df["miss"] = df["price"] - df["forecast"]

    # typical miss: needs a complete hourly index so "previous four weeks" means weeks, even where an hour is missing
    absmiss = df["miss"].abs().reindex(pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC"))
    typical = absmiss.shift(TYPICAL_LAG).rolling(TYPICAL_WINDOW, min_periods=TYPICAL_WINDOW // 2).mean()
    df["typical"] = typical.reindex(df.index)
    df["z"] = df["miss"] / df["typical"]
    k = _flag_k(df["z"])
    df["flag"] = df["z"].abs() >= k
    df = df.dropna(subset=["forecast"])
    if drivers is not None and len(drivers):
        df = add_driver_columns(df, drivers)
    else:
        for c in ("load_actual", "load_forecast", "wind", "solar", "wind_vs_30d"):
            df[c] = np.nan                                                # wind and demand not connected

    events = _events(df)
    metrics = _metrics(df, events, k)
    return df, events, metrics


def _events(df):
    f = df[df["flag"]]
    if f.empty:
        return pd.DataFrame(columns=["start", "end", "flagged_hours", "biggest_miss", "avg_wind_vs_30d", "avg_load",
                                     "weekday", "bank_holiday", "direction"])
    new_run = f.index.to_series().diff() != pd.Timedelta(hours=1)
    rows = []
    for _, g in f.groupby(new_run.cumsum().to_numpy()):
        big = g.loc[g["miss"].abs().idxmax()]
        rows.append({"start": g.index.min(), "end": g.index.max(), "flagged_hours": len(g),
                     "biggest_miss": round(float(big["miss"]), 1), "avg_wind_vs_30d": round(float(g["wind_vs_30d"].mean()), 2) if g["wind_vs_30d"].notna().any() else np.nan,
                     "avg_load": round(float(g["load_actual"].mean()), 0) if g["load_actual"].notna().any() else np.nan,
                     "weekday": g.iloc[0]["weekday"], "bank_holiday": g.iloc[0]["bank_holiday"],
                     "direction": "above forecast" if big["miss"] > 0 else "below forecast"})
    return pd.DataFrame(rows)


def _metrics(df, events, k):
    years = {}
    for y, g in df.groupby(df.index.tz_convert(TZ).year):
        miss = g["miss"].abs().mean()
        base = (g["price"] - g["lag_2d"]).abs().mean()
        years[str(y)] = {"model_mae": round(float(miss), 2), "yesterday_mae": round(float(base), 2),
                         "bias": round(float(g["miss"].mean()), 2), "flag_rate": round(float(g["flag"].mean()), 4),
                         "coverage": round(float(((g["price"] >= g["p10"]) & (g["price"] <= g["p90"])).mean()), 3),
                         "hours": int(len(g))}
    last_year, last_day = max(years), df.index.max().tz_convert(TZ)
    if last_day.month < 12 or last_day.day < 28:
        years[last_year]["note"] = f"to {last_day:%d %B}"
    if len(events):
        m = events["biggest_miss"].abs()
        bars = [_round25(m.quantile(0.5), 50), _round25(m.quantile(0.9), 100)]
        bars[1] = max(bars[1], bars[0] + 25)
    else:
        bars = [50, 100]
    gain = (1 - df["miss"].abs().mean() / (df["price"] - df["lag_2d"]).abs().mean()) * 100
    base = {"same_hour_7d": "average price at that hour over the previous 7 days", "lag_2d": "price at that hour 2 days earlier",
            "blend": "average of the price 2 days earlier and the 7-day average at that hour"}[RULE_BASE]
    return {
        "model": f"Simple rule: {base}. Range: 10th to 90th percentile of the rule's own errors over the last {RULE_CAL_DAYS} days.",
        "features": ["price at that hour 2 days earlier", "average price at that hour over the previous 7 days"],
        "flag_bar_k": k,
        "flag_rule": (f"an hour is flagged when its miss is at least {k:g} times the typical miss of the previous four weeks "
                      f"(the bar is the smallest of {', '.join(f'{x:g}' for x in K_GRID)} that flags at most "
                      f"{MAX_FLAG_RATE * 100:.0f}% of hours)."),
        "forecast_label": "Our forecast", "baseline_label": "same as 2 days ago",
        "size_bars": bars, "overall_gain_pct": round(float(gain), 1),
        "demand_reference": "its usual level for that hour", "demand_expect_label": "Usual level for that hour",
        "drivers": summarise(df),
        "first_day": f"{df.index.min().tz_convert(TZ):%Y-%m-%d}", "last_day": f"{df.index.max().tz_convert(TZ):%Y-%m-%d}",
        **years}


def run_analysis(price, out_dir=ANALYSIS_DIR, drivers=None):
    df, events, metrics = build_analysis(price, drivers)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["price", "hour", "forecast", "p10", "p90", "miss", "typical", "z", "flag", "weekday", "bank_holiday",
            "load_actual", "load_forecast", "wind", "solar", "wind_vs_30d"]
    df[cols].round({"price": 2, "forecast": 2, "p10": 2, "p90": 2, "miss": 2, "typical": 2, "z": 2}) \
        .rename_axis("time").to_csv(out / "hourly.csv")
    events.to_csv(out / "events.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return df, events, metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(ROOT / "data" / "mid_hourly.csv"))
    args = ap.parse_args()
    from .pipeline import load_history
    from .drivers import DRIVERS_FILE, load_drivers
    drv = load_drivers() if DRIVERS_FILE.exists() else None
    print("wind and demand:", "connected" if drv is not None else "not downloaded yet (run python run_live.py)")
    df, ev, m = run_analysis(load_history(args.data)["price"], drivers=drv)
    print(f"{len(df):,} hours, {m['first_day']} to {m['last_day']}; flag bar k={m['flag_bar_k']:g}, "
          f"{int(df['flag'].sum())} flagged hours in {len(ev)} events; overall {m['overall_gain_pct']}% closer than 'same as 2 days ago'")
    if m.get("drivers"):
        dv = m["drivers"]
        print(f"  unusually expensive hours: {dv['high_flagged_hours']}; with wind below 70% of normal: "
              f"{dv['low_wind_share_in_high_flagged'] * 100:.0f}% (all hours: {dv['low_wind_share_all'] * 100:.0f}%)")
    for y in sorted(k for k in m if k.isdigit()):
        v = m[y]
        print(f"  {y}: error £{v['model_mae']:.1f} vs £{v['yesterday_mae']:.1f}, bias {v['bias']:+.1f}, "
              f"inside range {v['coverage'] * 100:.0f}%, flagged {v['flag_rate'] * 100:.1f}%")
