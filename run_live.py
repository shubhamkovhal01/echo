"""Daily live forecast: update prices, forecast tomorrow with a range, score past forecasts.

    python -m src.live.elexon --probe       # first time: check the API connection
    python run_live.py                      # run the full daily job (first run downloads history: a few minutes)
    python run_live.py --offline            # no download: reuse data/mid_hourly.csv
    python run_live.py --date 2026-01-15    # forecast a specific UK day instead of tomorrow
"""
import argparse

from src.live.pipeline import run_daily

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2022-01-01", help="how far back to download history on the first run")
    ap.add_argument("--date", help="UK date to forecast (default: tomorrow)")
    ap.add_argument("--offline", action="store_true", help="do not download, use the saved history")
    ap.add_argument("--force", action="store_true", help="replace today's logged forecast (normally it is kept)")
    ap.add_argument("--backtest-days", type=int, default=90, help="0 to skip the backtest")
    ap.add_argument("--no-analysis", action="store_true", help="skip rebuilding the past-prices analysis")
    ap.add_argument("--no-drivers", action="store_true", help="skip downloading wind and demand")
    a = ap.parse_args()
    run_daily(since=a.since, target_date=a.date, offline=a.offline, force=a.force, backtest_days=a.backtest_days,
              analysis=not a.no_analysis, drivers=not a.no_drivers)
