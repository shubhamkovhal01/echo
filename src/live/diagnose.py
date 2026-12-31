"""Look at the downloaded prices and the backtest errors to find out why a forecast is bad.

    python -m src.live.diagnose
"""
import pandas as pd

from .pipeline import DATA_FILE, OUT_DIR, load_history


def main():
    h = load_history(DATA_FILE)
    p, v = h["price"], h["volume"]
    print(f"hours: {len(p):,}   {p.index.min():%Y-%m-%d} to {p.index.max():%Y-%m-%d}   "
          f"missing hours: {len(pd.date_range(p.index.min(), p.index.max(), freq='h')) - len(p):,}")
    print("\n== price distribution (all history) ==")
    print(p.describe(percentiles=[.01, .05, .5, .95, .99]).round(1).to_string())
    print("\n== by month, last 12 months: mean / median / std / min / max ==")
    m = p[p.index >= p.index.max() - pd.Timedelta(days=365)].groupby(lambda t: t.strftime("%Y-%m")).agg(["mean", "median", "std", "min", "max"]).round(1)
    print(m.to_string())
    print("\n== 12 highest hourly prices (time, price, traded volume) ==")
    print(h.nlargest(12, "price").round(1).to_string())
    print("\n== 8 lowest hourly prices ==")
    print(h.nsmallest(8, "price").round(1).to_string())
    print("\n== traded volume per hour ==")
    print(v.describe(percentiles=[.01, .05, .25, .5]).round(2).to_string())
    for lim in (1, 5, 20):
        small = h[v < lim]
        print(f"hours with volume < {lim}: {len(small):,}   of which price outside 0..300: {int(((small.price < 0) | (small.price > 300)).sum())}")
    day = (p - p.shift(24)).abs()
    print("\n== typical change vs same hour yesterday (median / 95th percentile / max), last 90 days ==")
    d = day[day.index >= day.index.max() - pd.Timedelta(days=90)]
    print(f"{d.median():.1f} / {d.quantile(.95):.1f} / {d.max():.1f}")
    bt = OUT_DIR / "backtest.csv"
    if bt.exists():
        b = pd.read_csv(bt, parse_dates=["time"]).set_index("time")
        b["err_model"], b["err_lag2d"] = (b["y"] - b["p50"]).abs(), (b["y"] - b["lag_2d"]).abs()
        print("\n== 12 biggest backtest misses (real price y vs our median p50 vs 2-days-ago) ==")
        print(b.nlargest(12, "err_model")[["y", "p10", "p50", "p90", "lag_2d"]].round(1).to_string())
        print("\n== mean error by month of backtest ==")
        print(b.groupby(lambda t: t.strftime("%Y-%m"))[["err_model", "err_lag2d"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()