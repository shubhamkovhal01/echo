"""Compare ways of forecasting on your real data and print one table.

    python -m src.live.experiment            # about 3 to 6 minutes

Each row is a full walk-forward over the last 90 days (every day forecast with only the information available
the day before). 'anchor' is what the model predicts a difference from; 'train days' is how far back it learns.
"""
import time

import pandas as pd

from .features import TZ, build_table
from .model import backtest, evaluate, walk_forward
from .pipeline import DATA_FILE, load_history

MODEL_SETUPS = (("mean_24h", 180), ("same_hour_7d", 180))          # the two best model setups from the first experiment
RULE_BASES = ("same_hour_7d", "lag_2d", "blend")


def main(days=90):
    price = load_history(DATA_FILE)["price"]
    table = build_table(price)
    last = price.index.max().tz_convert(TZ).normalize().tz_localize(None) - pd.Timedelta(days=1)
    first = last - pd.Timedelta(days=days - 1)
    rows = []

    def add(name, m):
        rows.append({"method": name, "MAE": m["mae_model"], "inside_80%": m["coverage_calibrated"], "band_width": m["mean_band_width"],
                     "pinball_avg": (m["pinball_p10"] + m["pinball_p50"] + m["pinball_p90"]) / 3})
    for base in RULE_BASES:
        for scaled in (False, True):
            for buckets in (False, True):
                add(f"rule {base} scaled={scaled} buckets={buckets}",
                    evaluate(backtest(table, first, last, method="rule", base=base, scaled=scaled, buckets=buckets)))
    print("  rules done")
    for anchor, td in MODEL_SETUPS:
        t0 = time.time()
        m = evaluate(walk_forward(table, first, last, refit_every=14, anchor=anchor, train_days=td))
        add(f"model anchor={anchor} train_days={td}", m)
        print(f"  model {anchor} done ({time.time() - t0:.0f}s)")
    out = pd.DataFrame(rows).sort_values("pinball_avg")
    print(f"\n== {days}-day walk-forward, {first:%Y-%m-%d} to {last:%Y-%m-%d} (best first, ranked by pinball loss, which scores the forecast AND its range) ==")
    print(out.round(2).to_string(index=False))
    print("\n== simple rules on the same days (no model) ==")
    print(f"same hour 2 days ago:        MAE {m['mae_same_as_2d_ago']:.1f}")
    print(f"same hour 7 days ago:        MAE {m['mae_same_as_7d_ago']:.1f}")
    print(f"avg of same hour, last 7d:   MAE {m['mae_avg_same_hour_last_7d']:.1f}")
    print("\nPick the top row whose inside_80% is close to 0.80; a narrower band is only better if it still holds about 80% of prices.")


if __name__ == "__main__":
    main()
