"""Forecast with a range: three gradient-boosting models (10th, 50th and 90th percentile), then a calibration step.

Quantile regression learns "the price will be below this value 10% of the time". The 10th to 90th percentile band
should therefore contain the real price about 80% of the time, but in practice raw bands are usually too narrow.
Conformal calibration fixes that: look at recent days the model did not train on, measure how far real prices fell
outside the band, and widen the band by the amount that would have made coverage right.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import FEATURES

QUANTILES = (0.1, 0.5, 0.9)
TARGET_COVERAGE = 0.8                 # the band is 10th to 90th percentile
TRAIN_DAYS, CAL_DAYS, MIN_TRAIN_ROWS = 730, 45, 2000
# What the model predicts: the price itself ("none") or its DIFFERENCE from a recent level that the model is handed.
# Predicting a difference stops the forecast from lagging behind when the whole market jumps to a new level.
ANCHOR = "none"                       # one of: none, lag_2d, same_hour_7d, mean_24h, mean_7d


def anchor_values(rows, anchor):
    return 0.0 if anchor == "none" else rows[anchor]


def fit_models(X, y):
    return {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=250, learning_rate=0.05,
                                             max_leaf_nodes=15, min_samples_leaf=30, random_state=0).fit(X, y)
            for q in QUANTILES}


def raw_band(models, X):
    """Predictions for each quantile, sorted per row so the low value never exceeds the high one."""
    p = np.column_stack([models[q].predict(X) for q in QUANTILES])
    return np.sort(p, axis=1)


def conformal_shift(lo, hi, y, target=TARGET_COVERAGE):
    """How much to widen the band on each side so that ~`target` of calibration prices fall inside it."""
    scores = np.maximum(lo - y, y - hi)                     # <0 when the price was inside the band
    n = len(scores)
    return float(np.quantile(scores, min(1.0, target * (1 + 1 / n)))) if n else 0.0


def train_and_calibrate(table, last_known_date, train_days=TRAIN_DAYS, cal_days=CAL_DAYS, anchor=None):
    anchor = ANCHOR if anchor is None else anchor
    """Fit on older days, calibrate on the most recent `cal_days` days whose prices are already known."""
    last_known_date = pd.Timestamp(last_known_date).normalize()
    need = ["lag_2d"] + ([] if anchor == "none" else [anchor])
    known = table[(table["local_date"] <= last_known_date) & table["y"].notna()].dropna(subset=need)
    cal_start = last_known_date - pd.Timedelta(days=cal_days - 1)
    train_start = cal_start - pd.Timedelta(days=train_days)
    cal_mask = (known["local_date"] >= cal_start).to_numpy()
    train_mask = (~cal_mask) & (known["local_date"] >= train_start).to_numpy()
    train, cal = known[train_mask], known[cal_mask]
    if len(train) < MIN_TRAIN_ROWS or len(cal) < 100:
        raise ValueError(f"Not enough history to train: {len(train)} training rows, {len(cal)} calibration rows")
    models = fit_models(train[FEATURES], train["y"] - anchor_values(train, anchor))
    c = raw_band(models, cal[FEATURES])
    return models, conformal_shift(c[:, 0], c[:, 2], (cal["y"] - anchor_values(cal, anchor)).to_numpy())


def predict_day(models, shift, table, day, anchor=None):
    anchor = ANCHOR if anchor is None else anchor
    rows = table[table["local_date"] == pd.Timestamp(day).normalize()]
    b = raw_band(models, rows[FEATURES]) + np.asarray(anchor_values(rows, anchor)).reshape(-1, 1)
    return pd.DataFrame({"p10_raw": b[:, 0], "p50": b[:, 1], "p90_raw": b[:, 2],
                         "p10": b[:, 0] - shift, "p90": b[:, 2] + shift,
                         "lag_2d": rows["lag_2d"], "lag_7d": rows["lag_7d"], "same_hour_7d": rows["same_hour_7d"],
                         "y": rows["y"]}, index=rows.index)


def walk_forward(table, first_test_day, last_test_day, refit_every=7, anchor=None, **kw):
    """Pretend to forecast each past day exactly as the live job would, using only what was known then."""
    out, day = [], pd.Timestamp(first_test_day)
    while day <= pd.Timestamp(last_test_day):
        models, shift = train_and_calibrate(table, (day - pd.Timedelta(days=2)), anchor=anchor, **kw)
        for k in range(refit_every):
            d = day + pd.Timedelta(days=k)
            if d > pd.Timestamp(last_test_day):
                break
            out.append(predict_day(models, shift, table, d, anchor))
        day += pd.Timedelta(days=refit_every)
    return pd.concat(out)


def pinball(y, q_pred, q):
    e = y - q_pred
    return float(np.mean(np.maximum(q * e, (q - 1) * e)))


def evaluate(wf):
    """Accuracy of the median, and how often the real price fell inside the band (before and after calibration)."""
    d = wf.dropna(subset=["y", "p50", "lag_2d"])
    inside = lambda lo, hi: float(((d["y"] >= lo) & (d["y"] <= hi)).mean())
    return {
        "hours": int(len(d)), "days": int(d.index.normalize().nunique()),
        "mae_model": float((d["y"] - d["p50"]).abs().mean()),
        "mae_same_as_2d_ago": float((d["y"] - d["lag_2d"]).abs().mean()),
        "mae_same_as_7d_ago": float((d["y"] - d["lag_7d"]).abs().mean()) if d["lag_7d"].notna().all() else None,
        "mae_avg_same_hour_last_7d": float((d["y"] - d["same_hour_7d"]).abs().mean()) if d["same_hour_7d"].notna().all() else None,
        "coverage_raw": inside(d["p10_raw"], d["p90_raw"]), "coverage_calibrated": inside(d["p10"], d["p90"]),
        "target_coverage": TARGET_COVERAGE, "mean_band_width": float((d["p90"] - d["p10"]).mean()),
        "pinball_p10": pinball(d["y"], d["p10"], 0.1), "pinball_p50": pinball(d["y"], d["p50"], 0.5),
        "pinball_p90": pinball(d["y"], d["p90"], 0.9),
    }


# ---- the simple-rule forecast with a range built from the rule's own recent errors ------------------------------
# Why this exists: on real 2026 prices the gradient-boosting models were WORSE than simple rules (see experiment.py),
# because past prices alone carry little extra signal and the models mostly add noise. A rule plus an honestly
# measured range is more accurate and just as useful. The model code above stays for when better inputs
# (wind and demand forecasts) are added.
METHOD = "rule"                       # "rule" or "model"
RULE_BASE = "blend"                   # same_hour_7d | lag_2d | blend
RULE_SCALED = False                   # True: errors are measured relative to recent volatility (std_7d)
RULE_BUCKETS = True                   # separate ranges for night / day / evening-peak / late hours
RULE_CAL_DAYS = 60

HOUR_BUCKET = np.array([0] * 7 + [1] * 9 + [2] * 5 + [3] * 3)          # 00-06, 07-15, 16-20, 21-23 (UK local hour)


def rule_value(rows, base):
    return 0.5 * (rows["same_hour_7d"] + rows["lag_2d"]) if base == "blend" else rows[base]


def rule_day(table, day, base=None, scaled=None, buckets=None, cal_days=None):
    """Central forecast = the rule. Range = the rule's own 10th/90th percentile errors over the last `cal_days`
    days that were known when the forecast was made (day-2 and earlier)."""
    base, scaled = base or RULE_BASE, RULE_SCALED if scaled is None else scaled
    buckets, cal_days = RULE_BUCKETS if buckets is None else buckets, cal_days or RULE_CAL_DAYS
    day = pd.Timestamp(day).normalize()
    known_to = day - pd.Timedelta(days=2)
    cal = table[(table["local_date"] <= known_to) & (table["local_date"] > known_to - pd.Timedelta(days=cal_days)) & table["y"].notna()]
    cal = cal.assign(b=rule_value(cal, base)).dropna(subset=["b"])
    rows = table[table["local_date"] == day]
    b = rule_value(rows, base)
    s_cal, s_row = np.maximum(cal["std_7d"].fillna(10.0), 5.0), np.maximum(rows["std_7d"].fillna(10.0), 5.0)
    err = (cal["y"] - cal["b"]) / (s_cal if scaled else 1.0)
    lo, hi = np.zeros(len(rows)), np.zeros(len(rows))
    row_bucket, cal_bucket = HOUR_BUCKET[rows["hour"].to_numpy()], HOUR_BUCKET[cal["hour"].to_numpy()]
    for k in (range(4) if buckets else [None]):
        e = err[cal_bucket == k] if k is not None else err
        if len(e) < 60:
            e = err                                                        # too little data for this bucket
        q_lo, q_hi = np.quantile(e, [0.1, 0.9])
        sel = (row_bucket == k) if k is not None else np.ones(len(rows), bool)
        lo[sel], hi[sel] = q_lo, q_hi
    scale = s_row.to_numpy() if scaled else 1.0
    p50 = b.to_numpy()
    p10, p90 = np.minimum(p50, p50 + lo * scale), np.maximum(p50, p50 + hi * scale)
    return pd.DataFrame({"p10_raw": p10, "p50": p50, "p90_raw": p90, "p10": p10, "p90": p90, "lag_2d": rows["lag_2d"],
                         "lag_7d": rows["lag_7d"], "same_hour_7d": rows["same_hour_7d"], "y": rows["y"]}, index=rows.index)


def forecast_day(table, day, method=None):
    """One call for the live job: returns (hourly forecast table, half-width of the range as a single number)."""
    if (method or METHOD) == "rule":
        df = rule_day(table, day)
        return df, float((df["p90"] - df["p10"]).mean() / 2)
    models, shift = train_and_calibrate(table, pd.Timestamp(day) - pd.Timedelta(days=2))
    return predict_day(models, shift, table, day), shift


def backtest(table, first_day, last_day, method=None, **kw):
    """Replay every day in the range the way the live job would have forecast it."""
    if (method or METHOD) == "rule":
        return pd.concat([rule_day(table, d, **kw) for d in pd.date_range(first_day, last_day)])
    return walk_forward(table, first_day, last_day)


def method_description():
    if METHOD == "rule":
        base = {"same_hour_7d": "the average price at the same hour over the previous 7 days", "lag_2d": "the price at the same hour 2 days earlier",
                "blend": "the average of yesterday's and last week's prices at that hour"}[RULE_BASE]
        return (f"Central forecast: {base}. Likely range: the 10th to 90th percentile of this rule's own errors over the "
                f"last {RULE_CAL_DAYS} days, measured separately for night, day, evening-peak and late hours.")
    return "Gradient-boosting model with a calibrated 10th to 90th percentile range."