"""Turn a price history into a table the model can learn from.

The forecast for UK day D is made on the morning of D-1, when the last COMPLETE day of prices is D-2. So every
feature for a target hour t uses only prices at least 48 hours before t. This one rule (shift by 48 hours) is what
stops the model from peeking at the future: the same code builds the training table and the live forecast.
"""
import holidays
import numpy as np
import pandas as pd

TZ = "Europe/London"
LAG = 48                              # hours between the newest price we may use and the hour being forecast
FEATURES = ["hour", "weekday", "month", "is_holiday", "lag_2d", "lag_3d", "lag_7d",
            "mean_7d", "std_7d", "mean_24h", "same_hour_7d"]


def _uk_holidays(years):
    return holidays.country_holidays("GB", subdiv="ENG", years=list(years))


def build_table(price, last_day=None):
    """One row per hour: the features (what we know at forecast time) and `y`, the real price (NaN if unknown).

    price: Series of hourly prices indexed by UTC time. last_day: extend the table to cover this UK date, so the
    hours of a day that has not happened yet can be forecast."""
    price = price.sort_index()
    end = price.index.max()
    if last_day is not None:
        day_end = pd.Timestamp(last_day).tz_localize(TZ) + pd.Timedelta(days=2)
        end = max(end, day_end.tz_convert("UTC"))
    full = price.reindex(pd.date_range(price.index.min(), end.floor("h"), freq="h", tz="UTC"))
    past = full.shift(LAG)                                   # prices we are allowed to use for each hour
    shifts = pd.concat([full.shift(LAG + 24 * k) for k in range(7)], axis=1)
    local = full.index.tz_convert(TZ)
    hol = _uk_holidays(set(local.year))
    tab = pd.DataFrame({
        "hour": local.hour, "weekday": local.weekday, "month": local.month,
        "is_holiday": [int(d in hol) for d in local.date],
        "lag_2d": past, "lag_3d": full.shift(LAG + 24), "lag_7d": full.shift(168),
        "mean_7d": past.rolling(168, min_periods=100).mean(),
        "std_7d": past.rolling(168, min_periods=100).std(),
        "mean_24h": past.rolling(24, min_periods=16).mean(),
        "same_hour_7d": shifts.mean(axis=1, skipna=True).where(shifts.notna().sum(axis=1) >= 4),
        "y": full,
    }, index=full.index)
    tab["local_date"] = local.tz_localize(None).normalize()      # the UK calendar day each hour belongs to
    return tab
