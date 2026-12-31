import json

import numpy as np
import pandas as pd
import pytest

from src.live import elexon, pipeline
from src.live.features import FEATURES, LAG, build_table
from tests.synth import FakeElexon, synthetic_prices

PRICE = synthetic_prices("2025-01-01", "2026-12-31 23:00")


def test_hourly_price_ignores_zero_volume_and_weights_by_volume():
    t = pd.Timestamp("2026-01-01 10:00", tz="UTC")
    half = pd.DataFrame({"time": [t, t, t + pd.Timedelta(minutes=30), t + pd.Timedelta(minutes=30)],
                         "provider": ["N2EXMIDP", "APXMIDP", "N2EXMIDP", "APXMIDP"],
                         "price": [100.0, 0.0, 110.0, 0.0], "volume": [10.0, 0.0, 30.0, 0.0]})
    h = elexon.hourly_price(half)
    assert len(h) == 1 and h["price"].iloc[0] == pytest.approx((1000 + 3300) / 40) and h["volume"].iloc[0] == 40
    assert elexon.hourly_price(half.assign(volume=0.0)).empty                      # no volume: no invented price


def test_fetch_retries_after_429_and_chunks_a_long_range(monkeypatch):
    monkeypatch.setattr(elexon.time, "sleep", lambda s: None)
    fake = FakeElexon(PRICE, fail_first=2)
    df = elexon.fetch_mid("2026-01-01", "2026-01-20", fake)
    assert len(fake.calls) == 3 + 2                                                 # 3 weekly chunks + 2 failed attempts
    assert df["time"].is_monotonic_increasing and df["provider"].nunique() == 2


def test_features_never_use_prices_newer_than_48_hours_before_the_target():
    table = build_table(PRICE.loc[:"2026-12-29"], last_day="2026-12-30")
    rng = np.random.default_rng(3)
    for tgt in list(rng.choice(table.index[2000:-30], 8, replace=False)) + [pd.Timestamp("2026-12-30 05:00", tz="UTC")]:
        bad = PRICE.loc[:"2026-12-29"].copy()
        bad[bad.index > tgt - pd.Timedelta(hours=LAG)] = 99999.0
        other = build_table(bad, last_day="2026-12-30")
        a, b = table.loc[tgt, FEATURES].astype(float).fillna(-1), other.loc[tgt, FEATURES].astype(float).fillna(-1)
        assert np.allclose(a, b), f"future price leaked into features at {tgt}"


def test_two_day_simulation_logs_once_and_scores_against_reality(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "OUT_DIR", tmp_path / "out")
    data = tmp_path / "mid.csv"
    fake = FakeElexon(PRICE)
    day1 = pipeline.run_daily(since="2025-01-01", now="2026-12-30 07:30", data_file=data, session=fake, backtest_days=14)
    first = pd.read_csv(pipeline.OUT_DIR / "forecast_log.csv")
    assert set(first["target_date"]) == {"2026-12-31"} and len(first) == 24 and (first["p10"] <= first["p90"]).all()
    assert day1["live"]["days_scored"] == 0                                         # nothing has happened yet
    pipeline.run_daily(since="2025-01-01", now="2026-12-30 08:30", data_file=data, session=fake, offline=True, backtest_days=0)
    assert (pd.read_csv(pipeline.OUT_DIR / "forecast_log.csv")["p50"].to_numpy() == first["p50"].to_numpy()).all()   # kept
    day2 = pipeline.run_daily(since="2025-01-01", now="2027-01-01 07:30", data_file=data, session=fake, backtest_days=0)
    log = pd.read_csv(pipeline.OUT_DIR / "forecast_log.csv")
    assert set(log["target_date"]) == {"2026-12-31", "2027-01-02"}          # run on 1 Jan forecasts 2 Jan
    assert (log[log["target_date"] == "2026-12-31"]["p50"].to_numpy() == first["p50"].to_numpy()).all()   # never rewritten
    sb = pd.read_csv(pipeline.OUT_DIR / "scoreboard.csv")
    assert sb[sb["target_date"] == "2026-12-31"]["actual"].notna().all()           # scored against what really happened
    assert day2["live"]["hours_scored"] == 24 and 0 <= day2["live"]["coverage"] <= 1
    assert json.loads((pipeline.OUT_DIR / "backtest_metrics.json").read_text())["days"] == 14


def test_stale_history_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "OUT_DIR", tmp_path / "out")
    with pytest.raises(RuntimeError, match="too old"):
        pipeline.forecast_tomorrow(PRICE.loc[:"2026-06-01"], "2026-12-31", "2026-12-30 07:30:00+00:00")
