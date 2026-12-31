"""The past-prices analysis must obey the same rule as the live job: no hour is forecast with knowledge of its own day."""
import numpy as np
import pandas as pd

from src.live.analysis import MAX_FLAG_RATE, build_analysis
from src.live.drivers import add_driver_columns, fetch_demand, fetch_wind_solar, update_drivers
from tests.synth import FakeElexon, synthetic_drivers, synthetic_prices


def _prices():
    p = synthetic_prices("2025-01-01", "2026-03-31 23:00")
    rng = np.random.default_rng(3)
    idx = rng.choice(len(p), 25, replace=False)
    p.iloc[idx] += rng.choice([-1, 1], 25) * rng.uniform(150, 400, 25)           # plant spikes
    return p


def test_schema_flags_and_events():
    df, ev, m = build_analysis(_prices())
    for col in ["price", "forecast", "miss", "typical", "z", "flag", "weekday", "bank_holiday", "wind_vs_30d", "load_actual"]:
        assert col in df.columns
    assert df["flag"].mean() <= MAX_FLAG_RATE + 1e-9
    assert (df.loc[df["flag"], "miss"].abs() >= m["flag_bar_k"] * df.loc[df["flag"], "typical"]).all()
    assert ev["flagged_hours"].sum() == int(df["flag"].sum())                   # every flagged hour is in exactly one event
    assert set(ev["direction"]) <= {"above forecast", "below forecast"}
    years = [k for k in m if k.isdigit()]
    assert years and all(0.6 < m[y]["coverage"] < 0.95 for y in years)


def test_forecast_for_a_day_does_not_use_that_day_or_the_day_before():
    price = _prices()
    day = pd.Timestamp("2025-12-10")                                             # winter: UK time equals UTC
    cut = pd.Timestamp("2025-12-09 00:00", tz="UTC")                              # forecast is made on 9 Dec, using data to 8 Dec
    corrupted = price.copy()
    corrupted[corrupted.index >= cut] = 999.0
    a, _, _ = build_analysis(price)
    b, _, _ = build_analysis(corrupted)
    mask = a.index.tz_convert("Europe/London").normalize().tz_localize(None) == day
    assert mask.sum() == 24
    cols = ["forecast", "p10", "p90"]
    assert np.allclose(a.loc[mask, cols], b.loc[mask, cols])


def test_wind_and_demand_fetch_chunks_and_values(tmp_path):
    price = synthetic_prices("2025-01-01", "2025-02-28 23:00")
    drv = synthetic_drivers(price.index)
    fake = FakeElexon(price, drivers=drv)
    start, end = pd.Timestamp("2025-01-03", tz="UTC"), pd.Timestamp("2025-02-10", tz="UTC")
    w = fetch_wind_solar(start, end, fake)
    d = fetch_demand(start, end, fake)
    assert all((pd.Timestamp(c["to"]) - pd.Timestamp(c["from"])) <= pd.Timedelta(days=6) for c in fake.calls if "from" in c)
    assert np.allclose(w["wind"].reindex(drv.index).dropna().head(200), drv["wind"].reindex(w.index).dropna().head(200))
    assert np.allclose(d["load_actual"].dropna().head(200), drv["load_actual"].reindex(d.dropna().index).head(200))
    # the saved file is extended, not rebuilt, on the second call
    f = tmp_path / "drivers.csv"
    update_drivers("2025-01-03", "2025-01-20 12:00", f, fake)
    n1 = len(pd.read_csv(f))
    update_drivers("2025-01-03", "2025-02-01 12:00", f, fake)
    assert len(pd.read_csv(f)) > n1


def test_analysis_with_drivers_fills_wind_and_demand_columns():
    price = _prices()
    drv = synthetic_drivers(price.index)
    df, ev, m = build_analysis(price, drv)
    assert df["wind_vs_30d"].notna().mean() > 0.9 and 0.8 < df["wind_vs_30d"].mean() < 1.2
    assert df["load_forecast"].notna().mean() > 0.9
    assert ev["avg_wind_vs_30d"].notna().all()
    # "30-day normal" must not include the hour itself: changing only the current hour's wind leaves its yardstick unchanged
    t = df.index[2000]
    drv2 = drv.copy(); drv2.loc[t, "wind"] += 5000
    df2 = add_driver_columns(df, drv2)
    assert df2.loc[t, "wind_vs_30d"] > df.loc[t, "wind_vs_30d"]
