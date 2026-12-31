"""Synthetic prices and a fake Elexon server, so the whole live pipeline can be tested with no internet."""
import numpy as np
import pandas as pd


def synthetic_prices(start="2022-01-01", end="2026-12-29", seed=0):
    """Hourly prices with a daily shape, weekends, slow level changes, noise and rare spikes."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="h", tz="UTC")
    local = idx.tz_convert("Europe/London")
    days = np.arange(len(idx)) / 24
    level = 90 + 40 * np.sin(days / 260) + np.cumsum(rng.normal(0, 0.15, len(idx)) / 24 * 24) * 0.05
    shape = 12 * np.exp(-((local.hour - 18) ** 2) / 8) + 7 * np.exp(-((local.hour - 8) ** 2) / 6) - 8 * (local.hour < 5)
    weekend = np.where(local.weekday >= 5, -10, 0)
    noise = np.zeros(len(idx))
    for i in range(1, len(idx)):
        noise[i] = 0.9 * noise[i - 1] + rng.normal(0, 3)
    spikes = (rng.random(len(idx)) < 0.01) * rng.exponential(60, len(idx))
    return pd.Series(np.clip(level + shape + weekend + noise + spikes, -20, None), index=idx, name="price")


def synthetic_drivers(index, seed=5):
    """Hourly wind (MW), solar (MW) and demand (MW) with weather-like swings, a daily shape and weekends."""
    rng = np.random.default_rng(seed)
    n, local = len(index), index.tz_convert("Europe/London")
    wind = np.zeros(n)
    for i in range(1, n):
        wind[i] = 0.98 * wind[i - 1] + rng.normal(0, 150)
    wind = np.clip(8000 + wind, 200, 20000)
    solar = np.clip(4000 * np.sin(np.pi * (local.hour - 5) / 14), 0, None) * (0.6 + 0.4 * rng.random(n))
    load = 30000 + 4000 * np.exp(-((local.hour - 18) ** 2) / 10) - 1500 * (local.hour < 6) - 2500 * (local.weekday >= 5) + rng.normal(0, 400, n)
    return pd.DataFrame({"wind": wind, "solar": solar, "load_actual": load}, index=index)


class FakeResponse:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code, self._body, self.headers, self.text = status, body, headers or {}, str(body)[:200]

    def json(self):
        return self._body


class FakeElexon:
    """Answers GET /balancing/pricing/market-index like the real API (same field names) from a price series."""

    def __init__(self, price, fail_first=0, drivers=None):
        self.price, self.calls, self.fail_first, self.drivers = price, [], fail_first, drivers

    def _wind(self, params):
        lo, hi = pd.Timestamp(params["from"]), pd.Timestamp(params["to"])
        if (hi - lo) > pd.Timedelta(days=7):
            return FakeResponse(400, {"errors": {"": ["The date range between From and To inclusive must not exceed 7 days"]}})
        data = []
        for t in pd.date_range(lo, hi, freq="30min"):                       # both ends included, like the real API
            h = t.floor("h")
            if h not in self.drivers.index:
                continue
            for psr, share in (("Wind Onshore", 0.4), ("Wind Offshore", 0.6), ("Solar", None)):
                q = self.drivers.loc[h, "solar"] if share is None else self.drivers.loc[h, "wind"] * share
                data.append({"publishTime": (t + pd.Timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ"), "businessType": "x",
                             "psrType": psr, "quantity": float(q), "startTime": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                             "settlementDate": t.strftime("%Y-%m-%d"), "settlementPeriod": 1})
        return FakeResponse(200, {"data": data})

    def _demand(self, params):
        if "settlementDateFrom" not in params:                               # the real endpoint ignores from/to and returns the latest
            return FakeResponse(200, {"data": []})
        lo, hi = pd.Timestamp(params["settlementDateFrom"]), pd.Timestamp(params["settlementDateTo"])
        data = []
        for t in pd.date_range(lo.tz_localize("Europe/London").tz_convert("UTC"),
                               (hi + pd.Timedelta(days=1)).tz_localize("Europe/London").tz_convert("UTC"), freq="30min", inclusive="left"):
            h = t.floor("h")
            if h not in self.drivers.index:
                continue
            data.append({"publishTime": (t + pd.Timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                         "startTime": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "settlementDate": t.tz_convert("Europe/London").strftime("%Y-%m-%d"),
                         "settlementPeriod": 1, "initialDemandOutturn": 1.0,
                         "initialTransmissionSystemDemandOutturn": float(self.drivers.loc[h, "load_actual"])})
        return FakeResponse(200, {"data": data})

    def get(self, url, params=None, timeout=None):
        self.calls.append(params)
        if self.drivers is not None and "wind-and-solar" in url:
            return self._wind(params)
        if self.drivers is not None and "demand/outturn" in url:
            return self._demand(params)
        if self.fail_first > 0:
            self.fail_first -= 1
            return FakeResponse(429, None, {"Retry-After": "0"})
        lo, hi = pd.Timestamp(params["from"]), pd.Timestamp(params["to"])
        window = self.price[(self.price.index >= lo) & (self.price.index <= hi)]
        data = []
        for t, p in window.items():
            for half in (0, 30):
                st = t + pd.Timedelta(minutes=half)
                data.append({"startTime": st.strftime("%Y-%m-%dT%H:%M:%SZ"), "dataProvider": "N2EXMIDP",
                             "settlementDate": st.strftime("%Y-%m-%d"), "settlementPeriod": 1,
                             "price": float(p + half / 30), "volume": 10.0})
                data.append({"startTime": st.strftime("%Y-%m-%dT%H:%M:%SZ"), "dataProvider": "APXMIDP",
                             "settlementDate": st.strftime("%Y-%m-%d"), "settlementPeriod": 1, "price": 0.0, "volume": 0.0})
        return FakeResponse(200, {"data": data, "metadata": {"datasets": ["MID"]}})
