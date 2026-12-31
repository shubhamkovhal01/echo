"""Fetch GB electricity prices from the Elexon Insights API (free, no API key).

The price we use is the Market Index Data (MID) price: what electricity actually traded for in each half hour,
reported by two power exchanges. It is an INDEX of traded prices, not the day-ahead auction price used in the 2020
retrospective part of ECHO, so the two series are similar but not identical. This is stated on the dashboard.

    python -m src.live.elexon --probe        # check the connection and what the API returns (run this first)

Data: "Contains BMRS data (c) Elexon Limited copyright and database right".
"""
import argparse
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

BASE = "https://data.elexon.co.uk/bmrs/api/v1"
MID_PATH = "/balancing/pricing/market-index"
CHUNK_DAYS = 7                      # ask for a week at a time: small enough to be safe, big enough to be quick


def _utc(ts):
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _iso(ts):
    return _utc(ts).strftime("%Y-%m-%dT%H:%MZ")


def _get(session, path, params, retries=5):
    """GET with patience: wait and retry when the server says 'too many requests' or is briefly down."""
    for attempt in range(1, retries + 1):
        resp = session.get(BASE + path, params=params, timeout=60)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries:
            wait = int(resp.headers.get("Retry-After", 0) or 0) or 15 * attempt
            print(f"  [elexon] HTTP {resp.status_code}, waiting {wait}s (attempt {attempt}/{retries})")
            time.sleep(wait)
            continue
        raise RuntimeError(f"Elexon API returned HTTP {resp.status_code} for {path} {params}: {resp.text[:300]}")


def fetch_mid(start, end, session=None, chunk_days=CHUNK_DAYS):
    """Half-hourly Market Index records between two UTC timestamps. Columns: time, provider, price, volume."""
    session = session or requests.Session()
    start, end = _utc(start), _utc(end)
    rows, cursor = [], start
    while cursor < end:
        stop = min(cursor + pd.Timedelta(days=chunk_days), end)
        payload = _get(session, MID_PATH, {"from": _iso(cursor), "to": _iso(stop), "format": "json"})
        rows += payload.get("data") or []
        cursor = stop
    if not rows:
        return pd.DataFrame(columns=["time", "provider", "price", "volume"])
    df = pd.DataFrame(rows)
    out = pd.DataFrame({"time": pd.to_datetime(df["startTime"], utc=True), "provider": df["dataProvider"],
                        "price": pd.to_numeric(df["price"]), "volume": pd.to_numeric(df["volume"])})
    return out.drop_duplicates(["time", "provider"]).sort_values("time").reset_index(drop=True)


def hourly_price(half_hourly):
    """Combine half-hour, two-exchange records into one volume-weighted price per UTC hour.

    A provider with no trades reports price 0 and volume 0, so zero-volume records are ignored; an hour with no
    traded volume at all stays empty (NaN) rather than being invented."""
    d = half_hourly[half_hourly["volume"] > 0].copy()
    if d.empty:
        return pd.DataFrame(columns=["price", "volume"], index=pd.DatetimeIndex([], tz="UTC", name="time"))
    d["hour"] = d["time"].dt.floor("h")
    d["value"] = d["price"] * d["volume"]
    g = d.groupby("hour").agg(value=("value", "sum"), volume=("volume", "sum"))
    out = pd.DataFrame({"price": g["value"] / g["volume"], "volume": g["volume"]})
    out.index.name = "time"
    return out


def probe():
    """Print what the API actually returns, so the code can be checked against reality (not assumptions)."""
    s = requests.Session()
    print("== 1. Market Index price: does history exist, and how far back? ==")
    yesterday = (datetime.now(timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%d")
    for day in ["2018-06-01", "2020-06-01", "2022-06-01", "2023-06-01", "2025-06-01", yesterday]:
        try:
            df = fetch_mid(day, pd.Timestamp(day) + pd.Timedelta(days=1), s)
            h = hourly_price(df)
            print(f"  {day}: {len(df):3d} half-hour records, providers {sorted(df['provider'].dropna().unique())}, "
                  f"{len(h)} hours priced, price range {h['price'].min():.1f} to {h['price'].max():.1f}" if len(h)
                  else f"  {day}: {len(df)} records, no priced hours")
        except Exception as exc:
            print(f"  {day}: FAILED  {exc}")
    print("\n== 2. Wind and demand forecast endpoints (raw, for checking field names) ==")
    d1, d2 = (datetime.now(timezone.utc) - timedelta(days=3)), (datetime.now(timezone.utc) - timedelta(days=2))
    f, t = d1.strftime("%Y-%m-%dT00:00Z"), d2.strftime("%Y-%m-%dT00:00Z")
    candidates = [
        ("/forecast/generation/wind-and-solar/day-ahead", {"from": f, "to": t, "processType": "day ahead", "format": "json"}),
        ("/forecast/generation/wind-and-solar/day-ahead", {"from": f, "to": t, "format": "json"}),
        ("/forecast/demand/day-ahead/history", {"publishTimeFrom": f, "publishTimeTo": t, "format": "json"}),
        ("/forecast/demand/day-ahead", {"format": "json"}),
        ("/generation/actual/per-type/wind-and-solar", {"from": f, "to": t, "format": "json"}),
    ]
    for path, params in candidates:
        r = s.get(BASE + path, params=params, timeout=60)
        print(f"\n  GET {path} {params}\n  -> HTTP {r.status_code}\n  {r.text[:450]}")


def probe_drivers():
    """Wind and demand HISTORY: which endpoints work, how far back, how long a range one call allows, and the field names."""
    s = requests.Session()

    def show(label, path, params):
        r = s.get(BASE + path, params={**params, "format": "json"}, timeout=120)
        try:
            body = r.json()
            recs = body.get("data", body) if isinstance(body, dict) else body
            n, first = (len(recs), recs[0] if recs else None) if isinstance(recs, list) else ("?", str(recs)[:300])
        except Exception:
            n, first = "?", r.text[:300]
        print(f"\n[{label}] GET {path} {params}\n  HTTP {r.status_code}, records: {n}\n  first: {str(first)[:450]}")

    d0 = "2022-06-01T00:00Z"
    print("== actual wind and solar generation: one day, one week, one month, and how far back ==")
    for label, to in [("1 day", "2022-06-02T00:00Z"), ("7 days", "2022-06-08T00:00Z"), ("31 days", "2022-07-02T00:00Z")]:
        show(f"actual wind+solar, {label}", "/generation/actual/per-type/wind-and-solar", {"from": d0, "to": to})
    show("actual wind+solar, 2018", "/generation/actual/per-type/wind-and-solar", {"from": "2018-06-01T00:00Z", "to": "2018-06-02T00:00Z"})
    print("\n== actual demand: which endpoint and parameter names work ==")
    for path in ["/demand/outturn", "/demand/outturn/summary", "/demand/actual/total"]:
        show("demand, from/to", path, {"from": d0, "to": "2022-06-02T00:00Z"})
        show("demand, settlement dates", path, {"settlementDateFrom": "2022-06-01", "settlementDateTo": "2022-06-02"})
    print("\n== day-ahead wind forecast history (needed to test wind as an input) ==")
    show("wind day-ahead forecast, 2022, 1 day", "/forecast/generation/wind-and-solar/day-ahead",
         {"from": d0, "to": "2022-06-02T00:00Z", "processType": "day ahead"})
    show("wind day-ahead forecast, 2022, 7 days", "/forecast/generation/wind-and-solar/day-ahead",
         {"from": d0, "to": "2022-06-08T00:00Z", "processType": "day ahead"})
    print("\n== day-ahead demand forecast history (one publish time per call) ==")
    show("demand day-ahead history, 2022", "/forecast/demand/day-ahead/history", {"publishTime": "2022-06-01T09:00Z"})
    show("demand day-ahead history, 2022 (evening)", "/forecast/demand/day-ahead/history", {"publishTime": "2022-06-01T18:00Z"})


def probe_explain():
    """Sources that could explain WHY a price moved: plant outages (REMIT), spare capacity (margin), fuel mix, interconnectors."""
    s = requests.Session()

    def show(label, path, params):
        r = s.get(BASE + path, params={**params, "format": "json"}, timeout=120)
        try:
            body = r.json()
            recs = body.get("data", body) if isinstance(body, dict) else body
            n, first = (len(recs), recs[0] if recs else None) if isinstance(recs, list) else ("?", str(recs)[:300])
        except Exception:
            n, first = "?", r.text[:300]
        print(f"\n[{label}] GET {path} {params}\n  HTTP {r.status_code}, records: {n}\n  first: {str(first)[:600]}")

    day, nxt = "2022-09-05T00:00Z", "2022-09-06T00:00Z"
    print("== plant outages (REMIT): messages whose EVENT overlaps one day ==")
    show("REMIT by event time", "/remit/list/by-event", {"from": day, "to": nxt})
    show("REMIT by event time, large units only", "/remit/list/by-event", {"from": day, "to": nxt, "assetType": "Production"})
    print("\n== margin forecast ==")
    show("daily margin forecast, history", "/forecast/margin/daily/history", {"publishTime": "2022-09-04T12:00Z"})
    show("indicated margin day-ahead", "/forecast/indicated/day-ahead/history", {"publishTime": "2022-09-04T17:00Z"})
    print("\n== generation by fuel (gas, nuclear, interconnectors) ==")
    show("generation outturn by fuel", "/generation/outturn/summary", {"settlementDateFrom": "2022-09-05", "settlementDateTo": "2022-09-05"})
    show("generation outturn, from/to", "/generation/outturn/summary", {"from": day, "to": nxt})
    show("interconnector flows", "/generation/outturn/interconnectors", {"settlementDateFrom": "2022-09-05", "settlementDateTo": "2022-09-05"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--probe-drivers", action="store_true", help="check wind and demand history endpoints")
    parser.add_argument("--probe-explain", action="store_true", help="check outage, margin and fuel-mix endpoints")
    args = parser.parse_args()
    if args.probe:
        probe()
    if args.probe_drivers:
        probe_drivers()
    if args.probe_explain:
        probe_explain()
