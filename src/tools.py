"""Tools the ECHO agent can call.

Each tool is a plain function that reads the files saved by the notebook (echo_outputs/) and returns
JSON-safe facts. All times going in and out are UK local time, so the LLM never has to do time-zone
arithmetic (the notebook files are in UTC; they are converted once, here).
"""
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "Europe/London"
OUT_DIR = Path(__file__).resolve().parents[1] / "echo_outputs"

# ---- load once, convert to UK local time ------------------------------------------------------------
_hourly = pd.read_csv(OUT_DIR / "hourly.csv", index_col="time", parse_dates=["time"])
_hourly.index = _hourly.index.tz_convert(TZ)
_hourly["bank_holiday"] = _hourly["bank_holiday"].fillna("")

_events = pd.read_csv(OUT_DIR / "events.csv", parse_dates=["start", "end"])
for _col in ("start", "end"):
    _events[_col] = _events[_col].dt.tz_convert(TZ)
_events["bank_holiday"] = _events["bank_holiday"].fillna("")

_COVERS = f"{_hourly.index.min():%Y-%m-%d} to {_hourly.index.max():%Y-%m-%d}"


# ---- helpers ----------------------------------------------------------------------------------------
def _clean(value):
    """numpy scalar -> plain Python; NaN -> None (valid JSON)."""
    value = value.item() if hasattr(value, "item") else value
    if isinstance(value, float):
        return None if np.isnan(value) else round(value, 2)
    return value


def _fmt(ts):
    return ts.strftime("%Y-%m-%d %H:%M")


def _to_uk(text):
    """Parse 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM' as UK local time."""
    ts = pd.Timestamp(text)
    if ts.tzinfo is None:
        ts = ts.tz_localize(TZ, ambiguous=True, nonexistent="shift_forward")
    return ts.tz_convert(TZ)


def _records(df):
    return [{k: _clean(v) for k, v in row.items()} for row in df.to_dict("records")]


# ---- the tools --------------------------------------------------------------------------------------
def get_forecast(date):
    """Hourly forecast vs actual price for one UK date."""
    day = _hourly[_hourly.index.strftime("%Y-%m-%d") == date]
    if day.empty:
        return {"error": f"no data for {date}; data covers {_COVERS}"}
    out = day[["forecast", "price", "miss", "flag"]].round(1).reset_index()
    out["time"] = out["time"].map(_fmt)
    return _records(out.rename(columns={"time": "time_uk"}))


def get_events(start_date, end_date):
    """Anomaly events overlapping the inclusive UK date range."""
    lo = _to_uk(start_date)
    hi = _to_uk(end_date) + pd.DateOffset(days=1)
    sel = _events[(_events["start"] < hi) & (_events["end"] >= lo)].copy()
    sel["start_uk"] = sel["start"].map(_fmt)
    sel["end_uk"] = sel["end"].map(_fmt)
    return _records(sel.drop(columns=["start", "end"]))


def get_context(time_uk):
    """Everything known about one UK hour: price, forecast, miss, z-score, load, wind, solar, calendar."""
    ts = _to_uk(time_uk)
    if ts not in _hourly.index:
        return {"error": f"no data for {time_uk}; data covers {_COVERS}"}
    row = {k: _clean(v) for k, v in _hourly.loc[ts].items()}
    row["time_uk"] = _fmt(ts)
    return row


def get_metrics():
    """Model accuracy by year against the 'yesterday' baseline, plus the flag bar."""
    import json
    return json.loads((OUT_DIR / "metrics.json").read_text())


from .rag import SEARCH_SPEC, search_documents  # noqa: E402  (document search, see rag.py)

TOOLS = {"get_forecast": get_forecast, "get_events": get_events,
         "get_context": get_context, "get_metrics": get_metrics,
         "search_documents": search_documents}

# What the LLM sees: a name, a plain-English description and the arguments. Written once, provider-neutral.
TOOL_SPECS = [
    {"name": "get_events",
     "description": ("List anomaly events (runs of hours where the price differed unusually from the forecast) "
                     "between two UK dates. Each event has start_uk/end_uk, flagged_hours, biggest_miss "
                     "(GBP/MWh, actual minus forecast), avg_wind_vs_30d (wind relative to its 30-day norm), "
                     "avg_load, weekday, bank_holiday and direction."),
     "parameters": {"type": "object",
                    "properties": {"start_date": {"type": "string", "description": "First UK date, YYYY-MM-DD"},
                                   "end_date": {"type": "string", "description": "Last UK date, YYYY-MM-DD"}},
                    "required": ["start_date", "end_date"]}},
    {"name": "get_context",
     "description": ("Everything known about one UK-local hour: actual price, forecast, miss, z-score, load, "
                     "load forecast, wind, solar, wind_vs_30d, weekday and bank holiday."),
     "parameters": {"type": "object",
                    "properties": {"time_uk": {"type": "string", "description": "UK local time, YYYY-MM-DD HH:MM"}},
                    "required": ["time_uk"]}},
    {"name": "get_forecast",
     "description": "Hourly forecast, actual price and miss for one UK date.",
     "parameters": {"type": "object",
                    "properties": {"date": {"type": "string", "description": "UK date, YYYY-MM-DD"}},
                    "required": ["date"]}},
    {"name": "get_metrics",
     "description": ("Model accuracy by year versus the 'yesterday' baseline. model_mae and yesterday_mae are mean "
                     "absolute errors in GBP/MWh. bias is the average of actual minus forecast in GBP/MWh (negative "
                     "means prices came in below forecast). flag_rate is the share of hours flagged (0.03 means 3%). "
                     "flag_bar_k is the z-score threshold used for flagging: it is a unitless number, not GBP/MWh."),
     "parameters": {"type": "object", "properties": {}}},
    SEARCH_SPEC,
]


def call_tool(name, args):
    """Run a tool by name. Errors are returned as data so the model can read them and recover."""
    if name not in TOOLS:
        return {"error": f"unknown tool '{name}'. Available: {list(TOOLS)}"}
    try:
        return TOOLS[name](**args)
    except Exception as exc:                       # bad arguments, missing hour, etc.
        return {"error": f"{type(exc).__name__}: {exc}"}