"""The agent loop, and a scripted stand-in for the LLM.

A "model" is any function with this signature:

    model(system_prompt, messages, tool_specs) -> {"type": "tool_call", "name": ..., "args": {...}}
                                                or {"type": "final", "text": ...}

The stub below follows a fixed plan. Later, real adapters (Claude, OpenAI, a local model) implement the
same signature, so the loop and the tools do not change.
"""
import json
import re

import pandas as pd

from .tools import TOOL_SPECS, call_tool

SYSTEM_PROMPT = """You are ECHO, an electricity-market analyst for Great Britain.

Rules:
1. Every number you state must come from a tool result. Never estimate or recall figures.
2. Report all times in UK local time (the tools already use it).
3. A flagged hour means "unusual compared with the forecast". It is not a cause. Use wording such as
   "consistent with", never "caused by" or "because".
4. Always state the model's typical error and bias (get_metrics) and what remains uncertain: there is no
   wind forecast in the data, price levels drift between years, and 2020 was an unusual year.
5. If no documented explanation is available, say so plainly instead of guessing.
6. Structure the answer: what happened, what the evidence supports, what remains uncertain."""


def run_agent(question, model, max_steps=8, verbose=True):
    """Ask `model` repeatedly what to do next, run the tool it picks, and stop when it gives a final answer."""
    messages = [{"role": "user", "content": question}]
    for step in range(1, max_steps + 1):
        reply = model(SYSTEM_PROMPT, messages, TOOL_SPECS)
        if reply["type"] == "final":
            if verbose:
                print(f"step {step}: final answer")
            return reply["text"], messages
        result = call_tool(reply["name"], reply["args"])
        if verbose:
            size = len(result) if isinstance(result, list) else "1 object"
            status = "ERROR" if isinstance(result, dict) and "error" in result else f"{size}"
            print(f"step {step}: {reply['name']}({json.dumps(reply['args'])}) -> {status}")
        messages.append({"role": "assistant", "tool_call": {"name": reply["name"], "args": reply["args"]}})
        messages.append({"role": "tool", "name": reply["name"], "content": result})
    return "Stopped: too many steps without a final answer.", messages


# ---- the stand-in model ---------------------------------------------------------------------------------
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december"]


def _month_range(text):
    match = re.search(r"(" + "|".join(_MONTHS) + r")\s+(\d{4})", text, re.I)
    period = pd.Period(f"{match.group(2)}-{_MONTHS.index(match.group(1).lower()) + 1:02d}")
    return str(period.start_time.date()), str(period.end_time.date())


def stub_model(system_prompt, messages, tool_specs):
    """Fixed plan: events for the month -> context of the biggest event -> metrics -> templated briefing."""
    results = [m["content"] for m in messages if m["role"] == "tool"]
    question = messages[0]["content"]

    if len(results) == 0:
        start, end = _month_range(question)
        return {"type": "tool_call", "name": "get_events", "args": {"start_date": start, "end_date": end}}

    events = results[0]
    if not events:
        return {"type": "final", "text": "No anomaly events were flagged in that period."}
    biggest = max(events, key=lambda e: abs(e["biggest_miss"]))

    if len(results) == 1:
        return {"type": "tool_call", "name": "get_context", "args": {"time_uk": biggest["start_uk"]}}
    if len(results) == 2:
        return {"type": "tool_call", "name": "get_metrics", "args": {}}

    ctx, metrics = results[1], results[2]
    year_metrics = metrics.get(ctx["time_uk"][:4], {})
    direction = "above" if ctx["miss"] > 0 else "below"
    text = (
        f"WHAT HAPPENED\n"
        f"{len(events)} anomaly events were flagged. The largest began at {ctx['time_uk']} UK time "
        f"({ctx['weekday']}): the price was GBP {ctx['price']}/MWh against a forecast of GBP {ctx['forecast']}, "
        f"{abs(ctx['miss'])} {direction} the forecast.\n\n"
        f"WHAT THE EVIDENCE SUPPORTS\n"
        f"At that hour wind was {ctx['wind_vs_30d']}x its 30-day norm and load was {ctx['load_actual']} MW "
        f"against a load forecast of {ctx['load_forecast']} MW. This is consistent with a "
        f"{'supply-side' if ctx['miss'] > 0 else 'surplus'} story, but it does not prove a cause.\n\n"
        f"WHAT REMAINS UNCERTAIN\n"
        f"The model's typical error in {ctx['time_uk'][:4]} is GBP {year_metrics.get('model_mae')}/MWh "
        f"(bias {year_metrics.get('bias')}). There is no wind forecast in the data. "
        f"No documents were consulted, so no external explanation is available."
    )
    return {"type": "final", "text": text}