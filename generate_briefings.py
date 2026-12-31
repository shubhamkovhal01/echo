"""Write and save a briefing for the biggest anomaly events, so the dashboard can show them without any API call.

    python generate_briefings.py --stub              # free test run with the scripted stand-in (template text)
    python generate_briefings.py --n 6               # Gemini, the 6 events with the biggest miss
    python generate_briefings.py --event "2020-09-15 16:00"    # one event, by its start time (UK local)
    python generate_briefings.py --n 6 --force       # rewrite briefings that already exist

Each briefing is saved as briefings/<start time>.json. Existing files are skipped, so a rerun after an error
only does the missing ones (and does not spend your daily request quota twice).
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.agent import run_agent, stub_model
from src.tools import call_tool
from src.verify import print_report, verify_briefing

OUT_DIR = Path(__file__).resolve().parent / "briefings"


def event_file(event):
    return OUT_DIR / (event["start_uk"].replace(" ", "_").replace(":", "") + ".json")


def question_for(event):
    day = pd.Timestamp(event["start_uk"])
    return (f"Why was the price unusual between {event['start_uk']} and {event['end_uk']} UK time on "
            f"{day.day} {day:%B %Y}? Explain what the data and any documents support.")


def documents_used(trace):
    seen, docs = set(), []
    for msg in trace:
        if msg["role"] == "tool" and msg["name"] == "search_documents" and isinstance(msg["content"], dict):
            for hit in msg["content"].get("results", []):
                if hit["title"] not in seen:
                    seen.add(hit["title"])
                    docs.append({"title": hit["title"], "source": hit["source"]})
    return docs


def summarise_trace(trace, max_chars=320):
    """The agent's run as readable steps: which tool, with what arguments, and a short view of what came back.

    Saved with each briefing so the dashboard can show how the answer was reached. Results are shortened here, but the
    fact-check (verify.py) always ran on the full results.
    """
    steps = []
    pending = []
    for msg in trace:
        if msg["role"] == "assistant":
            pending = [{"tool": c["name"], "args": c["args"]} for c in msg.get("calls", [])]
        elif msg["role"] == "tool":
            step = next((p for p in pending if p["tool"] == msg["name"] and "result" not in p), {"tool": msg["name"], "args": {}})
            content = msg["content"]
            if msg["name"] == "search_documents" and isinstance(content, dict):
                hits = content.get("results", [])
                step["result"] = (f"{len(hits)} passage(s): " + "; ".join(f"{h['title']} (relevance {h['score']})" for h in hits)
                                  if hits else "no relevant document found")
            elif isinstance(content, dict) and "error" in content:
                step["result"] = "error: " + str(content["error"])[:max_chars]
            else:
                text = json.dumps(content, ensure_ascii=False, default=str)
                step["result"] = text if len(text) <= max_chars else text[:max_chars] + " ..."
            if step not in steps:
                steps.append(step)
    return steps


def make_record(event, answer, trace, model_name):
    report = verify_briefing(answer, trace)
    return {
        "start_uk": event["start_uk"], "end_uk": event["end_uk"], "weekday": event.get("weekday"),
        "flagged_hours": event.get("flagged_hours"), "biggest_miss": event.get("biggest_miss"),
        "question": question_for(event), "model": model_name,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "briefing": answer,
        "verification": {"numbers_checked": report["checked"],
                         "numbers_unmatched": [t for t, _ in report["unmatched"]],
                         "quotes_checked": report["quotes_checked"],
                         "quotes_unmatched": report["quotes_unmatched"]},
        "documents": documents_used(trace),
        "tools_called": [m["name"] for m in trace if m["role"] == "tool"],
        "trace": summarise_trace(trace),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=6, help="how many events (largest miss first)")
    parser.add_argument("--event", help='one event by start time, e.g. "2020-09-15 16:00"')
    parser.add_argument("--stub", action="store_true", help="use the scripted stand-in instead of Gemini")
    parser.add_argument("--force", action="store_true", help="rewrite briefings that already exist")
    parser.add_argument("--pause", type=float, default=6, help="seconds to wait between events (Gemini only)")
    args = parser.parse_args()

    events = call_tool("get_events", {"start_date": "2000-01-01", "end_date": "2100-01-01"})
    events.sort(key=lambda e: -abs(e["biggest_miss"]))
    if args.event:
        events = [e for e in events if e["start_uk"] == args.event]
        if not events:
            raise SystemExit(f"No event starts at {args.event}. Start times look like 2020-09-15 16:00 (UK local).")
    events = events[: args.n]

    if args.stub:
        model, model_name = stub_model, "stub"
    else:
        from src.llm_gemini import DEFAULT_MODEL, make_gemini_model
        model = make_gemini_model()
        model_name = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)

    OUT_DIR.mkdir(exist_ok=True)
    done, skipped, failed = 0, 0, []
    for i, event in enumerate(events, 1):
        path = event_file(event)
        print(f"\n[{i}/{len(events)}] event {event['start_uk']} -> {event['end_uk']}  (miss {event['biggest_miss']:+.1f})")
        if path.exists() and not args.force:
            print("  already saved, skipping")
            skipped += 1
            continue
        try:
            answer, trace = run_agent(question_for(event), model, verbose=True)
            record = make_record(event, answer, trace, model_name)
            path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
            print_report(verify_briefing(answer, trace))
            done += 1
        except Exception as exc:                       # one bad event must not lose the others
            print(f"  FAILED: {type(exc).__name__}: {exc}")
            failed.append(event["start_uk"])
        if not args.stub and i < len(events):
            time.sleep(args.pause)

    print(f"\nSaved {done}, skipped {skipped}, failed {len(failed)}.")
    if failed:
        print("Failed events (rerun the same command to retry only these):", *failed, sep="\n  ")
