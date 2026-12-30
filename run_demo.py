"""Run the ECHO agent.

    python run_demo.py                  # scripted stand-in model, no key needed
    python run_demo.py --gemini         # real LLM (needs GEMINI_API_KEY in .env)
    python run_demo.py --gemini "Why was the price so high on 21 September 2020 evening?"
"""
import argparse

from src.agent import run_agent, stub_model
from src.tools import call_tool
from src.verify import print_report, verify_briefing

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", default="Give me a briefing on what happened in September 2020.")
    parser.add_argument("--gemini", action="store_true", help="use Gemini instead of the stand-in model")
    args = parser.parse_args()

    if args.gemini:
        from src.llm_gemini import make_gemini_model
        model = make_gemini_model()
    else:
        model = stub_model

    answer, trace = run_agent(args.question, model)
    print("\n" + answer)
    print_report(verify_briefing(answer, trace))

    if not args.gemini:
        # Robustness check: tools should return errors as data, not crash the loop
        print("\nbad calls ->", call_tool("get_context", {"time_uk": "1999-01-01 12:00"}),
              call_tool("get_flights", {}), call_tool("get_events", {"start_date": "oops"}), sep="\n  ")