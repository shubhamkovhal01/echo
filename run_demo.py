"""Run the agent loop with the scripted stand-in model (no API key needed)."""
from src.agent import run_agent, stub_model
from src.tools import call_tool

if __name__ == "__main__":
    question = "Give me a briefing on what happened in September 2020."
    answer, trace = run_agent(question, stub_model)
    print("\n" + answer)

    # Robustness check: tools should return errors as data, not crash the loop
    print("\nbad calls ->", call_tool("get_context", {"time_uk": "1999-01-01 12:00"}),
          call_tool("get_flights", {}), call_tool("get_events", {"start_date": "oops"}), sep="\n  ")