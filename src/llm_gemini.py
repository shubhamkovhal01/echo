"""Gemini adapter: plugs a real LLM into the agent's model slot.

Setup (once):  pip install google-genai python-dotenv
               put  GEMINI_API_KEY=...  in echo/.env   (and keep .env in .gitignore)
Optional:      GEMINI_MODEL=...  in .env to pick another model (see Google AI Studio for current names).

The adapter does three jobs: (1) translate our messages into Gemini's format, (2) translate Gemini's reply
back into "tool call(s)" or "final text", (3) wait and retry when the free tier says "slow down" (error 429).
"""
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
DEFAULT_MODEL = "gemini-3.5-flash"       # override with GEMINI_MODEL in .env if this name is unavailable to you
# temporary errors worth retrying, and the base wait in seconds (multiplied by the attempt number)
RETRY_WAITS = {429: 20, 500: 10, 503: 10, 504: 10}
RETRY_REASON = {429: "rate limit", 500: "server error", 503: "model busy", 504: "timeout"}


def _to_contents(messages):
    """Our message list -> Gemini 'contents'.

    The assistant's earlier turns are replayed from "raw" (the exact object Gemini sent). Gemini 3+ attaches
    hidden 'thought signatures' to its function calls and rejects the next request if they are missing.
    """
    contents, pending = [], []          # pending = tool results waiting to be sent together as ONE message

    def flush():
        if pending:
            contents.append(types.Content(role="user", parts=list(pending)))
            pending.clear()

    for msg in messages:
        if msg["role"] == "tool":
            result = msg["content"] if isinstance(msg["content"], dict) else {"result": msg["content"]}
            pending.append(types.Part.from_function_response(name=msg["name"], response=result))
            continue
        flush()
        if msg["role"] == "user":
            contents.append(types.Content(role="user", parts=[types.Part(text=msg["content"])]))
        else:  # assistant
            if msg.get("raw") is not None:
                contents.append(msg["raw"])
            else:
                parts = [types.Part(function_call=types.FunctionCall(name=c["name"], args=c["args"]))
                         for c in msg["calls"]]
                contents.append(types.Content(role="model", parts=parts))
    flush()
    return contents


def make_gemini_model(model_name=None, client=None, max_retries=5):
    """Return a function with the agent's model signature, backed by Gemini."""
    name = model_name or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    if client is None:
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not found. Put it in echo/.env as: GEMINI_API_KEY=your_key")
        client = genai.Client(api_key=key)
    print(f"[gemini] using model: {name}")

    def model(system_prompt, messages, tool_specs):
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[types.Tool(function_declarations=tool_specs)],
            # we run the tools ourselves in the agent loop, so switch off the SDK's built-in auto-calling
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        for attempt in range(1, max_retries + 1):
            try:
                response = client.models.generate_content(model=name, contents=_to_contents(messages), config=config)
                break
            except errors.APIError as exc:
                if exc.code in RETRY_WAITS and attempt < max_retries:
                    wait = RETRY_WAITS[exc.code] * attempt          # wait a little longer each time
                    print(f"[gemini] error {exc.code} ({RETRY_REASON[exc.code]}), waiting {wait} s "
                          f"(attempt {attempt}/{max_retries})")
                    time.sleep(wait)
                    continue
                if exc.code == 404:
                    raise RuntimeError(f"Model '{name}' not found. Set GEMINI_MODEL in .env to a current model "
                                       f"name from Google AI Studio.") from exc
                raise

        if not response.candidates or response.candidates[0].content is None:
            return {"type": "final", "text": "The model returned no answer (it may have been blocked). Try again."}
        content = response.candidates[0].content
        parts = content.parts or []
        calls = [{"name": p.function_call.name, "args": dict(p.function_call.args or {})}
                 for p in parts if p.function_call]
        if calls:
            return {"type": "tool_calls", "calls": calls, "raw": content}
        return {"type": "final", "text": "".join(p.text for p in parts if p.text and not p.thought)}

    return model