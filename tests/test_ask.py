"""The document Q&A must refuse without evidence, cite what it uses, and never show an unchecked answer."""
from src.ask import NOT_IN_DOCS, REFUSAL, ask

HIT = {"title": "Drax Q3 2020", "source": "https://example.org/q3", "covers": "2020-07-01 to 2020-09-30", "score": 0.72,
       "text": "Wind output was very low in mid September. Margins fell to 1,200 MW, which pushed evening prices up sharply."}
find = lambda hits: (lambda q, k: hits)                               # noqa: E731


def test_refuses_without_evidence_and_never_calls_the_model():
    called = []
    out = ask("What will the price be next Tuesday?", search_fn=find([]), generate=lambda s, p: called.append(1) or "x")
    assert out["status"] == "no_evidence" and out["answer"] == REFUSAL and not called


def test_written_answer_with_valid_citation_is_accepted():
    gen = lambda s, p: "Low wind and thin margins pushed evening prices up [1]."          # noqa: E731
    out = ask("Why did evening prices spike?", search_fn=find([HIT]), generate=gen)
    assert out["status"] == "answered" and out["mode"] == "written" and out["passages"][0]["title"] == "Drax Q3 2020"


def test_model_saying_not_in_documents_becomes_a_refusal():
    out = ask("What is the capital of France?", search_fn=find([HIT]), generate=lambda s, p: NOT_IN_DOCS)
    assert out["status"] == "no_evidence" and out["passages"] == []


def test_invented_number_or_quote_falls_back_to_sources():
    for bad in ["Margins fell to 900 MW [1].", 'The report said "prices collapsed entirely because of solar farms" [1].']:
        out = ask("What happened to margins?", search_fn=find([HIT]), generate=lambda s, p, b=bad: b)
        assert out["mode"] == "passages" and "fact-check" in out["note"]


def test_missing_or_fake_citation_falls_back_to_sources():
    for bad in ["Low wind pushed prices up.", "Low wind pushed prices up [3]."]:
        out = ask("Why?", search_fn=find([HIT]), generate=lambda s, p, b=bad: b)
        assert out["mode"] == "passages" and "cite" in out["note"]


def test_no_key_shows_sources_and_model_errors_do_not_lose_them():
    assert ask("Why?", search_fn=find([HIT]), generate=None)["mode"] == "passages"
    def boom(s, p): raise RuntimeError("down")
    out = ask("Why?", search_fn=find([HIT]), generate=boom)
    assert out["mode"] == "passages" and out["passages"] and "unavailable" in out["note"]


def test_empty_and_overlong_questions():
    assert ask("  ", search_fn=find([HIT]))["status"] == "bad_question"
    assert ask("x" * 500, search_fn=find([HIT]))["status"] == "bad_question"
