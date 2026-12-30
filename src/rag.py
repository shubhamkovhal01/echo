"""RAG: a small library of documents the agent can search.

Pipeline:  files in docs/  ->  chunks  ->  index  ->  search(query, dates)  ->  passages for the LLM.

Two interchangeable ways to score "how relevant is this chunk to the query":
  * "gemini"  - embeddings: text becomes a vector of numbers, and similar MEANING gives similar vectors
                (needs GEMINI_API_KEY; chunk vectors are computed once and cached in .rag_cache/)
  * "tfidf"   - counts shared WORDS (offline, no key). Used as the fallback if embeddings are unavailable.
Choose with RAG_BACKEND=gemini|tfidf in .env (default: gemini when a key exists, otherwise tfidf).

Document format (docs/*.txt or *.md): a short header, a line with ---, then the text.

    title: Ofgem note on low wind, September 2020
    source: https://...
    date_start: 2020-09-14      <- the period the document is ABOUT, not its publication date
    date_end: 2020-09-30        <- optional (defaults to date_start); leave both out for general background
    ---
    body text...
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DOCS_DIR = ROOT / "docs"
CACHE_DIR = ROOT / ".rag_cache"
CHUNK_WORDS = 150                  # chunks are made of whole paragraphs, up to about this many words
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "gemini-embedding-001")
EMBED_DIMS = 768
EMBED_BATCH = 20                   # chunks per request: keeps each request well under the free tier's tokens/minute
EMBED_PAUSE = 12                   # seconds between batches (30K tokens/min free-tier limit)
DEFAULT_MIN_SCORE = {"tfidf": 0.10, "gemini": 0.60}   # below this a passage counts as "not relevant"
# Measured on the ECHO library with gemini-embedding-001: nonsense queries top out near 0.53, on-topic queries
# give 0.69-0.74. Embedding scores never fall to zero, so each model needs its own cut-off. Re-check it with
# debug_search.py if you change the model or add very different documents; override with RAG_MIN_SCORE in .env.


# ---- 1. load documents -----------------------------------------------------------------------------
def load_docs(docs_dir=DOCS_DIR):
    docs = []
    for path in sorted(Path(docs_dir).glob("*")):
        if path.suffix.lower() not in (".txt", ".md"):
            continue
        header, _, body = path.read_text(encoding="utf-8").partition("\n---")
        meta = {}
        for line in header.splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                meta[key.strip().lower()] = value.strip()
        if not body.strip() or "title" not in meta:
            print(f"[rag] skipped {path.name}: needs a 'title:' header, a --- line and some text")
            continue
        start = pd.Timestamp(meta["date_start"]) if meta.get("date_start") else None
        end = pd.Timestamp(meta["date_end"]) if meta.get("date_end") else start
        docs.append({"file": path.name, "title": meta["title"], "source": meta.get("source", ""),
                     "start": start, "end": end, "text": body.strip().lstrip("-").strip()})
    return docs


# ---- 2. split into chunks --------------------------------------------------------------------------
def _split_long(para):
    """Cut a very long paragraph (common in PDFs) into pieces of about CHUNK_WORDS words, at sentence ends."""
    if len(para.split()) <= CHUNK_WORDS:
        return [para]
    pieces, current = [], []
    for sentence in re.split(r"(?<=[.!?])\s+", para):
        words = sentence.split()
        while len(words) > CHUNK_WORDS:                    # no punctuation at all: cut by word count
            pieces.append(" ".join(words[:CHUNK_WORDS]))
            words = words[CHUNK_WORDS:]
        sentence = " ".join(words)
        if current and len(" ".join(current).split()) + len(words) > CHUNK_WORDS:
            pieces.append(" ".join(current))
            current = []
        if sentence:
            current.append(sentence)
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_doc(doc):
    """Group paragraphs into chunks of about CHUNK_WORDS words (long paragraphs are split first)."""
    chunks, current = [], []
    paragraphs = [piece for p in doc["text"].split("\n\n") if p.strip() for piece in _split_long(p.strip())]
    for para in paragraphs:
        if current and sum(len(p.split()) for p in current) + len(para.split()) > CHUNK_WORDS:
            chunks.append("\n\n".join(current))
            current = []
        current.append(para)
    if current:
        chunks.append("\n\n".join(current))
    return [{**{k: doc[k] for k in ("file", "title", "source", "start", "end")}, "text": t} for t in chunks]


# ---- 3a. embeddings (Gemini) -----------------------------------------------------------------------
_genai_client = None


def _client():
    global _genai_client
    if _genai_client is None:
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not found")
        from google import genai
        _genai_client = genai.Client(api_key=key)
    return _genai_client


def _gemini_embedder(texts, task_type):
    """Ask Gemini for one vector per text. Waits and retries on temporary errors."""
    from google.genai import errors, types
    for attempt in range(1, 6):
        try:
            result = _client().models.embed_content(
                model=EMBED_MODEL, contents=texts,
                config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIMS))
            return np.array([e.values for e in result.embeddings], dtype=float)
        except errors.APIError as exc:
            if exc.code in (429, 500, 503, 504) and attempt < 5:
                wait = 30 * attempt
                print(f"[rag] embedding error {exc.code}, waiting {wait} s (attempt {attempt}/5)")
                time.sleep(wait)
                continue
            raise


def _normalise(vectors):
    """Scale every vector to length 1, so that a dot product equals cosine similarity."""
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _cache_path(cache_file, embedder):
    if cache_file is not None:
        return Path(cache_file)
    if embedder is None:
        return CACHE_DIR / f"{EMBED_MODEL}_{EMBED_DIMS}.json"
    return None                                          # an injected (test) embedder gets no disk cache


def _embed_chunks(texts, embedder=None, cache_file=None):
    """Vectors for all chunk texts. Only texts not already in the cache are sent to the API."""
    embed = embedder or _gemini_embedder
    pause = EMBED_PAUSE if embedder is None else 0
    path = _cache_path(cache_file, embedder)
    cache = json.loads(path.read_text()) if path and path.exists() else {}
    key = lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()
    missing = [t for t in dict.fromkeys(texts) if key(t) not in cache]
    if missing:
        print(f"[rag] embedding {len(missing)} chunks ({len(texts) - len(missing)} already cached)")
    for i in range(0, len(missing), EMBED_BATCH):
        batch = missing[i:i + EMBED_BATCH]
        for text, vector in zip(batch, _normalise(embed(batch, "RETRIEVAL_DOCUMENT"))):
            cache[key(text)] = vector.tolist()
        if path:
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(cache))           # saved after every batch, so progress survives a crash
        if i + EMBED_BATCH < len(missing):
            print(f"[rag]   {min(i + EMBED_BATCH, len(missing))}/{len(missing)} done")
            time.sleep(pause)
    return np.array([cache[key(t)] for t in texts])


# ---- 3b. build the index ---------------------------------------------------------------------------
_index = None


def _choose_backend():
    wanted = os.getenv("RAG_BACKEND", "auto").lower()
    if wanted == "tfidf":
        return "tfidf"
    if wanted == "gemini" or os.getenv("GEMINI_API_KEY"):
        return "gemini"
    return "tfidf"


def build_index(docs_dir=DOCS_DIR, backend=None, embedder=None, cache_file=None):
    global _index
    chunks = [c for d in load_docs(docs_dir) for c in chunk_doc(d)]
    if not chunks:
        _index = {"backend": "tfidf", "chunks": [], "vectorizer": None, "matrix": None, "min_score": 1.0}
        return _index
    # the title is added to each chunk's searchable text, so a chunk keeps its context
    texts = [c["title"] + ". " + c["text"] for c in chunks]
    backend = "gemini" if embedder is not None else (backend or _choose_backend())

    if backend == "gemini":
        try:
            matrix = _embed_chunks(texts, embedder, cache_file)
            min_score = float(os.getenv("RAG_MIN_SCORE", DEFAULT_MIN_SCORE["gemini"]))
            _index = {"backend": "gemini", "chunks": chunks, "matrix": matrix, "vectorizer": None,
                      "embedder": embedder or _gemini_embedder, "min_score": min_score}
            print(f"[rag] backend: embeddings ({EMBED_MODEL}), {len(chunks)} chunks, cut-off {min_score}")
            return _index
        except Exception as exc:                          # no key, no network, quota: fall back, do not crash
            print(f"[rag] embeddings unavailable ({type(exc).__name__}: {exc}); falling back to TF-IDF. "
                  f"Progress is cached, so a later run continues where this one stopped.")

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform(texts)
    min_score = float(os.getenv("RAG_MIN_SCORE", DEFAULT_MIN_SCORE["tfidf"])) if backend == "tfidf" else DEFAULT_MIN_SCORE["tfidf"]
    _index = {"backend": "tfidf", "chunks": chunks, "vectorizer": vectorizer, "matrix": matrix, "min_score": min_score}
    print(f"[rag] backend: TF-IDF word matching, {len(chunks)} chunks, cut-off {min_score}")
    return _index


# ---- 4. search -------------------------------------------------------------------------------------
def scores_for(index, query):
    """Relevance of every chunk to the query (higher = more relevant)."""
    if index["backend"] == "gemini":
        query_vector = _normalise(index["embedder"]([query], "RETRIEVAL_QUERY"))[0]
        return index["matrix"] @ query_vector
    return linear_kernel(index["vectorizer"].transform([query]), index["matrix"])[0]


def _overlaps(chunk, lo, hi):
    """General background (no dates) is always eligible; dated documents must overlap the window."""
    if chunk["start"] is None or (lo is None and hi is None):
        return True
    lo = lo or pd.Timestamp.min
    hi = hi or pd.Timestamp.max
    return chunk["start"] <= hi and chunk["end"] >= lo


def search(query, start_date=None, end_date=None, top_k=4):
    index = _index or build_index()
    if not index["chunks"]:
        return []
    lo = pd.Timestamp(start_date) if start_date else None
    hi = pd.Timestamp(end_date) if end_date else None
    scores = scores_for(index, query)
    ranked = sorted(zip(scores, index["chunks"]), key=lambda pair: -pair[0])
    out = []
    for score, chunk in ranked:
        if score < index["min_score"] or len(out) == top_k:
            break
        if _overlaps(chunk, lo, hi):
            out.append({"title": chunk["title"], "source": chunk["source"], "score": round(float(score), 2),
                        "covers": (f"{chunk['start']:%Y-%m-%d} to {chunk['end']:%Y-%m-%d}" if chunk["start"] is not None
                                   else "general background"),
                        "text": chunk["text"]})
    return out


# ---- the tool the agent sees -----------------------------------------------------------------------
def search_documents(query, start_date=None, end_date=None):
    """Passages from the document library that may help explain an event."""
    results = search(query, start_date, end_date)
    if not results:
        return {"results": [], "note": "No relevant document found. Say so plainly; do not guess a reason."}
    return {"results": results}


SEARCH_SPEC = {
    "name": "search_documents",
    "description": ("Search the library of public documents (regulator and system-operator reports, news, market "
                    "notes) for passages that may explain an event. Give keywords and the UK date range of the "
                    "event. Returns passages with title and source, or an empty list if nothing relevant exists. "
                    "Passages are evidence to cite, not proof of cause."),
    "parameters": {"type": "object",
                   "properties": {"query": {"type": "string", "description": "Keywords, e.g. 'low wind evening peak prices'"},
                                  "start_date": {"type": "string", "description": "Event start, YYYY-MM-DD (optional)"},
                                  "end_date": {"type": "string", "description": "Event end, YYYY-MM-DD (optional)"}},
                   "required": ["query"]},
}