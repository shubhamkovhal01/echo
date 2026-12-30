"""Show what the document search sees for a query, ignoring the score cut-off and the date filter.

    python debug_search.py low wind price spike evening
    python debug_search.py --docs=some/other/folder low wind
    python debug_search.py --tfidf 15 September 2020 low wind      # force the word-matching backend

Use it when the agent says "no document found" and you want to know whether the library really has nothing
or the search just missed. Chunks scoring at or above the cut-off would be returned to the agent.
To calibrate the cut-off for embeddings: run a query you KNOW the library answers and one it cannot answer,
then set RAG_MIN_SCORE in .env between the two sets of scores.
"""
import sys

from src import rag

if __name__ == "__main__":
    args = sys.argv[1:]
    docs_dir, backend = rag.DOCS_DIR, None
    while args and args[0].startswith("--"):
        flag = args.pop(0)
        if flag.startswith("--docs="):
            docs_dir = flag.split("=", 1)[1]
        elif flag == "--tfidf":
            backend = "tfidf"
    query = " ".join(args) or "low wind high demand price spike"

    index = rag.build_index(docs_dir, backend=backend)
    if not index["chunks"]:
        raise SystemExit(f"No documents loaded from {docs_dir}. Run fetch_docs.py first.")
    scores = rag.scores_for(index, query)
    print(f'\nquery: "{query}"')
    print(f"backend: {index['backend']}   chunks: {len(index['chunks'])}   cut-off: {index['min_score']}\n")
    for i in scores.argsort()[::-1][:8]:
        chunk = index["chunks"][i]
        covers = "general" if chunk["start"] is None else f"{chunk['start']:%Y-%m-%d}..{chunk['end']:%Y-%m-%d}"
        mark = "PASS" if scores[i] >= index["min_score"] else "    "
        print(f"{scores[i]:.3f} {mark} [{covers}] {chunk['title'][:48]}")
        print(f"             {chunk['text'][:130].replace(chr(10), ' ')}...")