# Day 1 - BM25 (sparse / lexical / keyword) search
#
# Idea: score each chunk by how well its WORDS match the query words.
#   TF  = how many times the query word is in the chunk     (more = better)
#   IDF = how rare the word is across all chunks            (rare = more important)
#   length normalization = long chunks don't win just for being long
# rank_bm25 does all this math for us.

import re
from rank_bm25 import BM25Okapi
from vectordb import client, collection_name


def tokenize(text):
    # "Sam Altman, born 1985!" -> ["sam", "altman", "born", "1985"]
    # lowercase so "Chicago" and "chicago" match; \w+ keeps only words/numbers
    return re.findall(r"\w+", text.lower())


def load_all_chunks():
    # BM25 needs ALL chunk texts in memory to count words.
    # We read them back from Qdrant, so ids are the SAME ids the dense search returns.
    # (same ids = later RRF can merge the two lists)
    chunks = []
    next_page = None

    while True:
        points, next_page = client.scroll(
            collection_name=collection_name,
            limit=100,
            offset=next_page,
            with_payload=True,
            with_vectors=False,   # we only need text, not the 1536 numbers
        )
        for p in points:
            chunks.append({
                "id": p.id,
                "text": p.payload["text"],
                "filepath": p.payload["filepath"],
            })
        if next_page is None:     # no more pages
            break

    return chunks


# build the BM25 index once, when this file is imported
all_chunks = load_all_chunks()
bm25 = BM25Okapi([tokenize(c["text"]) for c in all_chunks])


def bm25_search(query, limit=5):
    scores = bm25.get_scores(tokenize(query))   # one score per chunk

    # pair each chunk with its score, sort best first, keep top `limit`
    ranked = sorted(zip(all_chunks, scores), key=lambda pair: pair[1], reverse=True)

    results = []
    for chunk, score in ranked[:limit]:
        results.append({**chunk, "score": float(score)})
    return results


if __name__ == "__main__":
    # quick test: run  python bm25search.py
    print("Chunks loaded:", len(all_chunks))
    for r in bm25_search("Loopt Green Dot acquired", limit=3):
        print(f"\n{r['score']:.2f}  |  {r['text'][:150]}...")
