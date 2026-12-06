# Day 1 - HW1: RRF (Reciprocal Rank Fusion)  --  FILL IN THE BLANKS
#
# Replace every  ____  with your code. There are only 3 blanks.
# Then run:  python rrf.py   and check the result at the bottom.


def rrf(dense_results, bm25_results, k=60, limit=5):

    scores = {}   # chunk id -> total RRF points      e.g. {"A": 0.0325}
    chunks = {}   # chunk id -> the chunk dict itself  (so we can return its text later)

    # ---- STEP 1: give points to every chunk in the DENSE list ----
    for rank, item in enumerate(dense_results, start=1):     # rank = 1, 2, 3 ...
        chunk_id = item["id"]
        chunks[chunk_id] = item

        # BLANK 1: points for this rank.  Formula:  1 / (k + rank)
        points = 1 / (k+ rank)

        scores[chunk_id] = scores.get(chunk_id, 0) + points

    # ---- STEP 2: do the SAME for the BM25 list ----
    # BLANK 2: write the loop yourself. Copy STEP 1 and change ONE word.
    for rank, item in enumerate(bm25_results, start=1):     # rank = 1, 2, 3 ...
        chunk_id = item["id"]
        chunks[chunk_id] = item

        # BLANK 1: points for this rank.  Formula:  1 / (k + rank)
        points = 1 / (k + rank)

        scores[chunk_id] = scores.get(chunk_id, 0) + points

    

    # ---- STEP 3: sort ids by score, biggest first ----
    best_ids = sorted(scores, key=scores.get, reverse=True)

    # ---- STEP 4: return the top `limit` chunks ----
    # BLANK 3: take the first `limit` ids from best_ids,
    #          and turn each id back into its chunk using the `chunks` dict.
    #          Hint: a for loop + .append()  OR  a list comprehension
    results = []
    for i in best_ids[:limit]:
        results.append(chunks[i])

    return results


# ------------------------------------------------------------------
# TEST - don't change this part. It uses the example from the lesson.
# Dense: A, B, C     BM25: C, A, D
# Expected final order: A, C, B
# ------------------------------------------------------------------
if __name__ == "__main__":
    dense = [{"id": "A"}, {"id": "B"}, {"id": "C"}]
    bm25 = [{"id": "C"}, {"id": "A"}, {"id": "D"}]

    result = rrf(dense, bm25, limit=3)
    ids = [item["id"] for item in result]

    print("Your result :", ids)
    print("Expected    :", ["A", "C", "B"])
    print("PASS ✅" if ids == ["A", "C", "B"] else "Not yet ❌ - check your blanks")
