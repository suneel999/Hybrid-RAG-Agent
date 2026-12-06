# Day 1 - HW2: Hybrid RAG query  --  FILL IN THE BLANKS
#
# Flow:
#   question --> dense search (top 10) --+
#            --> BM25 search  (top 10) --+--> RRF --> top 3 --> buildContext --> LLM answer
#
# This time the blanks are a bit bigger: each one is ONE line that CALLS a function.
# Look at how each function is defined (open the file) to see what it needs and returns.
# Run:  python hybrid_query.py

from createembeddings import createembedings     # createembedings(list_of_texts) -> list of embeddings
from retrievechunks import retrieve_chunks       # retrieve_chunks(embedding, limit) -> list of chunk dicts
from bm25search import bm25_search               # bm25_search(query, limit) -> list of chunk dicts
from rrf import rrf                              # rrf(dense_results, bm25_results, limit=3) -> top chunks
from buildContext import buildContext            # buildContext(chunks) -> one big text
from generateResponse import generateResponse    # generateResponse(query, context) -> LLM response


# small helper I wrote for you: prints a short view of a list of chunks
def show(title, chunks):
    print(f"\n--- {title} ---")
    for i, c in enumerate(chunks, start=1):
        print(f"{i}. {c['text'][:90]!r}")


query = "Worldcoin"


# ---- STEP 1: DENSE search ----
# Turn the query into an embedding (you did this in query.py - look there!)
[embedding] = createembedings([query])

# BLANK 1: get the top 10 chunks from Qdrant using the embedding
dense_results = retrieve_chunks(embedding, limit= 10)


# ---- STEP 2: BM25 search ----
# BLANK 2: get the top 10 chunks using BM25. Hint: BM25 needs the query TEXT, not the embedding. Why?
bm25_results = bm25_search(query, limit = 10)


# ---- STEP 3: combine with YOUR rrf function ----
# BLANK 3: combine both lists, keep the top 3
hybrid_results = rrf(dense_results, bm25_results)


# ---- look at the 3 lists side by side (useful for HW3) ----
show("DENSE top 3", dense_results[:3])
show("BM25 top 3", bm25_results[:3])
show("HYBRID top 3", hybrid_results)


# ---- STEP 4: build context and ask the LLM ----
# BLANK 4: build the context text from the hybrid chunks
context = buildContext(hybrid_results)

# BLANK 5: get the LLM response
response = generateResponse(query, context)

print("\n=== ANSWER ===")
print(response.output_text)
