
from createembeddings import createembedings
from retrievechunks import retrieve_chunks
from buildContext import buildContext
from generateResponse import generateResponse
query = "when and where sam altman was born"

[embedding] = createembedings([query])
relevant_chunks = retrieve_chunks(embedding, limit=3)

# for i, item in enumerate(relevant_chunks, start=1):

#     print(f"\n{'='*60}")
#     print(f"RESULT {i}")
#     print(f"{'='*60}")

#     print(f"Score    : {item['score']:.4f}")
#     print(f"Source   : {item['filepath']}")
#     print(f"Text     : {item['text'][:300]}...")

#     print(f"{'='*60}")

context = buildContext(relevant_chunks)

response = generateResponse(query,context)

print(response.output_text)