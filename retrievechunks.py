from vectordb import client, collection_name   # reuse the one shared client



def retrieve_chunks(embedding, limit=3):

    # 2. Search Qdrant
    results = client.query_points(
        collection_name=collection_name,
        query=embedding,
        limit=limit
    )

    # 3. Extract matching text chunks
    retrieved_chunks = []

    for point in results.points:
        retrieved_chunks.append({
            "id": point.id,   # needed so RRF can match the same chunk in both lists
            "text": point.payload["text"],
            "score": point.score,
            "filepath": point.payload["filepath"]
        })

    return retrieved_chunks
