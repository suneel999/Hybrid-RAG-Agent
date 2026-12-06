
from qdrant_client.models import Distance, VectorParams, PointStruct, Document
from vectordb import client, collection_name
from uuid import uuid4

 # create collection

# client.create_collection(
#     collection_name="people",
#     vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
# )


def storeEmbedding(filepath, chunks, embedings):

    if len(chunks) != len(embedings):
        raise ValueError("Chunks and embeddings count mismatch")

    points = []

    for text, embedding in zip(chunks, embedings, strict=True):

        points.append(
            PointStruct(
                id=str(uuid4()),
                vector=embedding,
                payload={
                    "filepath": filepath,
                    "text": text
                }
            )
        )

    # Upload in batches
    batch_size = 32

    for i in range(0, len(points), batch_size):

        batch = points[i:i + batch_size]

        client.upsert(
            collection_name=collection_name,
            points=batch,
            wait=True
        )

        print(f"Uploaded {min(i + batch_size, len(points))}/{len(points)}")

    print("All embeddings stored successfully!")
