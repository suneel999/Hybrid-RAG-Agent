import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance

# read secrets from the .env file (never write keys in code!)
load_dotenv()

# connect to Qdrant Cloud - the ONLY place in the project that creates the client
client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
    cloud_inference=True,
    timeout=180
)

collection_name = "people"

def create_collection():

    collections = client.get_collections().collections

    existing_collections = [
        collection.name for collection in collections
    ]

    if collection_name in existing_collections:
        print(f"Collection '{collection_name}' already exists")

    else:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=1536,
                distance=Distance.COSINE
            )
        )

        print(f"Collection '{collection_name}' created successfully")