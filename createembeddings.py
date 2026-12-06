from openai import OpenAI

import os
from dotenv import load_dotenv

load_dotenv()   # lets OPENAI_API_KEY come from .env too

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def createembedings(chunks):

    response = client.embeddings.create(
    input= chunks, model="text-embedding-3-small", dimensions=1536, encoding_format = "float")

    embeddings = []

    for item in response.data:
        embeddings.append(item.embedding)
 
    return embeddings
