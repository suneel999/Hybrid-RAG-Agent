from document_load import read_file

from chunkdata import chunk

from createembeddings import createembedings

from storeEmbeddings import storeEmbedding

from vectordb import create_collection

filepath = "./docs/sam.txt"

# Read document
data = read_file(filepath)

chunks = chunk(data)

print("Total chunks:", len(chunks))

embedings = createembedings(chunks)

# make sure the "people" collection exists in Qdrant before uploading
create_collection()

storeEmbedding(filepath, chunks, embedings)

print(embedings)