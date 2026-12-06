
def chunk(data, chunk_size=500, overlap=50):

    paragraphs = [
        p.strip()
        for p in data.split("\n\n")
        if p.strip()
    ]

    chunks = []

    for paragraph in paragraphs:

        if len(paragraph) <= chunk_size:
            chunks.append(paragraph)

        else:
            start = 0

            while start < len(paragraph):

                end = start + chunk_size

                chunks.append(paragraph[start:end])

                start += chunk_size - overlap

    return chunks
