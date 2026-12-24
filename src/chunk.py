from ingest import load_pdf


def chunk_documents(documents, chunk_size=150, overlap=30):

    if not 0 <= overlap < chunk_size:
        raise ValueError("Overlap must be between 0 and chunk_size - 1")
    chunks = []
    step = chunk_size - overlap

    for doc in documents:
        words = doc["text"].split()

        for start in range(0, len(words), step):
            end = start + chunk_size
            chunks.append({
                "text": " ".join(words[start:end]),
                "source": doc["source"],
                "page": doc["page"]
            })

            if end >= len(words):
                break

    return chunks


if __name__ == "__main__":
    docs = load_pdf("data/raw/paper.pdf")
    chunks = chunk_documents(docs)
    print("Total chunks:", len(chunks))
    if chunks:
        print(chunks[0])
