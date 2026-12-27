import chromadb
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(path="data/chroma")
collection = client.get_collection(
    name="research_papers",
    embedding_function=None
)
model = SentenceTransformer("all-MiniLM-L6-v2")


def retrieve(question: str, top_k: int = 8) -> list[dict]:
    query_vector = model.encode(question, normalize_embeddings=True)
    results = collection.query(
        query_embeddings=[query_vector.tolist()],
        n_results=top_k
    )

    return [
        {
            "text": text,
            "source": meta["source"],
            "page": meta["page"],
            "score": 1 - distance
        }
        for text, meta, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        )
    ]


if __name__ == "__main__":
    question = input("Ask a question: ")
    for chunk in retrieve(question):
        print(chunk)