import chromadb
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(path="data/chroma")
collection = client.get_collection(
    name="research_papers",
    embedding_function=None
)

model = SentenceTransformer("all-MiniLM-L6-v2")
question = input("Ask a question: ")
query_vector = model.encode(question, normalize_embeddings=True)

results = collection.query(
    query_embeddings=[query_vector.tolist()],
    n_results=8
)

for text, meta, distance in zip(
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0]
):
    print("Score:", 1 - distance)
    print("Page:", meta["page"])
    print(text)
    print()