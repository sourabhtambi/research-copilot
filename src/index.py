import chromadb
from sentence_transformers import SentenceTransformer
from ingest import load_pdf
from chunk import chunk_documents

# 1. Prepare the chunks and embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")
chunks = chunk_documents(load_pdf("data/raw/paper.pdf"))
texts = [chunk["text"] for chunk in chunks]
embeddings = model.encode(texts, normalize_embeddings=True)

# 2. Connect to the local database
client = chromadb.PersistentClient(path="data/chroma")

collection = client.get_or_create_collection(
    name="research_papers",
    embedding_function=None,
    configuration={"hnsw": {"space": "cosine"}}
)

# 3. Store the chunks
collection.upsert(
    ids=[f"paper-{i}" for i in range(len(chunks))],
    embeddings=embeddings.tolist(),
    documents=texts,
    metadatas=[
        {"source": c["source"], "page": c["page"]}
        for c in chunks
    ]
)

print("Stored chunks:", collection.count())