from sentence_transformers import SentenceTransformer
from ingest import load_pdf
from chunk import chunk_documents

model = SentenceTransformer("all-MiniLM-L6-v2")

docs = load_pdf("data/raw/paper.pdf")
chunks = chunk_documents(docs)

texts = [chunk["text"] for chunk in chunks]
embeddings = model.encode(texts, normalize_embeddings=True)

print("Shape:", embeddings.shape)
print("First vector:", embeddings[0][:10])

#Sementic search example
#query = "What is the main contribution of the paper?"
query = "How does correlated quantization improve distributed mean estimation when client inputs are similar?"
query_vector = model.encode(query, normalize_embeddings=True)

scores = embeddings @ query_vector

top_indices = scores.argsort()[::-1][:8]

for i in top_indices:
    print("Score:", scores[i])
    print("Page:", chunks[i]["page"])
    print(chunks[i]["text"])
    print()