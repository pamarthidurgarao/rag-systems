import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from config import *
from pdf_loader import load_pdf


def chunk_text(text, size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


print("Loading embedding model...")
embedder = SentenceTransformer(EMBED_MODEL)

documents = []
metadata = []

for file in os.listdir("data"):
    if not file.endswith(".pdf"):
        continue

    text = load_pdf(f"data/{file}")
    chunks = chunk_text(text)

    for chunk in chunks:
        documents.append(chunk)
        metadata.append({"source": file})

print(f"Total chunks: {len(documents)}")

# Create embeddings
embeddings = embedder.encode(documents, show_progress_bar=True)
embeddings = np.array(embeddings).astype("float32")

# FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Save
faiss.write_index(index, "index.faiss")
np.save("docs.npy", documents)
np.save("meta.npy", metadata)

print("✅ Ingestion complete")
