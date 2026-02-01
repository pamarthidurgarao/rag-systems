def chunk_text(text, size=500, overlap=50):
    chunks = []
    start = 0

    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap

    return chunks


import os
import requests
import faiss
import numpy as np
from config import *
from pdf_loader import load_pdf


def embed(text: str):
    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={
            "model": EMBED_MODEL,
            "prompt": text
        }
    )
    response.raise_for_status()
    return response.json()["embedding"]


documents = []
metadata = []

for file in os.listdir("data"):
    if not file.endswith(".pdf"):
        continue

    pdf_path = os.path.join("data", file)
    text = load_pdf(pdf_path)

    chunks = chunk_text(text)

    for chunk in chunks:
        documents.append(chunk)
        metadata.append({"source": file})


print(f"Total chunks: {len(documents)}")

# Generate embeddings
embeddings = []
for doc in documents:
    embeddings.append(embed(doc))

embeddings = np.array(embeddings).astype("float32")

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Persist
faiss.write_index(index, "index.faiss")
np.save("docs.npy", documents)
np.save("meta.npy", metadata)

print("✅ PDF ingestion & indexing complete")
