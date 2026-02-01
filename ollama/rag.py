import faiss
import numpy as np
import requests
from config import OLLAMA_URL, EMBED_MODEL, LLM_MODEL, TOP_K


# ---------------------------------------------------
# Load FAISS index and stored documents
# ---------------------------------------------------

print("Loading vector index...")

index = faiss.read_index("index.faiss")
documents = np.load("docs.npy", allow_pickle=True)
metadata = np.load("meta.npy", allow_pickle=True)

print(f"Loaded {len(documents)} document chunks")


# ---------------------------------------------------
# Ollama embedding function
# ---------------------------------------------------

def embed(text: str) -> np.ndarray:
    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={
            "model": EMBED_MODEL,
            "prompt": text
        },
        timeout=60
    )
    response.raise_for_status()
    return np.array(response.json()["embedding"], dtype="float32")


# ---------------------------------------------------
# Retrieve relevant chunks from FAISS
# ---------------------------------------------------

def retrieve(query: str, top_k: int = TOP_K):
    query_embedding = embed(query).reshape(1, -1)

    distances, indices = index.search(query_embedding, top_k)

    results = []
    for i in indices[0]:
        results.append(documents[i])

    return results


# ---------------------------------------------------
# Build RAG prompt
# ---------------------------------------------------

def build_prompt(context_chunks, question: str) -> str:
    context_text = "\n\n".join(context_chunks)

    return f"""
You are a helpful assistant.
Answer ONLY using the context below.
If the answer is not present, say "I don't know".

Context:
{context_text}

Question:
{question}
"""


# ---------------------------------------------------
# Call Ollama LLM
# ---------------------------------------------------

def ask_llm(prompt: str) -> str:
    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False
        },
        timeout=1200
    )
    response.raise_for_status()
    return response.json()["response"]


# ---------------------------------------------------
# Main chat loop
# ---------------------------------------------------

def main():
    print("\n📚 PDF RAG System (Ollama)")
    print("Type 'exit' to quit\n")

    while True:
        question = input("❓ Question: ").strip()

        if question.lower() == "exit":
            print("👋 Goodbye!")
            break

        # Retrieve context
        context_chunks = retrieve(question)

        # Build prompt
        prompt = build_prompt(context_chunks, question)

        # Get answer
        answer = ask_llm(prompt)

        print("\n💡 Answer:")
        print(answer)
        print("-" * 80)


if __name__ == "__main__":
    main()
