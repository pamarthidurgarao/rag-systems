import faiss
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer
from config import *


# Load models
print("Loading models...")
embedder = SentenceTransformer(EMBED_MODEL)

tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)

# Load FAISS index
index = faiss.read_index("index.faiss")
documents = np.load("docs.npy", allow_pickle=True)


def retrieve(query, top_k=TOP_K):
    query_vec = embedder.encode([query]).astype("float32")
    distances, indices = index.search(query_vec, top_k)
    return [documents[i] for i in indices[0]]


def build_prompt(context, question):
    context_text = "\n\n".join(context)

    return f"""
Answer the question using ONLY the context below.
If the answer is not present, say "I don't know".

Context:
{context_text}

Question:
{question}
"""


def ask_llm(prompt):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(
        **inputs,
        max_new_tokens=256
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def main():
    print("\n📚 Hugging Face RAG System")
    print("Type 'exit' to quit\n")

    while True:
        question = input("❓ Question: ").strip()
        if question.lower() == "exit":
            break

        context = retrieve(question)
        prompt = build_prompt(context, question)
        answer = ask_llm(prompt)

        print("\n💡 Answer:")
        print(answer)
        print("-" * 80)


if __name__ == "__main__":
    main()
