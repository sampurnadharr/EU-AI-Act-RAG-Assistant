"""Day 1 smoke test: is everything talking to each other?

Checks three things:
  1. Qdrant is reachable (the vector database).
  2. Ollama can produce an embedding (text -> vector).
  3. Ollama can answer a chat message (the LLM).

Run:  python src/check_setup.py
"""
import os

import ollama
from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv()
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3")
CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2")

# 1. Qdrant
client = QdrantClient(url=QDRANT_URL)
print("Qdrant OK, collections:", client.get_collections().collections)

# 2. Embeddings: two sentences with the same meaning in EN and DE
#    should end up close together. This is why we use a multilingual model.
texts = [
    "High-risk AI systems must be registered.",
    "Hochrisiko-KI-Systeme müssen registriert werden.",
    "The weather in Bremen is rainy today.",
]
vectors = ollama.embed(model=EMBED_MODEL, input=texts).embeddings
print(f"Embedding OK, dimension = {len(vectors[0])}")


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb)


print(f"  EN vs DE (same meaning):   {cosine(vectors[0], vectors[1]):.3f}")
print(f"  EN vs weather (unrelated): {cosine(vectors[0], vectors[2]):.3f}")
print("  -> the first number should be clearly higher than the second.")

# 3. Chat model
reply = ollama.chat(
    model=CHAT_MODEL,
    messages=[{"role": "user", "content": "In one sentence: what is the EU AI Act?"}],
)
print("Chat OK:", reply.message.content)
