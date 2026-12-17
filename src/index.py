"""Step 5: chunk, embed and store in Qdrant - both strategies.

Run:  python src/index.py en      (or: de)

Creates two Qdrant collections, e.g. ai_act_en_fixed and ai_act_en_article,
and saves the chunks to data/chunks/*.jsonl so you can open and inspect them.
"""
import json
import os
import sys
import time
from pathlib import Path

import ollama
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from chunking import chunk_by_article, chunk_fixed, split_sections

load_dotenv()
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3")


def embed(texts: list[str], batch: int = 16) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), batch):
        vectors += ollama.embed(model=EMBED_MODEL, input=texts[i:i + batch]).embeddings
        print(f"  embedded {min(i + batch, len(texts))}/{len(texts)}", end="\r")
    print()
    return vectors


def build_collection(client: QdrantClient, name: str, chunks: list[dict]) -> None:
    start = time.time()
    vectors = embed([c["text"] for c in chunks])

    # Start fresh each run so re-indexing never leaves old chunks behind.
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
    )
    points = [PointStruct(id=i, vector=v, payload=c) for i, (v, c) in enumerate(zip(vectors, chunks))]
    for i in range(0, len(points), 64):
        client.upsert(collection_name=name, points=points[i:i + 64])
    print(f"  -> {name}: {len(points)} chunks in {time.time() - start:.0f}s")


def main(lang: str, client: QdrantClient) -> None:
    text = Path(f"data/processed/ai_act_{lang}.clean.md").read_text(encoding="utf-8")
    sections = split_sections(text, lang)
    print(f"{len(sections)} sections (articles + annexes)")

    Path("data/chunks").mkdir(parents=True, exist_ok=True)
    for strategy, chunker in [("fixed", chunk_fixed), ("article", chunk_by_article)]:
        chunks = chunker(sections)
        lengths = sorted(len(c["text"]) for c in chunks)
        print(f"\n[{strategy}] {len(chunks)} chunks, length min/median/max = "
              f"{lengths[0]}/{lengths[len(lengths) // 2]}/{lengths[-1]} chars")
        with open(f"data/chunks/{lang}_{strategy}.jsonl", "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        build_collection(client, f"ai_act_{lang}_{strategy}", chunks)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "en", QdrantClient(url=QDRANT_URL))
