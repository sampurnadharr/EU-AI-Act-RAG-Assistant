"""Step 6: ask a question, see which chunks each strategy retrieves.

Run:  python src/search.py "What are the obligations of deployers of high-risk AI systems?"
      python src/search.py "Was ist ein KI-System?" --lang de
      python src/search.py "..." --collections ai_act_en_article ai_act_de_article

No LLM yet - this is only the "R" in RAG. Look at whether the right
articles come back; tomorrow the LLM writes an answer from them.
"""
import argparse
import os

import ollama
from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv()
client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3")

parser = argparse.ArgumentParser()
parser.add_argument("question")
parser.add_argument("--lang", default="en", help="which index to search (en/de)")
parser.add_argument("--collections", nargs="+", help="override which collections to search")
parser.add_argument("-k", type=int, default=5, help="how many chunks to return")
args = parser.parse_args()

collections = args.collections or [f"ai_act_{args.lang}_fixed", f"ai_act_{args.lang}_article"]
query_vector = ollama.embed(model=EMBED_MODEL, input=args.question).embeddings[0]

for name in collections:
    print(f"\n=== {name} ===")
    hits = client.query_points(collection_name=name, query=query_vector, limit=args.k).points
    for rank, hit in enumerate(hits, start=1):
        preview = hit.payload["text"][:110].replace("\n", " ")
        print(f"{rank}. score {hit.score:.3f}  {', '.join(hit.payload['articles'])}")
        print(f"   {preview}...")
