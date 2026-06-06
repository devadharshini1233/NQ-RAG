import json
import os
import urllib.request
import numpy as np
import google.generativeai as genai
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pymilvus import MilvusClient

load_dotenv()

# ── Configuration ────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
EMBED_MODEL    = "all-MiniLM-L6-v2"
GEMINI_MODEL   = "gemini-2.5-flash"
TOP_K          = 5
EMBED_DIM      = 384
BATCH_SIZE     = 1000
MILVUS_DB      = "nq_rag.db"
COLLECTION     = "nq_open"

# NQ-Open files from GitHub (plain JSONL, no HTML)
NQ_FILES = {
    "train": (
        "https://raw.githubusercontent.com/google-research-datasets/"
        "natural-questions/master/nq_open/NQ-open.train.jsonl",
        "NQ-open.train.jsonl",
    ),
    "dev": (
        "https://raw.githubusercontent.com/google-research-datasets/"
        "natural-questions/master/nq_open/NQ-open.dev.jsonl",
        "NQ-open.dev.jsonl",
    ),
}

# ── 1. Download dataset files from GitHub ────────────────────────────────────
def download_nq():
    for split, (url, dest) in NQ_FILES.items():
        if not os.path.exists(dest):
            print(f"  Downloading {split} split: {url} …")
            urllib.request.urlretrieve(url, dest)
            print(f"  {dest} downloaded.")
        else:
            print(f"  Found cached file: {dest}")

# ── 2. Load & parse dataset ───────────────────────────────────────────────────
def load_nq_dataset():
    data = []
    for _, (_, file_path) in NQ_FILES.items():
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                record   = json.loads(line)
                question = record.get("question", "").strip()
                for ans in record.get("answer", []):
                    data.append(f"Q: {question} A: {ans.strip()}")
    return data

# ── 3. Setup Milvus collection ────────────────────────────────────────────────
def get_milvus_client() -> MilvusClient:
    client = MilvusClient(MILVUS_DB)
    if not client.has_collection(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            dimension=EMBED_DIM,
            metric_type="COSINE",
        )
    client.load_collection(COLLECTION)
    return client

# ── 4. Embed & store into Milvus (skips if already populated) ─────────────────
def build_index(docs: list[str], embedder: SentenceTransformer, client: MilvusClient):
    row_count = client.get_collection_stats(COLLECTION)["row_count"]
    if row_count > 0:
        print(f"  Collection already has {row_count} vectors — skipping embedding.")
        return

    print(f"  Embedding & inserting {len(docs)} docs in batches of {BATCH_SIZE} …")
    for start in range(0, len(docs), BATCH_SIZE):
        batch_texts = docs[start : start + BATCH_SIZE]
        embeddings  = embedder.encode(batch_texts, show_progress_bar=False, convert_to_numpy=True)
        rows = [
            {"id": start + i, "vector": embeddings[i].tolist(), "text": batch_texts[i]}
            for i in range(len(batch_texts))
        ]
        client.insert(collection_name=COLLECTION, data=rows)
        print(f"    Inserted {start + len(batch_texts)}/{len(docs)}", end="\r")
    print()

# ── 5. Retrieve ───────────────────────────────────────────────────────────────
def retrieve(query: str, client: MilvusClient, embedder: SentenceTransformer, k: int = TOP_K):
    q_emb   = embedder.encode([query], convert_to_numpy=True).tolist()
    results = client.search(
        collection_name=COLLECTION,
        data=q_emb,
        limit=k,
        output_fields=["text"],
    )
    return [hit["entity"]["text"] for hit in results[0]]

# ── 6. Generate answer with Gemini ────────────────────────────────────────────
def generate_answer(query: str, context_chunks: list[str], model) -> str:
    context  = "\n".join(f"- {c}" for c in context_chunks)
    prompt   = (
        f"Use only the context below to answer the question concisely.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n"
        f"Answer:"
    )
    return model.generate_content(prompt).text.strip()

# ── 7. RAG pipeline ───────────────────────────────────────────────────────────
def rag(query: str, client: MilvusClient, embedder, llm_model) -> str:
    chunks = retrieve(query, client, embedder)
    return generate_answer(query, chunks, llm_model)

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Fetching dataset from GitHub …")
    download_nq()

    print("Setting up Milvus …")
    embedder  = SentenceTransformer(EMBED_MODEL)
    client    = get_milvus_client()

    # Only loads + embeds on first run; subsequent runs skip straight to querying
    print("Loading & parsing dataset …")
    docs = load_nq_dataset()
    print(f"  {len(docs)} documents loaded.")
    build_index(docs, embedder, client)

    print("Configuring Gemini …")
    genai.configure(api_key=GEMINI_API_KEY)
    llm_model = genai.GenerativeModel(GEMINI_MODEL)

    print("\nRAG system ready. Type 'exit' to quit.\n")
    while True:
        query = input("Question: ").strip()
        if query.lower() in ("exit", "quit", ""):
            break
        answer = rag(query, client, embedder, llm_model)
        print(f"Answer: {answer}\n")
