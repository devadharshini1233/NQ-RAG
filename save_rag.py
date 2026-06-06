import pickle
import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pymilvus import MilvusClient

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
EMBED_MODEL    = "all-MiniLM-L6-v2"
GEMINI_MODEL   = "gemini-2.5-flash"
TOP_K          = 5
EMBED_DIM      = 384
BATCH_SIZE     = 1000
MILVUS_DB      = "nq_rag.db"
COLLECTION     = "nq_open"
PICKLE_FILE    = "rag_model.pkl"

if __name__ == "__main__":
    # Open a single MilvusClient for the entire script
    client = MilvusClient(MILVUS_DB)
    embedder = SentenceTransformer(EMBED_MODEL)

    rag_state = {
        "embed_model":    EMBED_MODEL,
        "gemini_model":   GEMINI_MODEL,
        "gemini_api_key": GEMINI_API_KEY,
        "milvus_db":      MILVUS_DB,
        "collection":     COLLECTION,
        "embed_dim":      EMBED_DIM,
        "top_k":          TOP_K,
        "embedder":       embedder,
    }

    with open(PICKLE_FILE, "wb") as f:
        pickle.dump(rag_state, f)

    client.close()
    print(f"RAG model saved to {PICKLE_FILE}")
