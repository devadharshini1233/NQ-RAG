import pickle
import google.generativeai as genai
from pymilvus import MilvusClient
from rag_app import retrieve, generate_answer

PICKLE_FILE = "rag_model.pkl"

if __name__ == "__main__":
    print(f"Loading RAG model from {PICKLE_FILE} …")
    with open(PICKLE_FILE, "rb") as f:
        state = pickle.load(f)

    embedder  = state["embedder"]
    client    = MilvusClient(state["milvus_db"])

    genai.configure(api_key=state["gemini_api_key"])
    llm_model = genai.GenerativeModel(state["gemini_model"])

    print("RAG system ready. Type 'exit' to quit.\n")
    while True:
        query = input("Question: ").strip()
        if query.lower() in ("exit", "quit", ""):
            break
        chunks = retrieve(query, client, embedder, k=state["top_k"])
        answer = generate_answer(query, chunks, llm_model)
        print(f"Answer: {answer}\n")
