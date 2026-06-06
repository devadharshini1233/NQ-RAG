import pickle
import streamlit as st
import google.generativeai as genai
from pymilvus import MilvusClient
from rag_app import retrieve, generate_answer, GEMINI_API_KEY, GEMINI_MODEL

PICKLE_FILE = "rag_model.pkl"

st.set_page_config(page_title="NQ RAG Chat", page_icon="🔍")
st.title("🔍 Natural Questions RAG Chat")

# ── Load model once per session ───────────────────────────────────────────────
@st.cache_resource
def load_rag():
    with open(PICKLE_FILE, "rb") as f:
        state = pickle.load(f)
    genai.configure(api_key=GEMINI_API_KEY)   # always read from rag_app.py, not pickle
    client = MilvusClient(state["milvus_db"])
    client.load_collection(state["collection"])
    return {
        "embedder":  state["embedder"],
        "client":    client,
        "llm":       genai.GenerativeModel(GEMINI_MODEL),
        "top_k":     state["top_k"],
    }

rag = load_rag()

# ── Chat history ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Chat input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask a question about the dataset …"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving & generating …"):
            chunks = retrieve(prompt, rag["client"], rag["embedder"], k=rag["top_k"])
            answer = generate_answer(prompt, chunks, rag["llm"])
        st.markdown(answer)

        with st.expander("📄 Retrieved context"):
            for i, chunk in enumerate(chunks, 1):
                st.markdown(f"**{i}.** {chunk}")

    st.session_state.messages.append({"role": "assistant", "content": answer})
