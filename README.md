# Natural Questions RAG Chat

A Retrieval-Augmented Generation (RAG) application built on the [NQ-Open dataset](https://github.com/google-research-datasets/natural-questions/tree/master/nq_open), using Milvus Lite as the vector store and Google Gemini as the LLM, with a Streamlit chat interface.

## Architecture

```
User Query
    │
    ▼
SentenceTransformer         ← embeds the query (all-MiniLM-L6-v2)
    │
    ▼
Milvus Lite (nq_rag.db)     ← cosine similarity search over stored vectors
    │
    ▼
Top-K retrieved chunks
    │
    ▼
Gemini LLM                  ← generates answer from retrieved context
    │
    ▼
Streamlit Chat UI           ← displays answer + retrieved context
```

## Project Structure

```
RAG/
├── rag_app.py          # Core RAG pipeline (download, embed, retrieve, generate)
├── save_rag.py         # Serialises the RAG model state to a pickle file
├── load_rag.py         # CLI interface using the saved pickle
├── chat_app.py         # Streamlit chat interface
├── .env                # Gemini API key (never commit this)
├── requirements.txt    # Python dependencies
├── nq_rag.db/          # Milvus Lite local vector database (auto-created)
├── rag_model.pkl       # Pickled model state (auto-created)
├── NQ-open.train.jsonl # Downloaded NQ-Open train split (auto-downloaded)
└── NQ-open.dev.jsonl   # Downloaded NQ-Open dev split (auto-downloaded)
```

## Setup

### 1. Create and activate virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure your Gemini API key

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your_gemini_api_key_here
```

Get a key from [https://aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey).

## Usage

### Step 1 — Build the RAG pipeline

Downloads the dataset, embeds all documents into Milvus, and saves the model state to `rag_model.pkl`. This only needs to be run once.

```bash
python rag_app.py
```

### Step 2 — Save the model to pickle

```bash
python save_rag.py
```

### Step 3 — Launch the chat interface

```bash
streamlit run chat_app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### (Optional) CLI chat

```bash
python load_rag.py
```

## How It Works

| Step | Script | Description |
|------|--------|-------------|
| Download | `rag_app.py` | Fetches `NQ-open.train.jsonl` and `NQ-open.dev.jsonl` from GitHub. Skips if already present. |
| Parse | `rag_app.py` | Each record is formatted as `Q: <question> A: <answer>` and stored as a document. |
| Embed | `rag_app.py` | Documents are encoded using `all-MiniLM-L6-v2` (384-dim vectors) in batches of 1000. |
| Store | `rag_app.py` | Vectors are inserted into a local Milvus Lite collection with cosine similarity. Skips if collection already has data. |
| Retrieve | `rag_app.py` | Query is embedded and top-5 most similar documents are fetched from Milvus. |
| Generate | `rag_app.py` | Retrieved chunks are passed as context to Gemini to produce a grounded answer. |
| Pickle | `save_rag.py` | Saves embedder + config to `rag_model.pkl`. Milvus vectors stay in `nq_rag.db`. |
| Chat UI | `chat_app.py` | Loads pickle, reconnects to Milvus, and serves a Streamlit chat interface with context expander. |

## Dataset

- Source: [google-research-datasets/natural-questions](https://github.com/google-research-datasets/natural-questions/tree/master/nq_open)
- Train split: ~300K question-answer pairs
- Dev split: ~3.6K question-answer pairs

## Dependencies

| Package | Purpose |
|---------|---------|
| `sentence-transformers` | Document and query embedding |
| `pymilvus[milvus_lite]` | Local vector database |
| `google-generativeai` | Gemini LLM API |
| `streamlit` | Chat UI |
| `python-dotenv` | Load API key from `.env` |
| `torch` / `torchvision` | Backend for sentence-transformers |

## Notes

- `nq_rag.db` persists embeddings across runs — documents are only embedded once.
- `rag_model.pkl` stores the `SentenceTransformer` object and config. Re-run `save_rag.py` if you change any config values.
- The Gemini API key is always read from `.env` at runtime, not from the pickle.
- Add `.env` and `rag_model.pkl` to `.gitignore` before committing.

## .gitignore

```
.env
rag_model.pkl
nq_rag.db/
NQ-open.train.jsonl
NQ-open.dev.jsonl
venv/
__pycache__/
```
