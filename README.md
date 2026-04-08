# 📄 PDF RAG Pipeline with LangChain & OpenAI

A Retrieval-Augmented Generation (RAG) pipeline built in Jupyter Notebook that lets you query any PDF document using natural language. Powered by LangChain, FAISS vector search, and OpenAI's embeddings + chat models.

---

## 🚀 Features

- Load and parse PDF documents automatically
- Split documents into semantically meaningful chunks
- Embed and index chunks using OpenAI Embeddings + FAISS
- Retrieve only relevant context using similarity score thresholding
- Answer questions grounded strictly in the document — no hallucinations
- Two usage modes: a concise chain and a transparent step-by-step function

---

## 🗂️ Project Structure

```
├── ColumnBasedDB.pdf        # Sample source PDF (replace with your own)
├── rag_pipeline.ipynb       # Main Jupyter Notebook
├── README.md
└── requirement.txt
```

---

## 🛠️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/wizzy-abhishek/RAG-Langchain-
cd RAG-Langchain-
```

### 2. Install dependencies

```bash
pip install -r requirement.txt
```

> **Note:** Use `faiss-gpu` instead of `faiss-cpu` if you have a CUDA-enabled GPU.

---

## ⚙️ Configuration

Set your OpenAI API key as an environment variable (recommended over hardcoding):

```bash
export OPENAI_API_KEY="your-openai-api-key"
```

Then update the notebook to read from the environment:

```python
import os
MY_API_KEY = os.getenv("OPENAI_API_KEY")
```

---

## 📖 How It Works

```
PDF File
   │
   ▼
PyPDFLoader  ──► Raw Document Pages
   │
   ▼
RecursiveCharacterTextSplitter  ──► Chunks (size=1000, overlap=75)
   │
   ▼
OpenAIEmbeddings  ──► Vector Representations
   │
   ▼
FAISS VectorStore  ──► Indexed Knowledge Base
   │
   ▼
Retriever (similarity threshold = 0.5)
   │
   ▼
ChatPromptTemplate + ChatOpenAI  ──► Grounded Answer
```

### Key Parameters

| Parameter | Value | Description |
|---|---|---|
| `chunk_size` | 1000 | Max characters per chunk |
| `chunk_overlap` | 75 | Overlap between consecutive chunks |
| `score_threshold` | 0.5 | Minimum similarity score for retrieval |
| `temperature` | 0.01 | Low randomness for factual answers |
| `search_type` | `similarity_score_threshold` | Filters out low-relevance chunks |

---

## 💬 Usage

### Option 1 — LangChain Expression Language (LCEL) Chain

```python
response = chain.invoke("What is a column-based database?")
print(response)
```

### Option 2 — Step-by-step `rag_chain` function

```python
response = rag_chain("What are the advantages of columnar storage?")
print(response)
```

If the answer is not found in the PDF, the model responds with **"I don't know"** rather than guessing.

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `langchain` | Core RAG orchestration |
| `langchain-community` | PDF loader, FAISS integration |
| `langchain-openai` | OpenAI LLM + Embeddings wrappers |
| `langchain-text-splitters` | Document chunking |
| `faiss-cpu` | Local vector similarity search |
| `pypdf` | PDF parsing backend |
| `openai` | OpenAI API client |

---

## 🔒 Security Note

Never hardcode API keys in notebooks or source files. Always use environment variables or a secrets manager:

```python
import os
MY_API_KEY = os.getenv("OPENAI_API_KEY")
```

---

## 📌 Limitations

- Answers are restricted to the content of the provided PDF only
- Very large PDFs may require chunking strategy tuning
- Retrieval quality depends on OpenAI embedding model performance

---