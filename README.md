# 📄 AI PDF Q&A (RAG) — Full Step-by-Step

This repo gives you a *complete* Retrieval-Augmented Generation (RAG) app that:
- Ingests one or more PDFs
- Chunks + embeds the text locally (Sentence Transformers)
- Stores vectors in FAISS (persistent)
- Answers questions with sources using **only** your PDFs
- Works with **OpenAI** (recommended) or a small **local** model (FLAN-T5)

---

## 0) Prerequisites

- **Python 3.10+** installed
- (Recommended) **VS Code**
- Optional: An **OpenAI API Key** (get from your OpenAI account)

> On Windows, open **PowerShell**; on macOS/Linux, open **Terminal**.

---

## 1) Get the Project

If you downloaded a ZIP, unzip it. Or clone your GitHub fork later.
Here we assume the folder name is `ai-pdf-qa/`.

```bash
cd ai-pdf-qa
```

---

## 2) Create a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

You should see `(.venv)` leading your prompt.

---

## 3) Install Dependencies

```bash
pip install -r requirements.txt
```

> If you only want **OpenAI** backend and not local models, you can skip heavy packages by installing light requirements:
> ```bash
> pip install streamlit python-dotenv langchain langchain-community sentence-transformers faiss-cpu pymupdf openai
> ```

---

## 4) (Optional) Configure OpenAI

Copy `.env.example` to `.env` and add your key.

```bash
# Windows
copy .env.example .env
# macOS/Linux
cp .env.example .env
```

Edit `.env` and set:
```
OPENAI_API_KEY=sk-xxxxxxxx
MODEL_BACKEND=openai
```

If you do **not** have an API key, set `MODEL_BACKEND=local` to use a small local model.

---

## 5) Put PDFs

- Drop any PDFs into the `data/` folder **OR**
- In the Streamlit app, upload PDFs from the sidebar (the app will save them to `data/` for you).

---

## 6) Build the Vector Index (Ingest)

Option A – **In the App UI**: just upload PDFs from the sidebar; indexing happens automatically.

Option B – **From Terminal**:
```bash
# Ingest all PDFs from the data/ folder
python ingest.py --dir data

# Or ingest specific files
python ingest.py --files sample_pdfs/sample1.pdf data/your_file.pdf
```

This creates/updates a persistent FAISS index in `storage/faiss_index/`.

---

## 7) Run the App

```bash
streamlit run app.py
```

The app opens in your browser (usually http://localhost:8501).

**Steps in the UI:**
1. Sidebar → choose backend (`openai` or `local`).
2. If using OpenAI, paste your `OPENAI_API_KEY` in the sidebar.
3. Upload PDF(s) or ensure you've ingested them already.
4. Type your question in the text box and click **Answer**.
5. See the **Answer** and **Sources**. Toggle **Show retrieved context** for debugging.

---

## 8) Run from CLI (Optional)

```bash
python query_cli.py "What is the objective of the document?" --k 4 --backend openai
```

For local backend:
```bash
python query_cli.py "Summarize section 2" --backend local
```

---

## 9) Troubleshooting

- **No index yet / No results**: Ingest your PDFs first (`ingest.py` or upload via the app).
- **OPENAI key error**: Set it in `.env` or paste it in the sidebar.
- **CUDA / GPU messages**: They’re safe to ignore on CPU-only machines.
- **Large PDFs**: Increase `chunk_size` in `ingest.py` or add more RAM/swap.
- **Slow local model**: Use `openai` backend (faster, better quality).

---

## 10) Project Structure

```
ai-pdf-qa/
├─ app.py               # Streamlit app (UI)
├─ ingest.py            # PDF → chunks → FAISS
├─ query_cli.py         # Ask questions from terminal
├─ requirements.txt
├─ .env.example
├─ data/                # Put your PDFs here
├─ sample_pdfs/         # (Optional) example PDFs
└─ storage/
   └─ faiss_index/      # Saved FAISS index
```

---

## 11) How it Works (Quick)

1. **PDF Parsing** — PyMuPDF extracts text, page-by-page.
2. **Chunking** — RecursiveCharacterTextSplitter splits text into ~900-token chunks with overlaps.
3. **Embeddings** — Sentence Transformers (`all-MiniLM-L6-v2`) create vector embeddings.
4. **Vector Store** — FAISS stores vectors + metadata (source file, page).
5. **Retrieval** — Your question is embedded and top-K similar chunks are retrieved.
6. **Generation** — LLM (OpenAI or local FLAN-T5) receives a prompt containing your question + contexts and produces an answer.
7. **Sources** — The UI lists which PDF and page number supported the answer.

---

## 12) Bonus Ideas

- Highlight exact sentences used (post-processing with string search).
- Add **voice input** via `SpeechRecognition` or browser APIs.
- Containerize with Docker.
- Write unit tests for ingestion and retrieval functions.
- Add a Chat-style conversation history in the UI.

---

## 13) Cleanup

To remove the index:
```bash
rm -rf storage/faiss_index
```
(On Windows PowerShell: `Remove-Item -Recurse -Force storage\faiss_index`)

---

**That’s it!** You now have a full, working RAG app for PDFs.
