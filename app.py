\
import os
import time
from typing import List, Dict
import streamlit as st
from dotenv import load_dotenv
from ingest import add_pdfs_to_index, load_embeddings, load_or_create_index, INDEX_DIR

# LLM backends
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
from openai import OpenAI

load_dotenv()

st.set_page_config(page_title="PDF Q&A (RAG)", page_icon="📄", layout="wide")

st.title("📄 PDF Q&A — Retrieval-Augmented Generation")
st.caption("Upload PDFs → Build embeddings → Ask questions answered only from your documents.")

# Sidebar: settings
with st.sidebar:
    st.header("Settings")
    backend = st.selectbox("Answering LLM", ["openai", "local"], index=0,
                           help="Use OpenAI (recommended) or a small local model (slower, weaker).")
    openai_key = st.text_input("OPENAI_API_KEY (required if backend=openai)", type="password",
                               value=os.environ.get("OPENAI_API_KEY", ""))
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key

    top_k = st.slider("Top-K context chunks", 1, 8, 4)
    show_context = st.checkbox("Show retrieved context", value=False)

    st.divider()
    st.subheader("Ingest PDFs")
    uploaded = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)
    if uploaded:
        # Save uploads to data/ and ingest
        save_dir = "data"
        os.makedirs(save_dir, exist_ok=True)
        saved_paths = []
        for f in uploaded:
            save_path = os.path.join(save_dir, f.name)
            with open(save_path, "wb") as out:
                out.write(f.read())
            saved_paths.append(save_path)
        with st.spinner("Building embeddings and updating index..."):
            add_pdfs_to_index(saved_paths)
        st.success(f"Ingested {len(saved_paths)} file(s).")

# Load index and embeddings
embeddings = load_embeddings()
index = load_or_create_index(embeddings)
if index is None:
    st.info("No index yet. Upload PDFs from the sidebar to get started.")
else:
    st.success(f"✅ Vector index loaded from `{INDEX_DIR}`")

# Cache local model across runs
@st.cache_resource(show_spinner=False)
def get_local_pipeline():
    model_name = "google/flan-t5-base"
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return pipeline("text2text-generation", model=mdl, tokenizer=tok, max_new_tokens=512)

def build_prompt(contexts: List[Dict], question: str) -> str:
    # Build a strict prompt to avoid hallucination.
    header = (
        "You are a helpful assistant that answers ONLY using the provided context.\n"
        "If the answer is not in the context, say 'I could not find that in the uploaded documents.'\n\n"
        "Question:\n"
        f"{question}\n\n"
        "Context:\n"
    )
    ctx_text = ""
    for i, c in enumerate(contexts, start=1):
        meta = c['metadata']
        src = meta.get('source', 'unknown')
        page = meta.get('page', '?')
        ctx_text += f"[{i}] ({src} – page {page})\n{c['page_content']}\n\n"
    footer = "\nAnswer:"
    return header + ctx_text + footer

def answer_with_openai(prompt: str) -> str:
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        return "Missing OPENAI_API_KEY. Please add it in the sidebar."
    client = OpenAI()
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": "You answer strictly from the context."},
                  {"role": "user", "content": prompt}],
        temperature=0.1,
    )
    return resp.choices[0].message.content.strip()

def answer_with_local(prompt: str) -> str:
    pipe = get_local_pipeline()
    out = pipe(prompt)[0]["generated_text"]
    return out.strip()

# Main Q&A
st.divider()
query = st.text_input("Ask a question about your PDFs…")
go = st.button("Answer")

if go and not index:
    st.warning("Please ingest PDFs first using the sidebar.")
elif go:
    with st.spinner("Retrieving relevant chunks…"):
        docs = index.similarity_search(query, k=top_k)
        contexts = [{"page_content": d.page_content, "metadata": d.metadata} for d in docs]

    if show_context:
        with st.expander("Retrieved Context"):
            for i, c in enumerate(contexts, start=1):
                meta = c["metadata"]
                st.markdown(f"**[{i}] {meta.get('source','?')} — page {meta.get('page','?')}**")
                st.write(c["page_content"][:1500] + ("..." if len(c["page_content"]) > 1500 else ""))

    prompt = build_prompt(contexts, query)

    with st.spinner(f"Generating answer with {backend}…"):
        if backend == "openai":
            ans = answer_with_openai(prompt)
        else:
            ans = answer_with_local(prompt)

    st.subheader("Answer")
    st.write(ans)

    st.subheader("Sources")
    for i, c in enumerate(contexts, start=1):
        meta = c["metadata"]
        st.write(f"[{i}] {meta.get('source','?')} — page {meta.get('page','?')}")
