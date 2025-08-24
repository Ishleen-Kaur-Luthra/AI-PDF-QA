\
import os
import glob
from typing import List
from dataclasses import dataclass
from dotenv import load_dotenv
import fitz  # PyMuPDF

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

STORAGE_DIR = os.environ.get("STORAGE_DIR", "storage")
INDEX_DIR = os.path.join(STORAGE_DIR, "faiss_index")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2")


def extract_docs_from_pdf(pdf_path: str) -> List[Document]:
    """Extract text (page by page) from a PDF and return LangChain Documents with page metadata."""
    docs = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text")
            if not text or text.strip() == "":
                # Try a different mode
                text = page.get_text()
            if text and text.strip():
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": os.path.basename(pdf_path),
                            "path": os.path.abspath(pdf_path),
                            "page": i,
                        },
                    )
                )
    return docs


def chunk_documents(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900, chunk_overlap=150, separators=["\n\n", "\n", ".", "!", "?", " ", ""],
    )
    return splitter.split_documents(docs)


def load_embeddings():
    # All open-source, no key required for embeddings.
    return SentenceTransformerEmbeddings(model_name=EMBED_MODEL)


def index_exists() -> bool:
    return os.path.isdir(INDEX_DIR) and any(os.scandir(INDEX_DIR))


def load_or_create_index(embeddings) -> FAISS:
    if index_exists():
        return FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
    else:
        # Return None — we'll create it when adding for the first time.
        return None


def add_pdfs_to_index(pdf_paths: List[str]):
    os.makedirs(INDEX_DIR, exist_ok=True)
    embeddings = load_embeddings()
    current_index = load_or_create_index(embeddings)

    all_docs = []
    for p in pdf_paths:
        all_docs.extend(extract_docs_from_pdf(p))

    if not all_docs:
        print("No text extracted from the given PDFs.")
        return

    chunks = chunk_documents(all_docs)

    if current_index is None:
        index = FAISS.from_documents(chunks, embeddings)
    else:
        current_index.add_documents(chunks)
        index = current_index

    index.save_local(INDEX_DIR)
    print(f"Added {len(chunks)} chunks to index at: {INDEX_DIR}")


def add_directory(dir_path: str):
    pdfs = sorted(glob.glob(os.path.join(dir_path, "*.pdf")))
    if not pdfs:
        print("No PDFs found in directory:", dir_path)
        return
    add_pdfs_to_index(pdfs)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Ingest PDFs into FAISS index.")
    parser.add_argument("--files", nargs="*", help="PDF file paths", default=[])
    parser.add_argument("--dir", type=str, help="Directory containing PDFs", default=None)
    args = parser.parse_args()

    inputs = []
    if args.dir:
        inputs = sorted(glob.glob(os.path.join(args.dir, "*.pdf")))
    inputs.extend(args.files or [])

    if not inputs:
        print("Provide --dir <folder_with_pdfs> or --files <a.pdf> <b.pdf> ...")
    else:
        add_pdfs_to_index(inputs)
