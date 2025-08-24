\
import os
import argparse
from dotenv import load_dotenv
from ingest import load_embeddings, load_or_create_index
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
from openai import OpenAI

load_dotenv()

def build_prompt(contexts, question: str) -> str:
    header = (
        "Answer ONLY using the provided context below. If not present, say you cannot find it.\n\n"
        f"Question:\n{question}\n\nContext:\n"
    )
    ctx = ""
    for i, c in enumerate(contexts, 1):
        m = c.metadata
        ctx += f"[{i}] ({m.get('source','?')} – page {m.get('page','?')})\n{c.page_content}\n\n"
    return header + ctx + "\nAnswer:"

def answer_openai(prompt: str) -> str:
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        return "Missing OPENAI_API_KEY. Set it in your environment."
    client = OpenAI()
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": "Answer strictly from context."},
                  {"role": "user", "content": prompt}],
        temperature=0.1,
    )
    return resp.choices[0].message.content.strip()

def answer_local(prompt: str) -> str:
    model_name = "google/flan-t5-base"
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    pipe = pipeline("text2text-generation", model=mdl, tokenizer=tok, max_new_tokens=512)
    return pipe(prompt)[0]["generated_text"].strip()

def main():
    parser = argparse.ArgumentParser(description="Query the RAG index from the terminal.")
    parser.add_argument("question", type=str, help="Your question")
    parser.add_argument("--k", type=int, default=4, help="Top-K context chunks")
    parser.add_argument("--backend", choices=["openai", "local"], default="openai")
    args = parser.parse_args()

    embeddings = load_embeddings()
    index = load_or_create_index(embeddings)
    if index is None:
        print("No index found. Ingest PDFs first (see ingest.py).")
        return

    docs = index.similarity_search(args.question, k=args.k)
    prompt = build_prompt(docs, args.question)

    if args.backend == "openai":
        ans = answer_openai(prompt)
    else:
        ans = answer_local(prompt)

    print("\n=== ANSWER ===\n")
    print(ans)
    print("\n=== SOURCES ===")
    for i, d in enumerate(docs, 1):
        m = d.metadata
        print(f"[{i}] {m.get('source','?')} — page {m.get('page','?')}")

if __name__ == "__main__":
    main()
