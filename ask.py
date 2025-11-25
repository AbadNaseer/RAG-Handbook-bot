#!/usr/bin/env python3
"""
ask.py — CLI RAG using Ollama (small models)
"""

import faiss
import pickle
import argparse
from sentence_transformers import SentenceTransformer
import numpy as np
from pathlib import Path
import textwrap
import subprocess

DATA_DIR = Path("rag_data")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5
THRESHOLD = 0.25


def load_system():
    idx_path = DATA_DIR / "faiss.index"
    meta_path = DATA_DIR / "meta.pkl"

    if not idx_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Run ingest.py first.")

    index = faiss.read_index(str(idx_path))
    chunks = pickle.load(open(meta_path, "rb"))["chunks"]
    model = SentenceTransformer(EMBED_MODEL, device="cpu")

    return index, chunks, model


def retrieve_chunks(question, index, chunks, model, k=TOP_K):
    q = model.encode([question], convert_to_numpy=True)
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-10)
    q = q.astype(np.float32)

    distances, indices = index.search(q, k)

    out = []
    for rank, idx in enumerate(indices[0]):
        if idx < 0 or idx >= len(chunks): continue
        score = float(distances[0][rank])

        out.append({
            "rank": rank + 1,
            "page": chunks[idx]["page"],
            "chunk_id": chunks[idx]["chunk_id"],
            "section_hint": chunks[idx].get("section_hint", ""),
            "text": chunks[idx]["text"],
            "score": score
        })
    return out


def build_prompt(q, chunks):
    ctx = []
    for c in chunks:
        header = f"[p.{c['page']} | {c['chunk_id']}]"
        ctx.append(header + "\n" + c["text"])

    return f"""
You answer ONLY using the context.
Cite pages like (p. X).

Question: {q}

Context:
{'\n\n'.join(ctx)}
"""


def call_ollama(prompt, model="llama3.2:1b"):
    proc = subprocess.run(
        ["ollama", "run", model],
        input=prompt.encode(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=120
    )

    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode())

    return proc.stdout.decode()


def main(args):
    index, chunks, model = load_system()

    retrieved = retrieve_chunks(args.question, index, chunks, model, args.k)

    if not retrieved or all(r["score"] < args.threshold for r in retrieved):
        print("I don't have that in the handbook.")
        return

    filtered = [r for r in retrieved if r["score"] >= args.threshold]
    if not filtered:
        filtered = [retrieved[0]]

    prompt = build_prompt(args.question, filtered)
    answer = call_ollama(prompt, args.model)

    print("\nAnswer:\n")
    print(answer)

    print("\nSources:")
    for p in sorted({i["page"] for i in filtered}):
        print(f"- p. {p}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-q", "--question", required=True)
    parser.add_argument("--k", type=int, default=TOP_K)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--model", type=str, default="llama3.2:1b")
    args = parser.parse_args()

    main(args)
