#!/usr/bin/env python3
"""
ask.py
- Loads faiss.index + meta.pkl
- Embeds user question with same model
- Retrieves top-k chunks (default k=5)
- Applies similarity threshold (default 0.25)
- Builds the prompt and calls OpenAI GPT (gpt-4o-mini)
- Prints answer and sources
"""

import faiss
import pickle
import argparse
from sentence_transformers import SentenceTransformer
import numpy as np
from pathlib import Path
import textwrap
from dotenv import load_dotenv
import os
from openai import OpenAI

DATA_DIR = Path("rag_data")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5
THRESHOLD = 0.25  # cosine similarity threshold


# -----------------------------------------------------
# Load FAISS + meta + embedding model
# -----------------------------------------------------
def load_system():
    idx_path = DATA_DIR / "faiss.index"
    meta_path = DATA_DIR / "meta.pkl"

    if not idx_path.exists() or not meta_path.exists():
        raise FileNotFoundError("faiss.index or meta.pkl not found. Run ingest.py first.")

    index = faiss.read_index(str(idx_path))

    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    chunks = meta["chunks"]

    # load embedding model
    model = SentenceTransformer(EMBED_MODEL)

    return index, chunks, model


# -----------------------------------------------------
# Retrieval using FAISS
# -----------------------------------------------------
def retrieve_chunks(question, index, chunks, model, top_k=TOP_K):
    q_emb = model.encode([question], convert_to_numpy=True)

    # normalize for cosine similarity
    q_emb = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-10)
    q_emb = q_emb.astype(np.float32)

    distances, indices = index.search(q_emb, top_k)

    retrieved = []
    for rank, idx in enumerate(indices[0]):
        if idx < 0 or idx >= len(chunks):
            continue
        
        score = float(distances[0][rank])
        retrieved.append({
            "rank": rank + 1,
            "page": chunks[idx]["page"],
            "chunk_id": chunks[idx]["chunk_id"],
            "section_hint": chunks[idx].get("section_hint", ""),
            "text": chunks[idx]["text"],
            "score": score
        })
    
    return retrieved


# -----------------------------------------------------
# Build final RAG prompt template
# -----------------------------------------------------
def build_prompt(question, retrieved):
    context_parts = []

    for item in retrieved:
        header = f"[From p.{item['page']} | {item['chunk_id']} | hint: {item['section_hint']}]"
        context_parts.append(header + "\n" + item["text"])

    context_text = "\n\n".join(context_parts)

    prompt = textwrap.dedent(f"""
    You are a handbook assistant. Answer ONLY from the context.
    Cite page numbers like "(p. X)". If you are unsure or if the handbook does not contain the information, say "I don't have that in the handbook."

    Question: {question}

    Context:
    {context_text}

    Please answer concisely, paraphrase the handbook text (do not copy long verbatim passages),
    and include explicit page citations for key claims.
    """).strip()

    return prompt


# -----------------------------------------------------
# ✨ NEW: OpenAI GPT call (replaces Ollama)
# -----------------------------------------------------
def call_openai(prompt):
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in .env")

    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.2,  # grounded answers
        max_tokens=500,
        messages=[
            {"role": "system", "content": "You are a handbook assistant that answers ONLY using the given context."},
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content


# -----------------------------------------------------
# Print page refs
# -----------------------------------------------------
def print_sources(retrieved):
    pages = sorted({item["page"] for item in retrieved})
    print("\nSources (page refs):")
    for p in pages:
        print(f"- p. {p}")


# -----------------------------------------------------
# MAIN
# -----------------------------------------------------
def main(args):
    question = args.question
    debug = args.debug
    k = args.k
    threshold = args.threshold

    index, chunks, model = load_system()
    retrieved = retrieve_chunks(question, index, chunks, model, top_k=k)

    # Debug block (collapsible in Streamlit later)
    if debug:
        print("\n=== DEBUG: Retrieved chunks ===\n")
        for r in retrieved:
            print(f"Rank {r['rank']}, page {r['page']}, id {r['chunk_id']}, score={r['score']:.4f}")
            snippet = r["text"][:400].replace("\n", " ")
            print("  snippet:", snippet)
            print("-" * 60)

    # Similarity threshold check
    if not retrieved or all(r["score"] < threshold for r in retrieved):
        print("I don't have that in the handbook.")
        return

    # Filter relevant chunks
    filtered = [r for r in retrieved if r["score"] >= threshold]

    # fallback if all are slightly below threshold
    if not filtered:
        top_score = retrieved[0]["score"]
        if top_score >= threshold / 2:
            filtered = [retrieved[0]]
        else:
            print("I don't have that in the handbook.")
            return

    # Build RAG prompt
    prompt = build_prompt(question, filtered)

    # Call OpenAI
    answer = call_openai(prompt)

    print("\n===== ANSWER =====\n")
    print(answer.strip())

    print_sources(filtered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask the handbook (RAG CLI)")
    parser.add_argument("--question", "-q", type=str, required=True, help="User question in quotes")
    parser.add_argument("--k", type=int, default=5, help="Top-k chunks to retrieve")
    parser.add_argument("--threshold", type=float, default=THRESHOLD, help="Cosine similarity threshold (0-1)")
    parser.add_argument("--debug", action="store_true", help="Show retrieved chunk debug info")
    args = parser.parse_args()
    main(args)
