#!/usr/bin/env python3
"""
ingest.py
- Extract per-page text from the uploaded handbook
- Chunk pages into overlapping chunks (250-400 words; default 350, 30% overlap)
- Create embeddings with all-MiniLM-L6-v2
- Build a FAISS index (cosine via IndexFlatIP on normalized vectors)
- Save: data_chunks.json, faiss.index, meta.pkl
"""

import pdfplumber
import re
import json
import pickle
import argparse
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from pathlib import Path

# Use the exact uploaded path
PDF_PATH = "/mnt/data/3. FYP-Handbook-2023.pdf"

# Defaults
CHUNK_SIZE = 350       # words per chunk (within 250-400)
OVERLAP = 0.3          # 20-40% overlap recommended
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DATA_DIR = Path("rag_data")
DATA_DIR.mkdir(exist_ok=True)


def extract_pages(pdf_path):
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            pages.append({"page": i, "text": text or ""})
    return pages


def chunk_text(text, page_num, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    # Split into words (simple)
    words = re.split(r"\s+", text.strip())
    if not words or words == ['']:
        return []
    step = int(chunk_size * (1 - overlap))
    if step <= 0:
        step = chunk_size  # fallback

    chunks = []
    start = 0
    chunk_id = 1
    total_words = len(words)

    while start < total_words:
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words).strip()
        if chunk_text:
            # extract a short section hint: first 8-12 words or first heading-like line
            section_hint = ""
            # quick heuristic to detect a heading (line with several uppercase words or ends with ':')
            first_line = chunk_text.splitlines()[0][:200]
            if len(first_line) < 120 and re.search(r"[A-Z]{2,}", first_line):
                section_hint = first_line.strip()
            else:
                section_hint = " ".join(chunk_words[:8]).strip()
            chunks.append({
                "chunk_id": f"p{page_num}_c{chunk_id}",
                "page": page_num,
                "section_hint": section_hint,
                "text": chunk_text
            })
        chunk_id += 1
        start += step

    return chunks


def build_corpus(pdf_path):
    print("Extracting pages...")
    pages = extract_pages(pdf_path)
    all_chunks = []
    for p in pages:
        page_chunks = chunk_text(p["text"], p["page"])
        all_chunks.extend(page_chunks)

    # Save chunks as readable JSON
    out_chunks = list(all_chunks)
    with open(DATA_DIR / "data_chunks.json", "w", encoding="utf-8") as fh:
        json.dump(out_chunks, fh, indent=2, ensure_ascii=False)

    print(f"Saved {len(out_chunks)} chunks to {DATA_DIR/'data_chunks.json'}")
    return out_chunks


def embed_chunks(chunks, model_name=EMBED_MODEL):
    print(f"Loading embedding model: {model_name} ...")
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    texts = [c["text"] for c in chunks]
    # encode in batches handled by SentenceTransformer automatically
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    # normalize embeddings for cosine similarity via inner product
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    embeddings = embeddings / norms
    return embeddings


def build_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product over normalized vectors => cosine
    index.add(embeddings.astype(np.float32))
    print(f"FAISS index built with {index.ntotal} vectors (dim={dim})")
    return index


def save_all(index, embeddings, chunks):
    faiss.write_index(index, str(DATA_DIR / "faiss.index"))
    with open(DATA_DIR / "meta.pkl", "wb") as f:
        pickle.dump({"embeddings": embeddings, "chunks": chunks}, f)
    print(f"Saved faiss.index and meta.pkl to {DATA_DIR}")


def main(args):
    pdf_path = args.pdf or PDF_PATH
    chunks = build_corpus(pdf_path)
    if not chunks:
        print("No chunks created — check PDF parsing.")
        return
    embeddings = embed_chunks(chunks)
    index = build_faiss_index(embeddings)
    save_all(index, embeddings, chunks)
    print("Ingest complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest handbook -> create FAISS index")
    parser.add_argument("--pdf", type=str, help="Path to PDF (defaults to uploaded handbook)")
    args = parser.parse_args()
    main(args)
