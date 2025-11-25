import streamlit as st
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import subprocess
from pathlib import Path
import textwrap

# ---------------- CONFIG ----------------
DATA_DIR = Path("rag_data")
PDF_PATH = "/mnt/data/3. FYP-Handbook-2023.pdf"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5
THRESHOLD = 0.25

DEFAULT_MODEL = "llama3.2:1b"
MODEL_OPTIONS = ["llama3.2:1b", "tinyllama", "phi3.5-mini"]


# ---------------- LOAD SYSTEM ----------------
@st.cache_resource
def load_system():
    idx = DATA_DIR / "faiss.index"
    meta = DATA_DIR / "meta.pkl"

    if not idx.exists() or not meta.exists():
        st.error("Missing FAISS index. Run ingest.py first.")
        st.stop()

    index = faiss.read_index(str(idx))
    meta_data = pickle.load(open(meta, "rb"))
    chunks = meta_data["chunks"]

    embedder = SentenceTransformer(EMBED_MODEL, device="cpu")

    return index, chunks, embedder


# ---------------- RETRIEVAL ----------------
def retrieve_chunks(question, index, chunks, embedder):
    qemb = embedder.encode([question], convert_to_numpy=True)
    qemb = qemb / (np.linalg.norm(qemb, axis=1, keepdims=True) + 1e-10)
    qemb = qemb.astype(np.float32)

    distances, idxs = index.search(qemb, TOP_K)

    out = []
    for rank, ix in enumerate(idxs[0]):
        if ix < 0 or ix >= len(chunks):
            continue
        out.append({
            "rank": rank + 1,
            "score": float(distances[0][rank]),
            "page": chunks[ix]["page"],
            "section": chunks[ix].get("section_hint", ""),
            "text": chunks[ix]["text"],
        })
    return out


# ---------------- PROMPT ----------------
def build_prompt(question, retrieved):

    contexts = []
    for r in retrieved:
        header = f"[p.{r['page']} — {r['section']}]"
        contexts.append(header + "\n" + r["text"])

    context_text = "\n\n".join(contexts)

    prompt = (
        "You are the FAST-NUCES FYP Handbook Assistant.\n"
        "You answer ONLY from the provided context. Use citations like (p. X).\n"
        "If the information is missing, reply: \"I don't have that in the handbook.\"\n\n"
        f"Question: {question}\n\n"
        f"Context:\n{context_text}\n\n"
        "Give a concise, clear academic answer with page citations."
    )

    return prompt


# ---------------- OLLAMA CALL ----------------
def call_ollama(prompt, model):
    p = subprocess.run(
        ["ollama", "run", model],
        input=prompt.encode(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

    if p.returncode != 0:
        return "Error: " + p.stderr.decode()

    return p.stdout.decode()


# ---------------- SIMPLE UI ----------------
def main():

    st.set_page_config(page_title="FYP Handbook Assistant", layout="wide")

    st.title("📘 FAST-NUCES FYP Handbook Assistant")
    st.caption(f"Knowledge Base: {PDF_PATH}")

    index, chunks, embedder = load_system()

    # Sidebar
    with st.sidebar:
        st.header("Settings")
        model = st.selectbox("Ollama Model", MODEL_OPTIONS, index=0)
        st.write("---")
        st.write(f"Top-k Retrieval: {TOP_K}")
        st.write(f"Similarity Threshold: {THRESHOLD}")
        st.write("---")

    st.subheader("Ask a Question")
    question = st.text_input("Type your question about the FYP Handbook:", "")

    if st.button("Ask"):
        if question.strip() == "":
            st.warning("Please enter a question.")
            return

        # Retrieve
        retrieved = retrieve_chunks(question, index, chunks, embedder)

        if not retrieved or all(r["score"] < THRESHOLD for r in retrieved):
            st.error("I don't have that in the handbook.")
            return

        filtered = [r for r in retrieved if r["score"] >= THRESHOLD] or [retrieved[0]]

        # Build prompt
        prompt = build_prompt(question, filtered)

        # Answer
        with st.spinner("Generating answer..."):
            answer = call_ollama(prompt, model)

        st.subheader("📄 Answer")
        st.write(answer)

        # Sources
        st.subheader("📚 Sources (Pages)")
        pages = sorted({r["page"] for r in filtered})
        st.write(", ".join([f"p.{p}" for p in pages]))


if __name__ == "__main__":
    main()
