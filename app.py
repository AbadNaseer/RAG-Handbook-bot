import streamlit as st
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import os
from openai import OpenAI
from pathlib import Path
import textwrap

# ------------------------ CONFIG ------------------------
DATA_DIR = Path("rag_data")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5
THRESHOLD = 0.25

# ------------------------ LOAD SYSTEM -------------------
@st.cache_resource
def load_index_and_model():
    idx_path = DATA_DIR / "faiss.index"
    meta_path = DATA_DIR / "meta.pkl"

    if not idx_path.exists() or not meta_path.exists():
        st.error("FAISS index or meta.pkl not found. Run ingest.py first.")
        st.stop()

    index = faiss.read_index(str(idx_path))

    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    chunks = meta["chunks"]
    model = SentenceTransformer(EMBED_MODEL)

    return index, chunks, model


# ------------------------ RETRIEVAL ----------------------
def retrieve_chunks(question, index, chunks, model, top_k=TOP_K):
    q_emb = model.encode([question], convert_to_numpy=True)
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


# ------------------------ PROMPT BUILDING ----------------
def build_prompt(question, retrieved):
    context_parts = []
    for item in retrieved:
        header = f"[From p.{item['page']} | {item['chunk_id']} | {item['section_hint']}]"
        context_parts.append(header + "\n" + item["text"])

    context_text = "\n\n".join(context_parts)

    prompt = textwrap.dedent(f"""
    You are a handbook assistant. Answer ONLY from the context.
    Cite page numbers like "(p. X)". If unsure, say "I don't have that in the handbook."

    Question: {question}

    Context:
    {context_text}

    Provide grounded answers with page citations.
    """).strip()

    return prompt


# ------------------------ OPENAI CALL ---------------------
def call_openai(prompt):
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.error("OPENAI_API_KEY missing in .env")
        st.stop()

    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.2,
        max_tokens=400,
        messages=[
            {"role": "system", "content": "You answer ONLY from the provided context."},
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content


# ------------------------ STREAMLIT UI --------------------
def main():
    st.title("📘 FAST-NUCES FYP Handbook Assistant (RAG)")
    st.caption("Built with FAISS + MiniLM + GPT-4o-mini")

    index, chunks, model = load_index_and_model()

    question = st.text_input("Ask a question about the FYP Handbook:")

    debug = st.checkbox("Show debug info (retrieved chunks)")

    if st.button("Ask"):
        if not question.strip():
            st.warning("Please enter a question.")
            return

        st.info("Retrieving relevant handbook sections...")

        retrieved = retrieve_chunks(question, index, chunks, model)

        if not retrieved or all(r["score"] < THRESHOLD for r in retrieved):
            st.error("I don't have that in the handbook.")
            return

        # Filter by threshold
        filtered = [r for r in retrieved if r["score"] >= THRESHOLD]
        if not filtered:
            filtered = [retrieved[0]]  # fallback to best one

        # Debug block
        if debug:
            with st.expander("🔍 Retrieved Chunks (Debug)"):
                for r in retrieved:
                    st.write(f"**Rank {r['rank']}** | Page {r['page']} | Score: {r['score']:.3f}")
                    st.write(r["text"][:500] + "...")

        # Build prompt + call OpenAI
        st.info("Generating answer with GPT-4o-mini...")
        prompt = build_prompt(question, filtered)
        answer = call_openai(prompt)

        st.subheader("📄 Answer")
        st.write(answer)

        # Sources
        with st.expander("📚 Sources (Page References)"):
            pages = sorted({item["page"] for item in filtered})
            for p in pages:
                st.write(f"- Page **{p}**")


if __name__ == "__main__":
    main()
