📘 FAST-NUCES FYP Handbook Assistant
RAG Pipeline – Assignment #3 (Generative AI)

By: Your Name(s)
Course: Generative AI — Assignment #3
Submission: 22 November 2025

🧠 1. Overview

This project implements a Retrieval-Augmented Generation (RAG) system that answers student questions about the FAST-NUCES Final Year Project (FYP) process, using only the BS Final Year Project Handbook 2023 as its knowledge base.

The solution meets all the assignment requirements:

✔ Local embeddings using MiniLM-L6-v2
✔ Vector search using FAISS
✔ Local language model using Ollama (e.g., llama3.2:1b, phi3-mini)
✔ RAG Prompt template with contextual grounding
✔ Page-level citations
✔ Threshold-based refusal (“I don’t have that in the handbook”)
✔ Clean minimal Streamlit UI
✔ Debug-friendly, simple, academic output


📂 2. Architecture Summary

                 ┌────────────────────────┐
                 │   PDF (Handbook 2023)  │
                 └───────────────┬────────┘
                                 │
                                 ▼
         ┌─────────────────────────────────────────┐
         │            ingest.py (Offline)           │
         │ - Extracts text page-by-page             │
         │ - Chunks text (350 words + overlap)      │
         │ - Embeds with MiniLM-L6-v2               │
         │ - Stores FAISS index + metadata          │
         └─────────────────────────────────────────┘
                                 │
                                 ▼
         ┌─────────────────────────────────────────┐
         │               app.py (UI)                │
         │ 1. User enters a question                │
         │ 2. Embed query with MiniLM               │
         │ 3. Retrieve top-k chunks from FAISS      │
         │ 4. Build RAG prompt                      │
         │ 5. Send to local model (Ollama)          │
         │ 6. Display grounded answer + citations   │
         └─────────────────────────────────────────┘

📄 3. Assignment Requirements vs What We Built


| Assignment Requirement                     | What We Implemented                               |
| ------------------------------------------ | ------------------------------------------------- |
| **PDF as single corpus**                   | Used *FYP-Handbook-2023.pdf*                      |
| **Chunking 250–400 words, 20–40% overlap** | Implemented in `ingest.py`                        |
| **Sentence-BERT (MiniLM-L6-v2)**           | Used for embedding in both ingest and retrieval   |
| **FAISS (local)**                          | FAISS index stored in `rag_data/faiss.index`      |
| **Top-k Retrieval = 5**                    | Implemented in app logic                          |
| **Cosine similarity threshold**            | Configured threshold = 0.25                       |
| **Prompt template w/ grounding**           | Custom prompt with citations, refusal rule        |
| **Reject unknown questions**               | Added rule → “I don’t have that in the handbook.” |
| **Streamlit or CLI interface**             | Simple Streamlit web UI                           |
| **Sources panel with page references**     | Implemented in UI                                 |
| **Two screenshots required**               | Use UI + test questions                           |


✔ Everything required is implemented exactly as specified.
project/
│
├── ingest.py              # Creates FAISS index + chunks from PDF
├── app.py                 # Streamlit UI for RAG inference
├── rag_data/
│   ├── faiss.index
│   └── meta.pkl           # chunk metadata (page, section, text)
│
├── 3. FYP-Handbook-2023.pdf
│
├── README.md              # Documentation (this file)
└── requirements.txt


🚀 5. How the System Works (Flow)
Step 1 — Preprocessing (ingest.py)

Loads each page from the handbook.

Stores page number and first heading as metadata.

Creates overlapping chunks.

Embeds chunks using MiniLM.

Stores vectors into FAISS index.

Saves chunk metadata into meta.pkl.

Step 2 — Query (app.py)

User types a question in Streamlit.

System generates an embedding of the query using MiniLM.

FAISS retrieves top-5 most similar chunks.

Chunks below similarity threshold are filtered.

Prompt template is created:

You are a handbook assistant. 
Answer ONLY from the context. 
Cite pages like (p. X).
If unsure, say: "I don't have that in the handbook."


Prompt sent to a local LLM via Ollama.

Output displayed with citations + source pages.



🎨 6. UI Design Features

✔ Simple & professional (university-style)
✔ Single question input
✔ “Ask” button
✔ Clear answer section
✔ “Sources” section listing page numbers
✔ Sidebar with model selector and settings
✔ No chat history (focus on accuracy)
✔ Very fast for evaluation

🧪 7. Recommended Test Questions

(To demonstrate correctness in screenshots)

What headings, fonts, and sizes are required in the FYP report?

![alt text](image.png)


![alt text](image-1.png)


![alt text](image-2.png)