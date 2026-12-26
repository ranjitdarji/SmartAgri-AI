import json
import os
import faiss
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

load_dotenv()

VECTOR_DIR = os.path.join("rag", "vector_store")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    _gemini_model = genai.GenerativeModel("gemini-3.5-flash-lite")
else:
    _gemini_model = None

_CACHE = {"embedder": None, "index": None, "chunks": None, "config": None}


def _load_store():
    if _CACHE["index"] is not None:
        return _CACHE["embedder"], _CACHE["index"], _CACHE["chunks"], _CACHE["config"]

    index_path = os.path.join(VECTOR_DIR, "faiss.index")
    chunks_path = os.path.join(VECTOR_DIR, "chunks.json")
    cfg_path = os.path.join(VECTOR_DIR, "config.json")

    if not (os.path.exists(index_path) and os.path.exists(chunks_path) and os.path.exists(cfg_path)):
        raise FileNotFoundError(
            "FAISS vector store nahi mila! Pehle `python rag/build_kb.py` run karein."
        )

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    index = faiss.read_index(index_path)
    embedder = SentenceTransformer(cfg["embed_model"])

    _CACHE.update({"embedder": embedder, "index": index, "chunks": chunks, "config": cfg})
    return embedder, index, chunks, cfg


def retrieve(query: str, top_k: int = 5) -> list[dict]:
    """Returns top_k most relevant PDF/CSV chunks with cosine similarity scores."""
    embedder, index, chunks, _ = _load_store()
    q_vec = embedder.encode(
        [query.strip()],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    scores, indices = index.search(q_vec, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunks):
            continue
        item = dict(chunks[idx])
        item["score"] = round(float(score), 4)
        results.append(item)
    return results


def ask_gujarat_rag(
    question: str,
    language: str = "Gujarati",
    district: str = "",
    top_k: int = 6,
) -> dict:
    """Grounded KVK-level Q&A using FAISS retrieved chunks + Gemini."""
    if not _gemini_model:
        return {"answer": "Error: GEMINI_API_KEY .env file me nahi mili!", "sources": []}

    question = (question or "").strip()
    if not question:
        return {"answer": "Kripya apna sawal likhein.", "sources": []}

    search_query = f"{district} {question}".strip() if district else question
    hits = retrieve(search_query, top_k=top_k)

    context_blocks = []
    for i, h in enumerate(hits, start=1):
        context_blocks.append(f"[{i}] ({h['source']} | {h['location']} | score={h['score']})\n{h['text']}")
    context_text = "\n\n".join(context_blocks)

    prompt = f"""
You are a Gujarat Krishi Vigyan Kendra (KVK) agricultural expert powered by Retrieval-Augmented Generation (RAG).
Answer the farmer's/user's question STRICTLY using the retrieved local knowledge base excerpts below.

Rules:
- Reply strictly in {language} language using clear, practical bullet points.
- Preserve exact numbers, percentages, salt-tolerant variety names, subsidies, and district facts from the excerpts.
- Cite supporting excerpt numbers inline like [1], [2].
- If the retrieved excerpts do NOT contain the answer, honestly say you don't have verified data for that in the local Gujarat knowledge base instead of guessing.

District Context (if specified): {district or "Gujarat (general)"}
User Question: {question}

Retrieved Knowledge Base Excerpts:
{context_text}
"""

    try:
        response = _gemini_model.generate_content(prompt)
        return {"answer": response.text, "sources": hits}
    except Exception as e:
        return {"answer": f"RAG answer generate karne me error aaya: {e}", "sources": hits}


if __name__ == "__main__":
    print("=== Test 1: English Query (CGWB Banaskantha + Salt-Tolerant Varieties) ===")
    res1 = ask_gujarat_rag(
        "What is Banaskantha groundwater extraction percentage and which cotton variety works in saline soil?",
        language="English",
        district="Banaskantha",
    )
    print(res1["answer"])
    print("\nTop Sources:")
    for s in res1["sources"][:3]:
        print(f"  - {s['source']} ({s['location']}) | score={s['score']}")

    print("\n=== Test 2: Gujarati Cross-Lingual Query ===")
    res2 = ask_gujarat_rag(
        "ક્ષારીય જમીન માટે કયા કપાસ કે ઘઉંની જાત સારી અને ગુજરાતમાં સલ્ફરની કેટલી ઉણપ છે?",
        language="Gujarati",
    )
    print(res2["answer"])
    print("\nTop Sources:")
    for s in res2["sources"][:3]:
        print(f"  - {s['source']} ({s['location']}) | score={s['score']}")
