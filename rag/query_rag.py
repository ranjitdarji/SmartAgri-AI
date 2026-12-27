import json
import os
import re
from pathlib import Path

import faiss
from google import genai
import numpy as np
from sentence_transformers import SentenceTransformer

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

RAG_DIR = Path(__file__).resolve().parent
VECTOR_DIR = RAG_DIR / "vector_store"


def _pick_vector_file(preferred_name: str, pattern: str) -> Path:
    for p in (VECTOR_DIR / preferred_name, RAG_DIR / preferred_name):
        if p.exists():
            return p
    if VECTOR_DIR.exists():
        matches = sorted(VECTOR_DIR.glob(pattern))
        if matches:
            return matches[0]
    return VECTOR_DIR / preferred_name


INDEX_PATH = _pick_vector_file("agri_index.faiss", "*.faiss")
CHUNKS_PATH = _pick_vector_file("chunks.json", "*.json")
RAG_DIR = Path(__file__).resolve().parent
VECTOR_DIR = RAG_DIR / "vector_store"
INDEX_PATH = VECTOR_DIR / "faiss.index"
CHUNKS_PATH = VECTOR_DIR / "chunks.json"

# INDEX_PATH = Path(__file__).resolve().parent / "agri_index.faiss"
# CHUNKS_PATH = Path(__file__).resolve().parent / "chunks.json"
EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
GEMINI_MODEL_NAME = "gemini-3.5-flash-lite"

_embedder = None
_index = None
_chunks = None

STOPWORDS = {
    "what", "is", "are", "the", "in", "of", "for", "and", "to", "a", "an", "how",
    "much", "does", "give", "with", "from", "about", "which", "best", "gujarat",
    "india", "tell", "me", "please", "can", "my", "on", "vs", "or", "by", "at",
    "steps", "increase", "improve", "yield", "grow", "good", "farming", "crop",
    "crops", "production", "tips", "cultivation", "management", "advice", "rate",
    "percent", "percentage", "data", "status", "details", "main", "major",
}

ENTITY_SYNONYMS = {
    "cotton": ["cotton", "bt cotton", "hdps", "kapas"],
    "pomegranate": ["pomegranate", "dadm", "anar"],
    "garlic": ["garlic", "lahsun", "allium", "lasan"],
    "onion": ["onion", "pyaz", "dungli"],
    "potato": ["potato", "aloo", "batata"],
    "groundnut": ["groundnut", "peanut", "moongfali", "magfali"],
    "castor": ["castor", "eranda", "arandi"],
    "wheat": ["wheat", "bhalia", "gehu", "ghau"],
    "rice": ["rice", "paddy", "dangar", "dhan"],
    "banana": ["banana", "kela"],
    "papaya": ["papaya", "papaiya"],
    "grapes": ["grape", "grapes", "draksh"],
    "mango": ["mango", "keri", "aam"],
    "cumin": ["cumin", "jeera", "jiru"],
    "mustard": ["mustard", "rapeseed", "raydo", "sarso"],
    "bajra": ["bajra", "pearl millet", "bajri"],
    "sugarcane": ["sugarcane", "sherdi", "ganna"],
    "vegetables": ["vegetable", "vegetables", "shakbhaji"],
    "drip": ["drip", "micro-irrigation", "micro irrigation", "sprinkler", "ggrc", "pdmc"],
    "salinity": ["salinity", "saline", "ec", "bhal", "sodic", "alkaline", "ksar"],
    "groundwater": ["groundwater", "cgwb", "borewell", "extraction", "aquifer", "over-exploited"],
    "sulphur": ["sulphur", "sulfur", "gandhak"],
    "iron": ["iron", "fe ", "(fe)", "loh"],
    "zinc": ["zinc", "zn ", "(zn)"],
    "boron": ["boron"],
    "npk": ["npk", "nitrogen", "phosphorus", "potassium", "fertilizer"],
    "banaskantha": ["banaskantha", "banas", "tharad", "vav", "palanpur"],
    "rajkot": ["rajkot"],
    "patan": ["patan"],
    "mehsana": ["mehsana", "mahesana"],
    "gandhinagar": ["gandhinagar"],
    "sabarkantha": ["sabarkantha"],
    "ahmedabad": ["ahmedabad"],
    "amreli": ["amreli"],
    "kachchh": ["kachchh", "kutch"],
    "bhal": ["bhal", "bhalia", "dhandhuka", "dholka"],
}


def configure_gemini(api_key: str | None = None):
    key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise ValueError("GEMINI_API_KEY not found. Add it to your .env file.")
    return genai.Client(api_key=key)


def load_resources():
    global _embedder, _index, _chunks
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL_NAME)
    if _index is None:
        _index = faiss.read_index(str(INDEX_PATH))
    if _chunks is None:
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            _chunks = json.load(f)
    return _embedder, _index, _chunks


def _tokenize_kw(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in STOPWORDS}


def _extract_json_block(raw_text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return {}
    return json.loads(match.group(0))


def _analyze_query(question: str, district: str | None, model) -> dict:
    prompt = (
        "You are a search query analyzer for a Gujarat agriculture knowledge base (English PDF + CSV tables).\n"
        f"User question: {question}\n"
        f"UI Selected District (may be irrelevant if question is general): {district or 'None'}\n\n"
        "Return ONLY valid JSON with these exact keys:\n"
        "{\n"
        '  "english_query": "concise English agricultural search keywords (crop names, interventions, soil/water terms)",\n'
        '  "target_crops": ["lowercase English crop names explicitly asked about, e.g. garlic, cotton, pomegranate, mango; empty list if none"],\n'
        '  "target_topics": ["specific non-crop topics asked about, e.g. groundwater, drip, salinity, sulphur, iron, npk, banaskantha; empty if none"],\n'
        '  "use_ui_district": true ONLY if the question asks for local/district-specific advice without already naming another district\n'
        "}\n"
        "Note: Understand Gujarati script, Hindi script, AND Romanized Gujarati/Hinglish "
        "(for example: 'garlic na utpadan vadharva' -> target_crops: ['garlic'])."
    )
    try:
        resp = model.models.generate_content(model=GEMINI_MODEL_NAME, contents=prompt)
        data = _extract_json_block(resp.text or "")
        return {
            "english_query": str(data.get("english_query") or question).strip(),
            "target_crops": [str(x).strip().lower() for x in data.get("target_crops", []) if str(x).strip()],
            "target_topics": [str(x).strip().lower() for x in data.get("target_topics", []) if str(x).strip()],
            "use_ui_district": bool(data.get("use_ui_district", False)),
        }
    except Exception:
        return {
            "english_query": question,
            "target_crops": [],
            "target_topics": [],
            "use_ui_district": False,
        }


def _term_variants(term: str) -> list[str]:
    tl = term.lower().strip()
    variants = {tl}
    if tl.endswith("s") and len(tl) > 4:
        variants.add(tl[:-1])
    for canonical, syns in ENTITY_SYNONYMS.items():
        if tl == canonical or tl in syns:
            variants.add(canonical)
            variants.update(syns)
    return list(variants)


def _chunk_matches_any(text_lower: str, terms: list[str]) -> bool:
    for term in terms:
        for v in _term_variants(term):
            if v in text_lower:
                return True
    return False


def retrieve_hybrid(question: str, analysis: dict, district: str | None = None, top_k: int = 8) -> dict:
    embedder, index, chunks = load_resources()

    eng_q = analysis["english_query"]
    t_crops = analysis["target_crops"]
    t_topics = analysis["target_topics"]

    search_en = f"{eng_q} {district}" if (analysis["use_ui_district"] and district and district != "All") else eng_q

    q_vecs = embedder.encode([search_en, question], normalize_embeddings=True).astype("float32")
    n_candidates = min(len(chunks), 40)
    d_en, i_en = index.search(q_vecs[0:1], n_candidates)
    d_raw, i_raw = index.search(q_vecs[1:2], n_candidates)

    dense_scores: dict[int, float] = {}
    for score, idx in zip(d_en[0], i_en[0]):
        if idx >= 0:
            dense_scores[int(idx)] = max(dense_scores.get(int(idx), -1.0), float(score))
    for score, idx in zip(d_raw[0], i_raw[0]):
        if idx >= 0:
            dense_scores[int(idx)] = max(dense_scores.get(int(idx), -1.0), float(score) * 0.92)

    q_terms = _tokenize_kw(eng_q)
    for idx, ch in enumerate(chunks):
        low = (ch["text"] + " " + ch.get("source", "")).lower()
        c_hit = any(_chunk_matches_any(low, [tc]) for tc in t_crops)
        t_hit = any(_chunk_matches_any(low, [tt]) for tt in t_topics)
        if (c_hit or t_hit) and idx not in dense_scores:
            dense_scores[idx] = 0.30

    scored = []
    for idx, d_score in dense_scores.items():
        ch = chunks[idx]
        low = (ch["text"] + " " + ch.get("source", "")).lower()
        c_terms = _tokenize_kw(low)
        kw_overlap = len(q_terms & c_terms) / max(len(q_terms), 1)

        crop_match = True if not t_crops else _chunk_matches_any(low, t_crops)
        topic_match = True if not t_topics else _chunk_matches_any(low, t_topics)

        csv_bonus = 0.14 if (ch.get("source", "").endswith(".csv") and crop_match and (t_crops or t_topics)) else 0.0
        match_bonus = (0.18 if (t_crops and crop_match) else 0.0) + (0.12 if (t_topics and topic_match) else 0.0)
        if t_crops:
            n_crops_matched = sum(1 for tc in t_crops if _chunk_matches_any(low, [tc]))
            match_bonus += 0.06 * n_crops_matched

        final_score = 0.48 * d_score + 0.25 * kw_overlap + csv_bonus + match_bonus

        item = dict(ch)
        item["score"] = round(final_score, 4)
        item["dense_score"] = round(d_score, 4)
        item["crop_match"] = crop_match
        item["topic_match"] = topic_match
        scored.append(item)

    scored.sort(key=lambda x: x["score"], reverse=True)

    # Strict entity gate: never inject unrelated crops (e.g., Cotton for a Garlic question)
    if t_crops:
        matched = [s for s in scored if s["crop_match"]]
        if len(t_crops) > 1 and matched:
            balanced = []
            seen_ids = set()
            for tc in t_crops:
                hits_tc = [m for m in matched if _chunk_matches_any((m["text"] + " " + m.get("source", "")).lower(), [tc])]
                for h in hits_tc[:3]:
                    key = (h.get("source"), h.get("location"), h["text"][:40])
                    if key not in seen_ids:
                        balanced.append(h)
                        seen_ids.add(key)
            for m in matched:
                key = (m.get("source"), m.get("location"), m["text"][:40])
                if key not in seen_ids and len(balanced) < top_k:
                    balanced.append(m)
                    seen_ids.add(key)
            selected = balanced[:top_k]
        else:
            selected = matched[:top_k]
    else:
        selected = [s for s in scored if s["topic_match"]][:top_k] if t_topics else scored[:top_k]

    return {
        "chunks": selected,
        "has_exact_local_match": len(selected) > 0,
        "target_crops": t_crops,
        "target_topics": t_topics,
    }


def ask_agri_rag(question: str, language: str = "English", district: str | None = None, api_key: str | None = None) -> dict:
    model = configure_gemini(api_key)
    analysis = _analyze_query(question, district, model)
    ret = retrieve_hybrid(question, analysis, district=district, top_k=8)
    hits = ret["chunks"]
    target_crops = ret["target_crops"]

    lang_rule = {
        "Gujarati": "Respond STRICTLY in natural, clear Gujarati script (ગુજરાતી). Do NOT write English sentences except short units like NPK, pH, EC, ha, %.",
        "Hindi": "Respond STRICTLY in natural, clear Hindi Devanagari script (हिंदी). Do NOT write English sentences except short units like NPK, pH, EC, ha, %.",
        "English": "Respond in clear, concise, farmer-friendly English.",
    }.get(language, f"Respond clearly in {language}.")

    if hits:
        context_block = "\n\n".join(
            f"[{i}] Source: {h['source']} ({h['location']})\n{h['text']}"
            for i, h in enumerate(hits, 1)
        )
        local_section_instruction = (
            "1. FIRST, answer using ONLY matching facts and exact numbers from the Context Excerpts below, citing inline as [1], [2].\n"
            "2. NEVER mention or substitute unrelated crops that the user did NOT ask about.\n"
            "3. If the excerpts cover only part of the question (e.g., yield stats exist but step-by-step farming practices are missing), clearly add a short separate section titled 'General Krishi Vigyan Guidance' (translated into the response language) with practical, KVK-aligned agronomic steps for the exact crop asked—without inventing fake numbers or citations."
        )
    else:
        context_block = "NO MATCHING RECORDS IN LOCAL GUJARAT PDF/CSV DATABASE FOR THIS SPECIFIC CROP/TOPIC."
        asked_label = ", ".join(target_crops) if target_crops else "this topic"
        local_section_instruction = (
            f"1. State honestly in 1 short sentence that the local Gujarat dataset has no specific records for '{asked_label}'.\n"
            f"2. DO NOT mention cotton, groundnut, or any OTHER unrelated crop that the user did not ask about!\n"
            f"3. THEN immediately help the farmer with practical, structured, step-by-step KVK-aligned agronomy advice specifically for '{asked_label}' (soil & spacing, seed/clove treatment, NPK/Sulphur/FYM fertilization, irrigation timing, pest/disease prevention, harvesting & curing) under a clearly labeled heading 'General Agronomy Guidance' (translated into the response language). Do NOT cite [1] or fabricate Gujarat CSV statistics."
        )

    prompt = (
        "You are Gujarat Krishi Sahayak, a trusted agricultural advisor helping farmers in Gujarat, India.\n"
        f"{lang_rule}\n"
        f"User's Selected District: {district if (district and analysis['use_ui_district']) else 'General Gujarat (unless specified in question)'}\n\n"
        f"CRITICAL RULES:\n{local_section_instruction}\n"
        "Keep answers concise, practical, bulleted, and directly focused on what the farmer asked.\n\n"
        f"CONTEXT EXCERPTS:\n{context_block}\n\n"
        f"FARMER QUESTION: {question}\n\n"
        "ANSWER:"
    )

    resp = model.models.generate_content(model=GEMINI_MODEL_NAME, contents=prompt)
    return {
        "answer": (resp.text or "").strip(),
        "sources": hits,
        "analysis": analysis,
    }


def analyze_leaf_with_gemini_vision(
    pil_image,
    language: str = "English",
    district: str | None = None,
    api_key: str | None = None,
) -> str:
    """Multimodal leaf inspection supporting ALL crops (Mango, Cotton, Groundnut, Garlic, Wheat, etc.)."""
    model = configure_gemini(api_key)
    lang_instruction = {
        "Gujarati": "Write your ENTIRE response in clear, simple Gujarati script (ગુજરાતી). Do not write English paragraphs.",
        "Hindi": "Write your ENTIRE response in clear, simple Hindi Devanagari script (हिंदी). Do not write English paragraphs.",
        "English": "Write your response in clear, farmer-friendly English.",
    }.get(language, f"Respond in {language}.")

    dist_line = f"Farmer's district: {district}, Gujarat, India." if district else "Region: Gujarat, India."
    prompt = (
        "You are an expert plant pathologist and Gujarat KVK agricultural officer inspecting a farmer's leaf photo.\n"
        f"{lang_instruction}\n{dist_line}\n\n"
        "Inspect the ACTUAL image very carefully—especially leaf shape, veins, color, margins/edges, spots, holes, yellowing, and dry brown necrosis.\n"
        "Structure your response into these 4 clear short sections (headings translated into the response language):\n"
        "1. **Crop Identification**: Identify the most likely crop/plant species (e.g., Mango, Cotton, Groundnut, Tomato, Garlic, etc.) and state uncertainty honestly if needed.\n"
        "2. **Visible Damage & Location**: Describe specifically WHERE the damage appears (edges/margins, tip, center, veins) and its color/pattern.\n"
        "3. **Likely Causes (2–3 possibilities)**: Fungal/bacterial leaf blight or anthracnose, nutrient deficiency (e.g., potassium/magnesium marginal scorch), pest damage, or salt/water stress.\n"
        "4. **Actionable Next Steps**: Practical immediate field steps (removing heavily infected leaves, avoiding overhead watering, safe bio/cultural care, and advising local KVK/agri-officer verification before chemical spray—no unsafe exact pesticide doses).\n"
        "Do NOT blindly claim the leaf is 'healthy' if you see brown edges, yellowing, spots, or chewing marks!"
    )
    resp = model.models.generate_content(model=GEMINI_MODEL_NAME, contents=[prompt, pil_image])
    return (resp.text or "").strip()
