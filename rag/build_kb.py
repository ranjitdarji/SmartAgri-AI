import glob
import json
import os
import re
import faiss
import numpy as np
import pandas as pd
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

KB_PDF_DIR = os.path.join("data", "knowledge_base")
REF_CSV_DIR = os.path.join("data", "reference_tables")
VECTOR_DIR = os.path.join("rag", "vector_store")

EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 180


def clean_pdf_text(text: str) -> str:
    """Normalizes broken line wraps & extra spaces from pypdf extraction."""
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_bibliography_chunk(text: str) -> bool:
    """Skips URL-heavy reference/bibliography chunks so they don't pollute retrieval."""
    url_count = len(re.findall(r"https?://", text))
    return url_count >= 3


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if not text:
        return []
    chunks = []
    start = 0
    step = max(chunk_size - overlap, 100)
    while start < len(text):
        end = start + chunk_size
        piece = text[start:end].strip()
        # Avoid cutting mid-word at the end
        if end < len(text):
            last_space = piece.rfind(" ")
            if last_space > int(chunk_size * 0.6):
                piece = piece[:last_space].strip()
                end = start + last_space
        if len(piece) >= 80 and not is_bibliography_chunk(piece):
            chunks.append(piece)
        start += step if end <= start else max(end - overlap - start, 100)
    return chunks


def load_pdf_chunks() -> tuple[list[dict], int]:
    chunks = []
    skipped_refs = 0
    pdf_files = sorted(glob.glob(os.path.join(KB_PDF_DIR, "*.pdf")))
    if not pdf_files:
        print(f"WARNING: No PDF found in {KB_PDF_DIR}")
        return chunks, skipped_refs

    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        reader = PdfReader(pdf_path)
        print(f"Reading PDF: {filename} ({len(reader.pages)} pages)")
        for page_idx, page in enumerate(reader.pages, start=1):
            raw = clean_pdf_text(page.extract_text() or "")
            if not raw:
                continue
            if is_bibliography_chunk(raw) and len(re.findall(r"https?://", raw)) >= 5:
                skipped_refs += 1
                continue
            for part_idx, piece in enumerate(chunk_text(raw), start=1):
                chunks.append(
                    {
                        "id": f"pdf::{filename}::p{page_idx}::{part_idx}",
                        "type": "pdf",
                        "source": filename,
                        "location": f"Page {page_idx}",
                        "text": f" {piece}",
                    }
                )
    return chunks, skipped_refs


def format_csv_row(table_name: str, row: pd.Series) -> str:
    pairs = []
    for col, val in row.items():
        if pd.isna(val) or str(val).strip() == "":
            continue
        pretty_col = col.replace("_", " ").title()
        pairs.append(f"{pretty_col}: {val}")
    return f"[Table: {table_name}] " + " | ".join(pairs)


def load_csv_chunks() -> list[dict]:
    chunks = []
    csv_files = sorted(glob.glob(os.path.join(REF_CSV_DIR, "*.csv")))
    if not csv_files:
        print(f"WARNING: No CSV found in {REF_CSV_DIR}")
        return chunks

    for csv_path in csv_files:
        filename = os.path.basename(csv_path)
        if filename.startswith("00_"):
            continue
        df = pd.read_csv(csv_path)
        table_label = filename.replace(".csv", "").split("_", 1)[-1].replace("_", " ").title()
        print(f"Reading CSV: {filename} ({len(df)} rows)")
        for idx, row in df.iterrows():
            text = format_csv_row(table_label, row)
            chunks.append(
                {
                    "id": f"csv::{filename}::r{idx + 1}",
                    "type": "csv",
                    "source": filename,
                    "location": f"Row {idx + 1}",
                    "text": text,
                }
            )
    return chunks


def main():
    os.makedirs(VECTOR_DIR, exist_ok=True)

    pdf_chunks, skipped_refs = load_pdf_chunks()
    csv_chunks = load_csv_chunks()
    all_chunks = csv_chunks + pdf_chunks

    if not all_chunks:
        raise RuntimeError(
            "Koi bhi PDF ya CSV chunk nahi mila! Check data/knowledge_base/ aur data/reference_tables/ paths."
        )

    print(
        f"\nTotal chunks ready -> CSV: {len(csv_chunks)} | PDF: {len(pdf_chunks)} "
        f"(skipped {skipped_refs} URL-heavy reference pages)"
    )
    print(f"Loading embedding model: {EMBED_MODEL_NAME} ...")
    embedder = SentenceTransformer(EMBED_MODEL_NAME)

    texts = [c["text"] for c in all_chunks]
    embeddings = embedder.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    index_path = os.path.join(VECTOR_DIR, "faiss.index")
    chunks_path = os.path.join(VECTOR_DIR, "chunks.json")
    cfg_path = os.path.join(VECTOR_DIR, "config.json")

    faiss.write_index(index, index_path)
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "embed_model": EMBED_MODEL_NAME,
                "dimension": int(dim),
                "total_chunks": int(len(all_chunks)),
                "csv_chunks": int(len(csv_chunks)),
                "pdf_chunks": int(len(pdf_chunks)),
            },
            f,
            indent=2,
        )

    print(f"\nDONE! Saved FAISS index ({index.ntotal} vectors, dim={dim}) -> {VECTOR_DIR}")


if __name__ == "__main__":
    main()
