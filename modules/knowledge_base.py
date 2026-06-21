"""
modules/knowledge_base.py
──────────────────────────
Builds and manages the pastor's knowledge base from sermon transcripts.

The knowledge base is a JSONL file where each line is a "chunk":
    { "source": "filename.txt", "chunk_id": 0, "text": "…sermon text…" }

These chunks become the context injected into the AI prompt so the model
can answer questions AS the pastor, grounded in what he actually preached.

Chunking strategy:
  • Split each transcript into ~400-word overlapping windows.
  • This fits comfortably within most LLM context windows while preserving
    enough context for meaningful answers.
"""

import json
import logging
from pathlib import Path

import config

logger = logging.getLogger(__name__)

CHUNK_WORDS   = 400     # target words per chunk
OVERLAP_WORDS = 50      # overlap between adjacent chunks (for continuity)
KB_FILE       = config.KB_DIR / "knowledge_base.jsonl"
META_FILE     = config.KB_DIR / "meta.json"


# ── helpers ───────────────────────────────────────────────────────────────────

def _chunk_text(text: str, chunk_size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return [c for c in chunks if len(c.split()) > 20]   # discard tiny tails


# ── public API ────────────────────────────────────────────────────────────────

def build(transcripts_dir: Path = None, force: bool = False) -> Path:
    """
    Scan transcripts_dir for *.txt files, chunk them, write to KB_FILE.

    Args:
        transcripts_dir : folder with .txt transcripts (default: data/transcriptions/).
        force           : if True, rebuild even if KB_FILE exists.

    Returns:
        Path to the knowledge-base JSONL file.
    """
    transcripts_dir = Path(transcripts_dir or config.TRANSCRIPTS_DIR)

    if KB_FILE.exists() and not force:
        meta = json.loads(META_FILE.read_text()) if META_FILE.exists() else {}
        logger.info(f"KB already built ({meta.get('chunks', '?')} chunks). Use force=True to rebuild.")
        return KB_FILE

    txt_files = sorted(transcripts_dir.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No .txt transcripts found in {transcripts_dir}")

    logger.info(f"Building knowledge base from {len(txt_files)} transcript(s)…")

    total_chunks = 0
    with open(KB_FILE, "w", encoding="utf-8") as fh:
        for txt_path in txt_files:
            text = txt_path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            chunks = _chunk_text(text)
            for i, chunk in enumerate(chunks):
                record = {
                    "source": txt_path.name,
                    "chunk_id": i,
                    "text": chunk,
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_chunks += 1

    META_FILE.write_text(
        json.dumps({"sources": len(txt_files), "chunks": total_chunks}, indent=2)
    )
    logger.info(f"Knowledge base built: {total_chunks} chunks from {len(txt_files)} sermons.")
    return KB_FILE


def load_all_chunks() -> list[dict]:
    """Load every chunk from the JSONL knowledge base into memory."""
    if not KB_FILE.exists():
        raise FileNotFoundError(
            "Knowledge base not found. Run build() first (step 5 in the pipeline)."
        )
    chunks = []
    with open(KB_FILE, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def search(query: str, top_k: int = 5) -> list[dict]:
    """
    Simple keyword-based relevance search over the knowledge base.

    For production use, replace with a vector-embedding search
    (e.g. sentence-transformers + FAISS or ChromaDB).

    Returns top_k chunks ranked by keyword overlap with the query.
    """
    query_words = set(query.lower().split())
    chunks = load_all_chunks()

    scored = []
    for chunk in chunks:
        text_words = set(chunk["text"].lower().split())
        overlap = len(query_words & text_words)
        scored.append((overlap, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]


def get_context_for_query(query: str, top_k: int = 5, max_words: int = 1500) -> str:
    """
    Return a formatted context string from the most relevant sermon chunks.
    This is passed to the AI API as grounding context.
    """
    relevant = search(query, top_k=top_k)
    parts = []
    total_words = 0
    for chunk in relevant:
        words = chunk["text"].split()
        if total_words + len(words) > max_words:
            break
        parts.append(f"[Sermon excerpt – {chunk['source']}]\n{chunk['text']}")
        total_words += len(words)

    return "\n\n---\n\n".join(parts)
