"""
config.py  –  Central configuration loader for Pastor Digital Twin.
All modules import from here; never import os.getenv directly in other files.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR         = Path(__file__).parent.resolve()
DATA_DIR         = BASE_DIR / "data"
SERMONS_DIR      = DATA_DIR / "sermons"
TRANSCRIPTS_DIR  = DATA_DIR / "transcriptions"
VOICE_SAMPLES_DIR= DATA_DIR / "voice_samples"
KB_DIR           = DATA_DIR / "knowledge_base"
OUTPUTS_DIR      = BASE_DIR / "outputs" / "responses"

# Ensure all directories exist
for _d in (SERMONS_DIR, TRANSCRIPTS_DIR, VOICE_SAMPLES_DIR, KB_DIR, OUTPUTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ── Load .env ─────────────────────────────────────────────────────────────────
load_dotenv(BASE_DIR / ".env")

# ── AI backend ────────────────────────────────────────────────────────────────
AI_BACKEND      = os.getenv("AI_BACKEND", "grok").lower()          # grok | openai
GROK_API_KEY    = os.getenv("GROK_API_KEY", "")
OPENAI_API_KEY  = os.getenv("OPENAI_API_KEY", "")

GROK_BASE_URL   = "https://api.x.ai/v1"
GROK_MODEL      = "grok-3-latest"

OPENAI_MODEL    = "gpt-4o"

# ── Pastor metadata ───────────────────────────────────────────────────────────
PASTOR_NAME         = os.getenv("PASTOR_NAME", "the Pastor")
PASTOR_WEBSITE_URL  = os.getenv("PASTOR_WEBSITE_URL", "")

# ── Whisper ───────────────────────────────────────────────────────────────────
WHISPER_MODEL       = os.getenv("WHISPER_MODEL", "medium")

# ── Scraper ───────────────────────────────────────────────────────────────────
MAX_SERMONS         = int(os.getenv("MAX_SERMONS", "10"))

# ── Voice ─────────────────────────────────────────────────────────────────────
VOICE_SAMPLE_MIN_SECONDS  = float(os.getenv("VOICE_SAMPLE_MIN_SECONDS", "5"))
CHATTERBOX_DEVICE         = os.getenv("CHATTERBOX_DEVICE", "cpu")   # cuda | cpu

# Voice cloning quality — exaggeration controls voice identity strength (0.0–1.0)
# 0.7 captures accent/tonal distinctiveness more strongly from the reference
CHATTERBOX_EXAGGERATION   = float(os.getenv("CHATTERBOX_EXAGGERATION", "0.7"))
# CFG weight — 0.65 keeps synthesis closer to the reference speaker
CHATTERBOX_CFG_WEIGHT     = float(os.getenv("CHATTERBOX_CFG_WEIGHT", "0.65"))
# How many top voice clips to combine into a single reference (1–5)
CHATTERBOX_REF_CLIPS      = int(os.getenv("CHATTERBOX_REF_CLIPS", "3"))

# Pin a specific WAV file as the reference voice (skips automatic clip selection).
# Set to empty string to let the scorer pick the best clip automatically.
_ref_file_env             = os.getenv("CHATTERBOX_REF_FILE", "")
CHATTERBOX_REF_FILE       = Path(_ref_file_env) if _ref_file_env else None

# Local directory where chatterbox model weights are stored (downloaded once).
# Avoids repeated HuggingFace network calls on every startup.
CHATTERBOX_MODEL_DIR      = Path(os.getenv("CHATTERBOX_MODEL_DIR",
                                           str(DATA_DIR / "models" / "chatterbox")))

# HuggingFace mirror (set to https://hf-mirror.com if huggingface.co is blocked)
HF_ENDPOINT               = os.getenv("HF_ENDPOINT", "")

# ── Transcription ────────────────────────────────────────────────────────────
TRIM_START_SECONDS = int(os.getenv("TRIM_START_SECONDS", "40"))  # remove intro
TRIM_END_SECONDS   = int(os.getenv("TRIM_END_SECONDS", "40"))    # remove outro

# ── Misc ──────────────────────────────────────────────────────────────────────
RESPONSE_LANGUAGE   = os.getenv("RESPONSE_LANGUAGE", "en")

def validate():
    """Raise early if critical config is missing."""
    errors = []
    if not PASTOR_WEBSITE_URL:
        errors.append("PASTOR_WEBSITE_URL is not set in .env")
    if AI_BACKEND == "grok" and not GROK_API_KEY:
        errors.append("GROK_API_KEY is not set in .env")
    if AI_BACKEND == "openai" and not OPENAI_API_KEY:
        errors.append("OPENAI_API_KEY is not set in .env")
    if errors:
        raise EnvironmentError("\n".join(errors))
