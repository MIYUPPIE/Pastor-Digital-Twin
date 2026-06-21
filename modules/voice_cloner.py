"""
modules/voice_cloner.py
────────────────────────
Voice cloning using Chatterbox TTS (Resemble AI).
https://github.com/resemble-ai/chatterbox

How it works
────────────
Chatterbox is zero-shot: pass a ~10-15 s reference WAV of the target speaker
and it synthesises new speech in that voice.

Model weights are downloaded ONCE to data/models/chatterbox/ and then loaded
locally via ChatterboxTTS.from_local() — no HuggingFace network call on every
startup.

Public API
──────────
    download_model()          – download weights (run once; safe to re-run)
    pick_best_reference()     – choose best WAV from data/voice_samples/
    synthesise()              – text -> torch.Tensor (waveform)
    synthesise_to_file()      – text -> saved WAV file
"""

import logging
import subprocess
import time
from pathlib import Path

import torch
import torchaudio

import config

logger = logging.getLogger(__name__)

# ── constants ─────────────────────────────────────────────────────────────────

_REPO_ID     = "ResembleAI/chatterbox"
_HF_BASE     = "https://huggingface.co"
_MODEL_FILES = [
    "ve.safetensors",
    "t3_cfg.safetensors",
    "s3gen.safetensors",
    "tokenizer.json",
    "conds.pt",
]

_cb_model = None   # cached model instance


# ── model download ────────────────────────────────────────────────────────────

def _file_url(filename: str) -> str:
    base = config.HF_ENDPOINT.rstrip("/") if config.HF_ENDPOINT else _HF_BASE
    return f"{base}/{_REPO_ID}/resolve/main/{filename}"


def download_model(model_dir: Path = None, force: bool = False) -> Path:
    """
    Download Chatterbox model weights into model_dir (once).

    Uses wget --continue so interrupted downloads resume automatically.
    Falls back to Python requests if wget is unavailable.

    Args:
        model_dir: destination directory  (default: config.CHATTERBOX_MODEL_DIR)
        force:     re-download even if files already exist

    Returns:
        Path to the model directory.
    """
    model_dir = Path(model_dir or config.CHATTERBOX_MODEL_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)

    to_fetch = _MODEL_FILES if force else _incomplete_files(model_dir)
    if not to_fetch:
        logger.info(f"Chatterbox weights already present in {model_dir}")
        return model_dir

    logger.info(f"Downloading {len(to_fetch)} Chatterbox weight file(s) -> {model_dir}")

    for filename in to_fetch:
        dest = model_dir / filename
        url  = _file_url(filename)
        logger.info(f"  > {filename}")
        _download_file(url, dest)

    logger.info("All Chatterbox weights downloaded.")
    return model_dir


def _remote_size(filename: str) -> int | None:
    """Return Content-Length for a model file via a HEAD request, or None on failure."""
    import requests
    url = _file_url(filename)
    try:
        r = requests.head(url, allow_redirects=True, timeout=30)
        cl = r.headers.get("Content-Length") or r.headers.get("content-length")
        return int(cl) if cl else None
    except Exception:
        return None


def _incomplete_files(model_dir: Path) -> list:
    """
    Return list of filenames that are missing or truncated.

    For each file a HEAD request is made to get the expected Content-Length;
    if the local file size doesn't match, the file is re-queued.
    This correctly catches partial downloads whose headers are still intact.
    """
    incomplete = []
    for fname in _MODEL_FILES:
        dest = model_dir / fname
        if not dest.exists() or dest.stat().st_size == 0:
            incomplete.append(fname)
            continue
        local_size = dest.stat().st_size
        remote_size = _remote_size(fname)
        if remote_size is not None and local_size < remote_size:
            logger.warning(
                f"{fname}: local {local_size:,} B < remote {remote_size:,} B — resuming download"
            )
            incomplete.append(fname)
    return incomplete


def _download_file(url: str, dest: Path, retries: int = 5) -> None:
    """
    Download url -> dest.
    Prefers wget (supports --continue / resume).
    Uses --tries=1 so wget never internally retries with an expired signed URL;
    our own loop calls wget again fresh each time to get a renewed URL.
    Falls back to Python requests with chunked streaming + byte-range resume.
    """
    import shutil
    wget_path = shutil.which("wget")

    for attempt in range(1, retries + 1):
        if wget_path:
            cmd = [
                wget_path,
                "--continue",       # resume from existing partial file
                "--tries=1",        # no internal retries — our loop handles it
                "--timeout=120",
                "--show-progress",
                "-O", str(dest),
                url,                # always the original HF URL — gets a fresh signed CDN URL
            ]
            result = subprocess.run(cmd)
            if result.returncode == 0:
                return
            logger.warning(f"wget attempt {attempt}/{retries} failed for {dest.name}")
            if attempt < retries:
                time.sleep(5 * attempt)
                continue

        # ── requests fallback ──────────────────────────────────────────────
        import requests
        existing = dest.stat().st_size if dest.exists() else 0
        headers  = {"Range": f"bytes={existing}-"} if existing else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=120) as r:
                r.raise_for_status()
                mode = "ab" if existing else "wb"
                with open(dest, mode) as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            return
        except Exception as exc:
            logger.warning(f"requests attempt {attempt}/{retries} failed for {dest.name}: {exc}")
            if attempt < retries:
                time.sleep(5 * attempt)

    raise RuntimeError(f"Failed to download {url} after {retries} attempts.")


# ── model loader ──────────────────────────────────────────────────────────────

def _get_model():
    """Return the cached ChatterboxTTS instance, downloading weights if needed."""
    global _cb_model
    if _cb_model is None:
        import os
        from chatterbox.tts import ChatterboxTTS

        # Reduce CUDA memory fragmentation
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        model_dir = download_model()
        device    = config.CHATTERBOX_DEVICE

        logger.info(f"Loading Chatterbox TTS from {model_dir} on {device}...")
        _cb_model = ChatterboxTTS.from_local(str(model_dir), device=device)
        logger.info("Chatterbox TTS ready.")
    return _cb_model


# ── reference selection ───────────────────────────────────────────────────────

def pick_best_reference(
    voice_samples_dir: Path = None,
    target_duration_s: float = 15.0,
) -> "Path | None":
    """
    Select the best reference WAV from voice_samples_dir.

    Scoring (higher = better):
      * Duration closest to target_duration_s (enough context, not too long).
      * Highest RMS energy (clearest, least noisy recording).

    Returns Path to selected WAV, or None if directory is empty.
    """
    samples_dir = Path(voice_samples_dir or config.VOICE_SAMPLES_DIR)
    wavs = sorted(samples_dir.glob("*.wav"))
    if not wavs:
        logger.warning(f"No WAV clips found in {samples_dir}")
        return None

    scored = []
    for wav in wavs:
        try:
            waveform, sr = torchaudio.load(str(wav))
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            waveform  = waveform[:, : sr * 60]
            dur       = waveform.shape[1] / sr

            # Overall loudness
            rms       = float(waveform.pow(2).mean().sqrt())

            # Prosodic richness: frame-level RMS variation.
            # Nigerian English has natural tonal movement — clips with more
            # dynamic amplitude variation score higher, avoiding flat/monotone
            # clips that give the voice encoder a poor accent signal.
            frame_len  = max(1, sr // 10)                     # 100 ms frames
            frames     = waveform[0].unfold(0, frame_len, frame_len // 2)
            frame_rms  = frames.pow(2).mean(dim=1).sqrt()
            mean_rms   = float(frame_rms.mean()) + 1e-9
            prosody    = float(frame_rms.std()) / mean_rms    # coefficient of variation

            dur_score  = 1.0 / (abs(dur - target_duration_s) + 1)
            score      = dur_score * (1 + rms) * (1 + prosody)
            scored.append((score, wav))
        except Exception:
            pass

    if scored:
        scored.sort(reverse=True)
        best = scored[0][1]
        logger.info(f"Best reference clip: {best.name}")
        return best

    return wavs[0]


def build_combined_reference(
    voice_samples_dir: Path = None,
    n_clips: int = None,
    target_duration_s: float = 10.0,
) -> "Path | None":
    """
    Build the optimal reference WAV for Chatterbox voice cloning.

    Chatterbox internally uses only:
      - First 10 s at 22050 Hz for the speech decoder
      - First  6 s at 16000 Hz for the voice encoder
    so a clean, single-speaker 10-second window is optimal.
    Concatenating multiple clips creates voice transitions that confuse
    the speaker embedding — don't do it.

    This function picks the single best clip and extracts the best 10-second
    window (highest RMS energy = clearest speech). Cached as _best_reference.wav.

    Returns Path to the reference WAV, or None if no clips exist.
    """
    # If a specific reference file is pinned, use it directly.
    if config.CHATTERBOX_REF_FILE is not None:
        ref = config.CHATTERBOX_REF_FILE
        if not ref.is_absolute():
            ref = config.BASE_DIR / ref
        if ref.exists():
            logger.info(f"Using pinned reference: {ref.name}")
            return ref
        else:
            logger.warning(f"Pinned reference not found: {ref}, falling back to auto-select")

    samples_dir = Path(voice_samples_dir or config.VOICE_SAMPLES_DIR)
    out_path    = samples_dir / "_best_reference.wav"

    best_clip = pick_best_reference(samples_dir)
    if best_clip is None:
        return None

    try:
        wav, sr = torchaudio.load(str(best_clip))
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)

        target_samples = int(target_duration_s * sr)
        wav = _best_window(wav, target_samples)

        torchaudio.save(str(out_path), wav, sr)
        logger.info(
            f"Reference: best {wav.shape[-1]/sr:.1f}s window from {best_clip.name}"
        )
        return out_path
    except Exception as exc:
        logger.warning(f"Could not extract best window: {exc}, using raw clip")
        return best_clip


def _best_window(wav: torch.Tensor, max_len: int) -> torch.Tensor:
    """
    Extract the highest-energy window of length max_len from wav.
    Falls back to the first max_len samples if wav is shorter.
    """
    total = wav.shape[-1]
    if total <= max_len:
        return wav
    # Slide a window and pick the one with highest RMS
    step       = max(max_len // 4, 1)
    best_rms   = -1.0
    best_start = 0
    for start in range(0, total - max_len + 1, step):
        window = wav[:, start : start + max_len]
        rms    = float(window.pow(2).mean().sqrt())
        if rms > best_rms:
            best_rms   = rms
            best_start = start
    return wav[:, best_start : best_start + max_len]


def pick_top_references(n: int = 5, voice_samples_dir: Path = None) -> "list[Path]":
    """Return the top-n reference clips ranked by RMS energy."""
    samples_dir = Path(voice_samples_dir or config.VOICE_SAMPLES_DIR)
    wavs = sorted(samples_dir.glob("*.wav"))
    if not wavs:
        return []

    scored = []
    for wav in wavs:
        try:
            waveform, sr = torchaudio.load(str(wav))
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            waveform = waveform[:, : sr * 60]
            dur = waveform.shape[1] / sr
            if dur < config.VOICE_SAMPLE_MIN_SECONDS:
                continue
            rms = float(waveform.pow(2).mean().sqrt())
            scored.append((rms, wav))
        except Exception:
            pass

    scored.sort(reverse=True)
    return [w for _, w in scored[:n]]


# ── synthesis ─────────────────────────────────────────────────────────────────

def synthesise(
    text: str,
    reference_wav: Path = None,
    exaggeration: float = None,
    cfg_weight: float = None,
    max_chunk_chars: int = 250,
) -> torch.Tensor:
    """
    Synthesise speech from text in the pastor's cloned voice.

    Long texts are automatically split into sentence chunks (≤ max_chunk_chars)
    and synthesised sequentially to avoid CUDA out-of-memory errors.

    Args:
        text            : The text to speak.
        reference_wav   : Path to a reference WAV. If None, automatically builds
                          a combined reference from the top-N best clips.
        exaggeration    : Emotion/voice intensity 0.0-1.0. Defaults to config value.
        cfg_weight      : Classifier-free guidance strength. Defaults to config value.
        max_chunk_chars : Maximum characters per synthesis chunk (default 250).

    Returns:
        torch.Tensor waveform at model sample rate (~24 kHz).
    """
    if exaggeration is None:
        exaggeration = config.CHATTERBOX_EXAGGERATION
    if cfg_weight is None:
        cfg_weight = config.CHATTERBOX_CFG_WEIGHT

    if reference_wav is None:
        reference_wav = build_combined_reference()
    if reference_wav is None:
        raise FileNotFoundError(
            "No reference WAV found in data/voice_samples/. "
            "Run  python main.py split  first to extract voice clips."
        )

    model = _get_model()
    chunks = _chunk_text(text, max_chunk_chars)
    logger.info(
        f"Synthesising {len(text)} chars in {len(chunks)} chunk(s)  "
        f"ref={Path(reference_wav).name}"
    )

    wavs = []
    for i, chunk in enumerate(chunks, 1):
        logger.info(f"  chunk {i}/{len(chunks)}: {len(chunk)} chars")
        wav = model.generate(
            chunk,
            audio_prompt_path=str(reference_wav),
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
        )
        wavs.append(wav)
        # free GPU cache between chunks
        torch.cuda.empty_cache()

    if len(wavs) == 1:
        return wavs[0]
    return torch.cat(wavs, dim=-1)


def _chunk_text(text: str, max_chars: int = 250) -> list:
    """
    Split text on sentence boundaries into chunks of at most max_chars.
    Keeps sentences intact — never cuts mid-sentence.
    """
    import re
    # Split on sentence-ending punctuation followed by whitespace
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks, current = [], ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        # If a single sentence exceeds max_chars, split it on commas/semicolons
        if len(sentence) > max_chars:
            sub_parts = re.split(r'(?<=[,;])\s+', sentence)
            for part in sub_parts:
                if len(current) + len(part) + 1 <= max_chars:
                    current = (current + " " + part).strip()
                else:
                    if current:
                        chunks.append(current)
                    # If even one sub-part is too long, hard-split it
                    while len(part) > max_chars:
                        chunks.append(part[:max_chars])
                        part = part[max_chars:]
                    current = part
        elif len(current) + len(sentence) + 1 <= max_chars:
            current = (current + " " + sentence).strip()
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks or [text]


def synthesise_to_file(
    text: str,
    output_path: Path = None,
    reference_wav: Path = None,
    exaggeration: float = None,
    cfg_weight: float = None,
) -> Path:
    """
    Synthesise speech and save it as a WAV file.

    Args:
        text          : Text to speak.
        output_path   : Destination WAV path (auto-timestamped if None).
        reference_wav : Reference voice clip (auto-selects best if None).
        exaggeration  : Emotion intensity 0.0-1.0.
        cfg_weight    : CFG guidance strength.

    Returns:
        Path to the saved WAV file.
    """
    wav = synthesise(text, reference_wav, exaggeration, cfg_weight)

    if output_path is None:
        ts          = int(time.time())
        output_path = config.OUTPUTS_DIR / f"response_{ts}.wav"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = _get_model()
    torchaudio.save(str(output_path), wav, model.sr)
    logger.info(f"Audio saved -> {output_path}")
    return output_path
