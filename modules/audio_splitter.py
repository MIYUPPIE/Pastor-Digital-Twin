"""
modules/audio_splitter.py
──────────────────────────
Splits sermon audio into clean, short clips for Chatterbox voice-cloning training.

Why split?
  Chatterbox (and most voice-cloning tools) need:
    • Many short samples (5–30 s each).
    • Samples that contain only the target speaker.
    • No background music, applause, or silence.

Strategy:
  1. Use pydub + librosa silence detection to find natural speech pauses.
  2. Discard clips shorter than MIN_SECONDS or with low RMS energy.
  3. Save clips as 16 kHz mono WAV (ideal for voice models).
  4. Optionally use the Whisper transcript JSON to align clips to spoken sentences.
"""

import json
import logging
import math
from pathlib import Path

import numpy as np
from pydub import AudioSegment
from pydub.silence import split_on_silence, detect_silence

import config

logger = logging.getLogger(__name__)

# ── Tunable defaults ─────────────────────────────────────────────────────────
SAMPLE_RATE       = 16_000          # Hz  – required by most voice models
MIN_SILENCE_MS    = 600             # ms  – minimum silence for a split point
SILENCE_THRESH_DB = -40             # dBFS – anything quieter is "silence"
MAX_CHUNK_MS      = 25_000          # 25 s max per clip
MIN_CHUNK_MS      = int(config.VOICE_SAMPLE_MIN_SECONDS * 1000)
EXPORT_FORMAT     = "wav"


# ── helpers ───────────────────────────────────────────────────────────────────

def _to_mono_16k(audio: AudioSegment) -> AudioSegment:
    return audio.set_channels(1).set_frame_rate(SAMPLE_RATE)


def _rms_ok(audio: AudioSegment, min_dbfs: float = -50.0) -> bool:
    """Return True if the clip has enough energy (not just noise/silence)."""
    return audio.dBFS > min_dbfs


def _chunks_from_silence(audio: AudioSegment) -> list[AudioSegment]:
    """Split audio on silence; merge small chunks; discard tiny ones."""
    raw_chunks = split_on_silence(
        audio,
        min_silence_len=MIN_SILENCE_MS,
        silence_thresh=SILENCE_THRESH_DB,
        keep_silence=200,       # keep 200 ms of silence at edges (natural)
    )

    merged: list[AudioSegment] = []
    current = AudioSegment.empty()

    for chunk in raw_chunks:
        if len(current) + len(chunk) <= MAX_CHUNK_MS:
            current += chunk
        else:
            if len(current) >= MIN_CHUNK_MS:
                merged.append(current)
            current = chunk

    if len(current) >= MIN_CHUNK_MS:
        merged.append(current)

    return merged


def _chunks_from_transcript(
    audio: AudioSegment, json_path: Path
) -> list[AudioSegment]:
    """
    Use Whisper segment timestamps to cut at sentence boundaries,
    yielding more natural, context-rich training clips.
    """
    with open(json_path, encoding="utf-8") as fh:
        data = json.load(fh)

    segments = data.get("segments", [])
    if not segments:
        logger.warning("  Transcript has no segments – falling back to silence split")
        return _chunks_from_silence(audio)

    chunks = []
    buffer_seg = AudioSegment.empty()
    buffer_ms  = 0.0

    for seg in segments:
        start_ms = seg["start"] * 1000
        end_ms   = seg["end"]   * 1000
        clip_ms  = end_ms - start_ms

        if clip_ms < 100:
            continue

        clip = audio[start_ms:end_ms]

        if buffer_ms + clip_ms > MAX_CHUNK_MS and len(buffer_seg) >= MIN_CHUNK_MS:
            chunks.append(buffer_seg)
            buffer_seg = AudioSegment.empty()
            buffer_ms  = 0.0

        buffer_seg += clip
        buffer_ms  += clip_ms

    if len(buffer_seg) >= MIN_CHUNK_MS:
        chunks.append(buffer_seg)

    return chunks


# ── public API ────────────────────────────────────────────────────────────────

def split_audio(
    audio_path: Path,
    out_dir: Path = None,
    transcript_json: Path = None,
) -> list[Path]:
    """
    Split a single audio file into voice-training clips.

    Args:
        audio_path      : Path to the source audio file.
        out_dir         : Destination folder (default: data/voice_samples/).
        transcript_json : Optional Whisper JSON for sentence-boundary splitting.

    Returns:
        List of Paths to the saved WAV clips.
    """
    audio_path = Path(audio_path)
    out_dir    = Path(out_dir or config.VOICE_SAMPLES_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = audio_path.stem

    # Check if already split
    existing = sorted(out_dir.glob(f"{stem}_clip_*.wav"))
    if existing:
        logger.info(f"  [SKIP] Already split: {stem} ({len(existing)} clips)")
        return existing

    logger.info(f"  Loading audio: {audio_path.name}")
    audio = AudioSegment.from_file(str(audio_path))
    audio = _to_mono_16k(audio)

    logger.info(f"  Duration: {len(audio)/1000:.1f}s  | Splitting…")

    if transcript_json and Path(transcript_json).exists():
        logger.info("  Using transcript segments for splitting")
        chunks = _chunks_from_transcript(audio, transcript_json)
    else:
        logger.info("  Using silence detection for splitting")
        chunks = _chunks_from_silence(audio)

    # Filter and export
    saved = []
    for idx, chunk in enumerate(chunks, 1):
        if not _rms_ok(chunk):
            continue   # skip near-silent clips
        fname  = out_dir / f"{stem}_clip_{idx:04d}.wav"
        chunk.export(str(fname), format=EXPORT_FORMAT)
        saved.append(fname)

    logger.info(f"  Saved {len(saved)} clips from {audio_path.name}")
    return saved


def split_all(
    audio_paths: list[Path],
    out_dir: Path = None,
    transcripts_dir: Path = None,
) -> list[Path]:
    """
    Split all audio files. Returns flat list of all clip Paths.
    """
    transcripts_dir = Path(transcripts_dir or config.TRANSCRIPTS_DIR)
    all_clips: list[Path] = []

    for i, ap in enumerate(audio_paths, 1):
        logger.info(f"[{i}/{len(audio_paths)}] Splitting {ap.name}")
        json_path = transcripts_dir / f"{ap.stem}.json"
        clips = split_audio(ap, out_dir, transcript_json=json_path)
        all_clips.extend(clips)

    logger.info(f"Total training clips: {len(all_clips)}")
    return all_clips
