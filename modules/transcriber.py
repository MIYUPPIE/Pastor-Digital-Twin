"""
modules/transcriber.py
───────────────────────
Transcribes audio files to text using OpenAI Whisper (local, free, offline).

Process:
  1. Load a Whisper model (cached after first load).
  2. For each audio file:
     - Trim first 40 seconds (intro/music) and last 40 seconds (outro/credits)
     - Run transcription → plain text.
     - Save .txt + .json (with word-level timestamps) to data/transcriptions/.
  3. Skip files already transcribed.

Returns the local Path of each transcript file.
"""

import json
import logging
from pathlib import Path

import config

logger = logging.getLogger(__name__)

_whisper_model = None   # lazy-loaded singleton


def _get_model():
    global _whisper_model
    if _whisper_model is None:
        import whisper
        logger.info(f"Loading Whisper model '{config.WHISPER_MODEL}' (first run may download it)…")
        _whisper_model = whisper.load_model(config.WHISPER_MODEL)
        logger.info("Whisper model loaded.")
    return _whisper_model


def _trim_audio(audio_path: Path, start_seconds: int = None, end_seconds: int = None) -> Path:
    """
    Create a trimmed copy of the audio file (removes intro/outro).
    Returns path to trimmed file (cached if already trimmed).
    """
    from pydub import AudioSegment
    
    start_seconds = start_seconds or config.TRIM_START_SECONDS
    end_seconds   = end_seconds or config.TRIM_END_SECONDS
    
    trimmed_path = audio_path.parent / f"{audio_path.stem}_trimmed{audio_path.suffix}"
    
    # Use cached trimmed file if it exists
    if trimmed_path.exists():
        return trimmed_path
    
    logger.info(f"    Trimming {start_seconds}s from start + {end_seconds}s from end…")
    audio = AudioSegment.from_file(str(audio_path))
    
    # Calculate milliseconds
    start_ms = start_seconds * 1000
    end_ms   = len(audio) - (end_seconds * 1000)
    
    # Trim
    trimmed = audio[start_ms:end_ms]
    trimmed.export(str(trimmed_path), format=audio_path.suffix.lstrip("."))
    
    logger.info(f"    Trimmed audio: {len(audio)/1000:.0f}s → {len(trimmed)/1000:.0f}s")
    return trimmed_path


def transcribe_audio(audio_path: Path, out_dir: Path = None) -> dict:
    """
    Transcribe a single audio file.
    
    Steps:
      1. Trim first + last 40 seconds (removes intro/outro)
      2. Transcribe with Whisper
      3. Save .txt + .json

    Returns:
        {
          "text_path": Path,     # .txt transcript
          "json_path": Path,     # .json with segments + timestamps
          "text": str,           # raw transcript text
        }
    """
    audio_path = Path(audio_path)
    out_dir = Path(out_dir or config.TRANSCRIPTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = audio_path.stem
    txt_path  = out_dir / f"{stem}.txt"
    json_path = out_dir / f"{stem}.json"

    # Skip if already done
    if txt_path.exists() and json_path.exists():
        logger.info(f"  [SKIP] Already transcribed: {stem}")
        return {
            "text_path": txt_path,
            "json_path": json_path,
            "text": txt_path.read_text(encoding="utf-8"),
        }

    logger.info(f"  Transcribing: {audio_path.name}")
    
    # Trim first & last N seconds
    trimmed_path = _trim_audio(audio_path)
    model = _get_model()

    result = model.transcribe(
        str(trimmed_path),
        language=config.RESPONSE_LANGUAGE if config.RESPONSE_LANGUAGE != "en" else None,
        verbose=False,
        word_timestamps=True,
    )

    text = result["text"].strip()

    # Save plain text
    txt_path.write_text(text, encoding="utf-8")

    # Save structured JSON
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "source": str(audio_path),
                "trimmed": f"Removed first {config.TRIM_START_SECONDS}s and last {config.TRIM_END_SECONDS}s",
                "language": result.get("language"),
                "segments": result.get("segments", []),
                "text": text,
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )

    logger.info(f"  Transcript saved → {txt_path.name}")
    return {"text_path": txt_path, "json_path": json_path, "text": text}


def transcribe_all(audio_paths: list[Path], out_dir: Path = None) -> list[dict]:
    """
    Transcribe every audio file in the list.
    Returns list of result dicts (one per file).
    """
    results = []
    for i, ap in enumerate(audio_paths, 1):
        logger.info(f"[{i}/{len(audio_paths)}] {ap.name}")
        res = transcribe_audio(ap, out_dir)
        results.append(res)
    logger.info(f"Transcribed {len(results)} files.")
    return results
