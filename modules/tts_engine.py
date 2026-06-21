"""
modules/tts_engine.py
──────────────────────
High-level Text-to-Speech engine that combines:
  1. AI response generation  (ai_responder.py)
  2. Voice synthesis         (voice_cloner.py  – Chatterbox)
  3. Playback                (sounddevice / playsound)

This is the single module callers use during live Q&A.

Usage:
    from modules.tts_engine import respond_and_speak
    respond_and_speak("What does the Bible say about forgiveness?")
"""

import logging
import time
from pathlib import Path

import config
from modules import ai_responder, voice_cloner

logger = logging.getLogger(__name__)


# ── optional playback ─────────────────────────────────────────────────────────

def _play_wav(wav_path: Path):
    """Play a WAV file. Tries sounddevice → aplay (Linux) → afplay (macOS)."""
    # 1. sounddevice + soundfile  (cross-platform, already installed)
    try:
        import sounddevice as sd
        import soundfile as sf
        data, samplerate = sf.read(str(wav_path))
        sd.play(data, samplerate)
        sd.wait()
        return
    except Exception as exc:
        logger.debug(f"sounddevice playback failed: {exc}")

    # 2. aplay  (Linux / ALSA)
    try:
        import subprocess, sys
        if sys.platform.startswith("linux"):
            subprocess.run(["aplay", str(wav_path)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
    except Exception as exc:
        logger.debug(f"aplay failed: {exc}")

    # 3. afplay  (macOS)
    try:
        import subprocess, sys
        if sys.platform == "darwin":
            subprocess.run(["afplay", str(wav_path)], check=True)
            return
    except Exception as exc:
        logger.debug(f"afplay failed: {exc}")

    logger.warning(f"Could not auto-play audio. Open manually: {wav_path}")


# ── public API ────────────────────────────────────────────────────────────────

def respond_and_speak(
    question: str,
    reference_wav: Path = None,
    play_audio: bool = True,
    save_text: bool = True,
    exaggeration: float = None,
    cfg_weight: float = None,
) -> dict:
    """
    Full pipeline: question → AI text → cloned voice audio.

    Args:
        question      : The user's question.
        reference_wav : Reference voice clip (auto-selects best if None).
        play_audio    : Whether to play the audio immediately.
        save_text     : Whether to save the text response alongside the audio.
        exaggeration  : Chatterbox emotion intensity (0.0–1.0). Defaults to config value.
        cfg_weight    : Chatterbox CFG weight. Defaults to config value.

    Returns:
        {
          "question"   : str,
          "answer_text": str,
          "audio_path" : Path,
        }
    """
    if exaggeration is None:
        exaggeration = config.CHATTERBOX_EXAGGERATION
    if cfg_weight is None:
        cfg_weight = config.CHATTERBOX_CFG_WEIGHT
    logger.info(f"\n{'─'*60}")
    logger.info(f"Q: {question}")

    # 1. Generate text response
    answer_text = ai_responder.ask(question)
    logger.info(f"A: {answer_text[:120]}…")

    # 2. Synthesise voice
    ts         = int(time.time())
    audio_path = config.OUTPUTS_DIR / f"response_{ts}.wav"
    voice_cloner.synthesise_to_file(
        text          = answer_text,
        output_path   = audio_path,
        reference_wav = reference_wav,
        exaggeration  = exaggeration,
        cfg_weight    = cfg_weight,
    )

    # 3. Optionally save text alongside audio
    if save_text:
        txt_path = audio_path.with_suffix(".txt")
        txt_path.write_text(
            f"Q: {question}\n\nA: {answer_text}\n",
            encoding="utf-8",
        )

    # 4. Optionally play
    if play_audio:
        _play_wav(audio_path)

    return {
        "question"   : question,
        "answer_text": answer_text,
        "audio_path" : audio_path,
    }


def respond_text_only(question: str) -> str:
    """
    Return only the text response (no voice synthesis).
    Useful for testing the AI layer independently.
    """
    return ai_responder.ask(question)


def interactive_session(reference_wav: Path = None, play_audio: bool = True):
    """
    Start an interactive terminal Q&A session with the pastor's digital twin.
    Type 'quit' or 'exit' to stop.
    """
    conversation: list[dict] = []
    print(f"\n{'='*60}")
    print(f"  Welcome – you are now speaking with the digital twin of")
    print(f"  {config.PASTOR_NAME}")
    print(f"  Type your question and press Enter. Type 'quit' to exit.")
    print(f"{'='*60}\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[Session ended]")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("[Goodbye]")
            break

        # Maintain conversation history
        conversation.append({"role": "user", "content": question})

        if len(conversation) == 1:
            # First turn – use single-shot ask
            answer_text = ai_responder.ask(question)
        else:
            # Multi-turn – include history
            answer_text = ai_responder.ask_with_history(conversation)

        conversation.append({"role": "assistant", "content": answer_text})

        print(f"\n{config.PASTOR_NAME}: {answer_text}\n")

        # Synthesise & play
        try:
            ts         = int(time.time())
            audio_path = config.OUTPUTS_DIR / f"response_{ts}.wav"
            voice_cloner.synthesise_to_file(
                text          = answer_text,
                output_path   = audio_path,
                reference_wav = reference_wav,
            )
            if play_audio:
                _play_wav(audio_path)
        except Exception as exc:
            logger.error(f"Voice synthesis failed: {exc}")
