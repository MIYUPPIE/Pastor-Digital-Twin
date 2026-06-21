"""
main.py  –  Pastor Digital Twin · Master Orchestrator & CLI
─────────────────────────────────────────────────────────────
Two workflows:

OPTION A: AUTOMATIC SCRAPING
──────────────────────────────
  python main.py pipeline

OPTION B: MANUAL AUDIO FILES (Recommended for custom sermons)
──────────────────────────────────────────────────────────────
  1. Copy your sermon .mp3 files to: data/sermons/
  2. Run: python main.py auto-process
     (transcribe → split → build-kb → ready to chat)

INDIVIDUAL STEPS:
─────────────────
  python main.py setup                  → copy .env.example → .env
  python main.py transcribe             → Whisper STT on all audio files
  python main.py split                  → split audio into voice-training clips
  python main.py build-kb               → build AI knowledge base
  python main.py chat                   → interactive Q&A
  python main.py ask "YOUR_QUESTION"    → single question

OPTIONS:
  --no-audio        → disable voice playback (text only)
  --force-rebuild   → force rebuild knowledge base
  --ref PATH        → specific reference WAV for voice cloning
  --audio-dir PATH  → alternate sermon directory (default: data/sermons/)
"""

import argparse
import logging
import shutil
import sys
from pathlib import Path

# ── logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── helpers ───────────────────────────────────────────────────────────────────

def banner(msg: str):
    print(f"\n{'─'*60}")
    print(f"  {msg}")
    print(f"{'─'*60}")


def require_env():
    import config
    try:
        config.validate()
    except EnvironmentError as e:
        print(f"\n[ERROR] {e}")
        print("Edit your .env file and try again.\n")
        sys.exit(1)


# ── pipeline steps ────────────────────────────────────────────────────────────

def step_setup():
    env_file = Path("./.env").resolve()
    if env_file.exists():
        print(f".env already exists at {env_file}")
    else:
        shutil.copy(".env.example", ".env")
        print(f"Created .env from .env.example at {env_file}")
    print("\nNext: open .env and fill in your API keys + PASTOR_WEBSITE_URL, then re-run.")


def step_scrape(url: str = None, use_selenium: bool = False, skip_if_exists: bool = False) -> list[dict]:
    banner("STEP 1 · Scraping sermon audio URLs")
    require_env()
    import config, json
    from modules.scraper import scrape_sermons

    cache = config.DATA_DIR / "sermon_list.json"
    if cache.exists() and skip_if_exists:
        print(f"✓ Sermon list already exists. Loading from cache.")
        sermons = json.loads(cache.read_text())
        print(f"Loaded {len(sermons)} sermon(s) from {cache}")
        return sermons

    sermons = scrape_sermons(url=url, use_selenium=use_selenium)
    if not sermons:
        print("[WARN] No sermons found. Try --selenium or check the website URL.")
        return []

    print(f"\nFound {len(sermons)} sermon(s):")
    for i, s in enumerate(sermons, 1):
        print(f"  {i:3}. {s.get('title') or '(no title)':50s}  {s['url'][:60]}")

    # Persist sermon list for next step
    cache.write_text(json.dumps(sermons, indent=2, ensure_ascii=False))
    print(f"\nSaved sermon list → {cache}")
    return sermons


def step_download(sermons: list[dict] = None) -> list[Path]:
    banner("STEP 2 · Downloading sermon audio")
    require_env()
    import config, json
    from modules.downloader import download_all

    if sermons is None:
        cache = config.DATA_DIR / "sermon_list.json"
        if not cache.exists():
            print("[ERROR] Run 'scrape' step first.")
            sys.exit(1)
        sermons = json.loads(cache.read_text())

    paths = download_all(sermons)
    print(f"\nDownloaded {len(paths)} audio file(s) → {config.SERMONS_DIR}")
    return paths


def step_transcribe(audio_paths: list[Path] = None) -> list[dict]:
    banner("STEP 3 · Transcribing audio → text (Whisper)")
    require_env()
    import config
    from modules.transcriber import transcribe_all

    if audio_paths is None:
        audio_paths = sorted(config.SERMONS_DIR.glob("*.*"))
        ext = (".mp3", ".m4a", ".wav", ".ogg", ".flac", ".aac", ".opus")
        audio_paths = [p for p in audio_paths if p.suffix.lower() in ext]

    if not audio_paths:
        print("[ERROR] No audio files found. Run 'download' step first.")
        sys.exit(1)

    results = transcribe_all(audio_paths)
    print(f"\nTranscribed {len(results)} file(s) → {config.TRANSCRIPTS_DIR}")
    return results


def step_split(audio_paths: list[Path] = None) -> list[Path]:
    banner("STEP 4 · Splitting audio into voice-training clips")
    require_env()
    import config
    from modules.audio_splitter import split_all

    if audio_paths is None:
        audio_paths = sorted(config.SERMONS_DIR.glob("*.*"))
        ext = (".mp3", ".m4a", ".wav", ".ogg", ".flac", ".aac", ".opus")
        audio_paths = [p for p in audio_paths if p.suffix.lower() in ext]

    if not audio_paths:
        print("[ERROR] No audio files found. Run 'download' step first.")
        sys.exit(1)

    clips = split_all(audio_paths)
    print(f"\nCreated {len(clips)} voice-training clips → {config.VOICE_SAMPLES_DIR}")
    return clips


def step_build_kb(force: bool = False) -> Path:
    banner("STEP 5 · Building AI knowledge base from transcripts")
    require_env()
    from modules.knowledge_base import build
    kb_path = build(force=force)
    print(f"\nKnowledge base ready → {kb_path}")
    return kb_path


def step_download_model(force: bool = False):
    """Download Chatterbox TTS model weights once to data/models/chatterbox/."""
    banner("Downloading Chatterbox TTS model weights")
    from modules.voice_cloner import download_model
    model_dir = download_model(force=force)
    print(f"\nChatterbox weights ready → {model_dir}")


def step_chat(
    ref_wav: Path = None,
    play_audio: bool = True,
):
    banner("STEP 6 · Interactive Q&A with the Pastor's Digital Twin")
    require_env()
    from modules.tts_engine import interactive_session
    interactive_session(reference_wav=ref_wav, play_audio=play_audio)


def step_ask(
    question: str,
    ref_wav: Path = None,
    play_audio: bool = True,
):
    require_env()
    from modules.tts_engine import respond_and_speak
    result = respond_and_speak(
        question      = question,
        reference_wav = ref_wav,
        play_audio    = play_audio,
    )
    print(f"\n{result['answer_text']}\n")
    print(f"Audio → {result['audio_path']}")


def step_pipeline(url: str = None, use_selenium: bool = False, force_kb: bool = False, resume: bool = False):
    import config, json
    
    if resume:
        banner("RESUMING PIPELINE: checking what's already done…")
        require_env()
        
        # Check which steps are complete
        sermon_list_exists = (config.DATA_DIR / "sermon_list.json").exists()
        audio_files_exist  = len(list(config.SERMONS_DIR.glob("*.*"))) > 0
        transcripts_exist  = len(list(config.TRANSCRIPTS_DIR.glob("*.txt"))) > 0
        clips_exist        = len(list(config.VOICE_SAMPLES_DIR.glob("*.wav"))) > 0
        kb_exists          = (config.KB_DIR / "knowledge_base.jsonl").exists()
        
        print(f"  Scrape:        {'✓' if sermon_list_exists else '✗'}")
        print(f"  Download:      {'✓' if audio_files_exist else '✗'}")
        print(f"  Transcribe:    {'✓' if transcripts_exist else '✗'}")
        print(f"  Split:         {'✓' if clips_exist else '✗'}")
        print(f"  Build-KB:      {'✓' if kb_exists else '✗'}")
        print()
        
        # Start from the first incomplete step
        if not sermon_list_exists:
            sermons = step_scrape(url=url, use_selenium=use_selenium, skip_if_exists=False)
        else:
            sermons = json.loads((config.DATA_DIR / "sermon_list.json").read_text())
            
        if not audio_files_exist:
            audio_paths = step_download(sermons)
        else:
            audio_paths = sorted(config.SERMONS_DIR.glob("*.*"))
            ext = (".mp3", ".m4a", ".wav", ".ogg", ".flac", ".aac", ".opus")
            audio_paths = [p for p in audio_paths if p.suffix.lower() in ext]
            
        if not transcripts_exist:
            step_transcribe(audio_paths)
            
        if not clips_exist:
            step_split(audio_paths)
            
        if not kb_exists:
            step_build_kb(force=force_kb)
            
        banner("Pipeline RESUMED and complete! Run: python main.py chat")
    else:
        banner("FULL PIPELINE: scrape → download → transcribe → split → build-kb")
        require_env()
        sermons      = step_scrape(url=url, use_selenium=use_selenium, skip_if_exists=True)
        audio_paths  = step_download(sermons)
        step_transcribe(audio_paths)
        step_split(audio_paths)
        step_build_kb(force=force_kb)
        banner("Pipeline complete! Run: python main.py chat")


def step_auto_process(audio_dir: Path = None, force_kb: bool = False):
    """
    Fast path: transcribe + split + build-KB for manually-added audio files.
    User just needs to copy .mp3 files to data/sermons/ and run this.
    """
    require_env()
    import config
    
    audio_dir = Path(audio_dir or config.SERMONS_DIR)
    if not audio_dir.exists():
        print(f"[ERROR] Audio directory not found: {audio_dir}")
        print(f"Create it and add your sermon .mp3 files there.")
        sys.exit(1)
    
    # Find all audio files
    ext = (".mp3", ".m4a", ".wav", ".ogg", ".flac", ".aac", ".opus")
    audio_paths = sorted(audio_dir.glob("*.*"))
    audio_paths = [p for p in audio_paths if p.suffix.lower() in ext]
    
    if not audio_paths:
        print(f"[ERROR] No audio files found in {audio_dir}")
        print(f"Add your sermon files (.mp3, .wav, etc.) there and try again.")
        sys.exit(1)
    
    banner(f"AUTO-PROCESSING {len(audio_paths)} SERMON(S)")
    print(f"Audio folder: {audio_dir}\n")
    
    step_transcribe(audio_paths)
    step_split(audio_paths)
    step_build_kb(force=force_kb)
    banner("Processing complete! Run: python main.py chat")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Pastor Digital Twin – CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "command",
        choices=["setup", "scrape", "download", "transcribe", "split", "build-kb",
                 "download-model", "chat", "ask", "pipeline", "auto-process"],
        help="Pipeline step to run",
    )
    parser.add_argument("question", nargs="?", help="Question for 'ask' command")
    parser.add_argument("--no-audio",       action="store_true", help="Disable audio playback")
    parser.add_argument("--force-rebuild",  action="store_true", help="Force rebuild knowledge base")
    parser.add_argument("--resume",         action="store_true", help="Resume from last incomplete step")
    parser.add_argument("--selenium",       action="store_true", help="Use Selenium for JS-heavy sites")
    parser.add_argument("--audio-dir",      type=Path,           help="Custom sermon audio directory (default: data/sermons/)")
    parser.add_argument("--ref",            type=Path,           help="Reference WAV for voice cloning")
    parser.add_argument("--url",            type=str,            help="Override website URL")

    args = parser.parse_args()
    play = not args.no_audio

    if args.command == "setup":
        step_setup()

    elif args.command == "scrape":
        step_scrape(url=args.url, use_selenium=args.selenium)

    elif args.command == "download":
        step_download()

    elif args.command == "transcribe":
        step_transcribe()

    elif args.command == "split":
        step_split()

    elif args.command == "build-kb":
        step_build_kb(force=args.force_rebuild)

    elif args.command == "download-model":
        step_download_model(force=args.force_rebuild)

    elif args.command == "chat":
        step_chat(ref_wav=args.ref, play_audio=play)

    elif args.command == "ask":
        if not args.question:
            print("[ERROR] Provide a question: python main.py ask \"Your question here\"")
            sys.exit(1)
        step_ask(args.question, ref_wav=args.ref, play_audio=play)

    elif args.command == "pipeline":
        step_pipeline(url=args.url, use_selenium=args.selenium, force_kb=args.force_rebuild, resume=args.resume)

    elif args.command == "auto-process":
        step_auto_process(audio_dir=args.audio_dir, force_kb=args.force_rebuild)


if __name__ == "__main__":
    main()
