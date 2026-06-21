# Pastor Digital Twin

> An end-to-end Python system that turns a pastor's sermon recordings into an
> interactive AI assistant that **answers questions in the pastor's own words
> and cloned voice** — and optionally generates a **talking-head video**.

### What it does

| # | Stage | Tool |
|---|-------|------|
| 1 | **Scrape** a pastor's website for sermon audio | BeautifulSoup / RSS / Selenium |
| 2 | **Download** the audio files | requests + tqdm |
| 3 | **Transcribe** with OpenAI Whisper (local, offline) | openai-whisper |
| 4 | **Split** audio into clean voice-training clips | pydub + silence detection |
| 5 | **Build** an AI knowledge base from sermon texts | chunked JSONL |
| 6 | **Clone** the pastor's voice (zero-shot) | Chatterbox TTS |
| 7 | **Answer questions** in the pastor's words & voice | Grok / OpenAI API |
| 8 | *(optional)* **Animate** a portrait with the audio | SadTalker |

---

## Architecture

```
PASTOR'S WEBSITE
        │
        ▼
┌───────────────┐    ┌──────────────┐    ┌────────────────┐
│   scraper.py  │───▶│ downloader.py│───▶│ transcriber.py │
│ (BS4+RSS+JS)  │    │  (requests)  │    │  (Whisper STT) │
└───────────────┘    └──────────────┘    └────────┬───────┘
                                                  │
                                                  ▼
                                       ┌────────────────────┐
                                       │  knowledge_base.py │
                                       │  (chunked JSONL)   │
                                       └──────────┬─────────┘
                                                  │
       ┌──────────────┐                           │   USER QUESTION
       │audio_splitter│                           │        │
       │ (pydub + VAD)│                           ▼        ▼
       └──────┬───────┘               ┌───────────────────────┐
              │                       │    ai_responder.py    │
              ▼                       │  (Grok / OpenAI API)  │
       ┌──────────────┐               └──────────┬────────────┘
       │voice_cloner.py│                         │ text response
       │  (Chatterbox) │◀────────────────────────┘
       └──────┬────────┘
              │ cloned voice WAV
              ▼
       ┌──────────────┐       ┌──────────────────┐
       │ tts_engine.py│──▶    │  SadTalker (opt.) │
       │  (playback)  │──▶    │  talking-head vid  │
       └──────────────┘       └──────────────────┘
```

---

## Quick Start

### 1 · System dependencies

```bash
# Ubuntu / Debian / Pop!_OS
sudo apt update && sudo apt install -y ffmpeg portaudio19-dev python3-dev

# macOS
brew install ffmpeg portaudio
```

### 2 · Python environment

```bash
cd /home/okhub/Documents/PROJECTS/pastor

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

> **GPU (recommended):** If you have an NVIDIA GPU, install the CUDA version of PyTorch first:
> ```bash
> pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
> ```

### 3 · Configure

```bash
python main.py setup        # creates .env from .env.example
nano .env                   # fill in your values (see below)
```

Key `.env` values:

| Variable | Description |
|---|---|
| `PASTOR_NAME` | Full name (used in AI prompts) |
| `GROK_API_KEY` | Get from [console.x.ai](https://console.x.ai/) |
| `WHISPER_MODEL` | `base` (fast, 147MB) or `small` (medium) |
| `CHATTERBOX_DEVICE` | `cuda` if you have a GPU, else `cpu` |
| `TRIM_START_SECONDS` | Remove first N seconds (intro/music) — default 40 |
| `TRIM_END_SECONDS` | Remove last N seconds (outro/credits) — default 40 |

**For automatic scraping only:**
| `PASTOR_WEBSITE_URL` | The pastor's website URL |

---

## Two Workflows

### 🎯 Workflow A: Manual Audio Files (Recommended)

**Fastest way to get started with YOUR chosen sermons:**

```bash
# 1. Copy your sermon .mp3 files to:
cp your_sermons/*.mp3 data/sermons/

# 2. Run one command:
python main.py auto-process
```

This will:
- ✓ Transcribe all audio → text
- ✓ Split into voice-training clips
- ✓ Build the knowledge base
- ✓ Ready to chat

Then start chatting:
```bash
python main.py chat
```

---

### 🤖 Workflow B: Automatic Web Scraping

**For sites with many public sermons:**

```bash
# Download and process from website:
python main.py pipeline
```

This will:
- ✓ Scrape all sermon URLs
- ✓ Download audio files
- ✓ Transcribe
- ✓ Split
- ✓ Build KB

Then chat:
```bash
python main.py chat
```

---

## Individual Steps

If you want to run steps separately:

```bash
# Setup only
python main.py setup

# Auto-process (manual files) — recommended:
python main.py auto-process --force-rebuild

# OR manual steps (if needed):
python main.py transcribe
python main.py split
python main.py build-kb --force-rebuild

# Chat
python main.py chat                      # interactive voice session
python main.py ask "What is faith?"      # single question
python main.py chat --no-audio           # text only (no voice)

# Advanced options:
python main.py auto-process --audio-dir /path/to/sermons  # custom audio folder
python main.py chat --ref path/to/voice.wav               # use specific voice clip
```

---

## How Voice Cloning Works

**Chatterbox** is a zero-shot voice-cloning TTS by Resemble AI.  
It does **not** require fine-tuning – it just needs a clean reference audio clip (~10–20 s).

The `split` step:
1. Loads each sermon audio.
2. Detects silences to find natural sentence boundaries.
3. Uses Whisper timestamps (if available) for even cleaner cuts.
4. Exports short 16 kHz mono WAV clips to `data/voice_samples/`.

The `voice_cloner.py` then:
1. Automatically picks the best clip (closest to 15 s, highest RMS energy).
2. Passes it as the `audio_prompt_path` to Chatterbox.
3. Chatterbox generates speech in the pastor's voice for any text.

---

## File Structure

```
pastor/
├── .env.example           ← copy to .env and fill in
├── .env                   ← your secrets (gitignored)
├── config.py              ← all settings in one place
├── main.py                ← CLI orchestrator
├── requirements.txt
├── sadtalker_setup.py     ← SadTalker installer & runner
├── modules/
│   ├── scraper.py         ← web scraping (BS4 + RSS + Selenium)
│   ├── downloader.py      ← audio download
│   ├── transcriber.py     ← Whisper STT
│   ├── audio_splitter.py  ← voice-training clip generator
│   ├── voice_cloner.py    ← Chatterbox zero-shot voice cloning
│   ├── knowledge_base.py  ← sermon chunk indexing & search
│   ├── ai_responder.py    ← Grok / OpenAI pastoral response
│   └── tts_engine.py      ← full Q&A + playback pipeline
├── data/
│   ├── sermons/           ← downloaded / manually-added audio
│   ├── transcriptions/    ← .txt + .json transcripts
│   ├── voice_samples/     ← split clips (WAV, 16 kHz mono)
│   ├── knowledge_base/    ← knowledge_base.jsonl + meta.json
│   └── models/chatterbox/ ← cached model weights
├── outputs/responses/     ← saved answer text + audio
└── SadTalker/             ← talking-head video generator (optional)
```

---

## SadTalker Integration (Optional)

Generate a talking-head video from a portrait image and the cloned voice audio:

```bash
# One-time setup (clones repo, installs deps, downloads weights)
python sadtalker_setup.py setup

# Verify model files
python sadtalker_setup.py verify

# Generate a video
python sadtalker_setup.py run --image portrait.jpg --audio outputs/responses/response.wav

# Or launch the Gradio web UI
python sadtalker_setup.py ui
```

> SadTalker uses its own virtual environment inside `SadTalker/.venv/` and does
> not interfere with the main project's dependencies.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| No sermons found | Try `--selenium`; the site may use JavaScript to render audio links |
| Whisper is slow | Use `WHISPER_MODEL=base` or run on GPU |
| Voice sounds robotic | Use a longer, cleaner reference clip (15–25 s, no music) |
| `ffmpeg not found` | `sudo apt install ffmpeg` |
| CUDA out of memory | Set `CHATTERBOX_DEVICE=cpu` or reduce `CHATTERBOX_REF_CLIPS` |
| SadTalker model errors | Run `python sadtalker_setup.py verify` and re-download if needed |

---

## Ethical Use

This tool is intended for:
- Personal study of a pastor's teachings.
- Accessibility (e.g., hearing-impaired users reading sermon transcripts).
- Digital preservation of a pastor's ministry (with permission).

**Always obtain consent before cloning someone's voice.**
**Never use this system to impersonate, deceive, or mislead.**

---

## License

This project is provided for educational and personal use.
SadTalker and Chatterbox TTS are subject to their own respective licenses.
