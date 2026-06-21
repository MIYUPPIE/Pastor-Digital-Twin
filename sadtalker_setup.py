"""
sadtalker_setup.py — SadTalker setup & inference runner
Usage:
    python sadtalker_setup.py setup              # clone + install + download models
    python sadtalker_setup.py verify             # check all models are present
    python sadtalker_setup.py ui                 # launch Gradio web UI
    python sadtalker_setup.py run --image portrait.jpg --audio speech.wav
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
SADTALKER_DIR = Path(__file__).parent / "SadTalker"
CKPT_DIR      = SADTALKER_DIR / "checkpoints"
GFPGAN_DIR    = SADTALKER_DIR / "gfpgan" / "weights"
VENV_DIR      = SADTALKER_DIR / ".venv"   # dedicated venv — never touches pastor's venv

CKPT_BASE = "https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc"

SADTALKER_FILES = [
    "mapping_00109-model.pth.tar",
    "mapping_00229-model.pth.tar",
    "SadTalker_V0.0.2_256.safetensors",
    "SadTalker_V0.0.2_512.safetensors",
]

GFPGAN_FILES = [
    ("https://github.com/xinntao/facexlib/releases/download/v0.1.0/alignment_WFLW_4HG.pth",
     "alignment_WFLW_4HG.pth"),
    ("https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth",
     "detection_Resnet50_Final.pth"),
    ("https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
     "GFPGANv1.4.pth"),
    ("https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth",
     "parsing_parsenet.pth"),
]

# SadTalker pins versions that predate Python 3.12/3.13.
# These overrides replace the pinned constraint with a >=version that builds cleanly.
VERSION_OVERRIDES = {
    "numpy":           "numpy>=1.26",
    "scipy":           "scipy>=1.11",
    "scikit-image":    "scikit-image>=0.21",
    "joblib":          "joblib>=1.3",
    "numba":           "numba>=0.59",
    "librosa":         "librosa>=0.10",
    "resampy":         "resampy>=0.4",
    "imageio":         "imageio>=2.28",
    "imageio-ffmpeg":  "imageio-ffmpeg>=0.4.9",
    "face_alignment":  "face-alignment>=1.4",
    "basicsr":         "basicsr>=1.4.2",
    "kornia":          "kornia>=0.7",
}


# ── Python interpreter selection ──────────────────────────────────────────────

def _find_base_python() -> str:
    """
    SadTalker was tested on Python 3.8–3.11.
    Prefer a lower Python on the system for best lib compatibility.
    Falls back to the current interpreter if nothing else is found.
    """
    for candidate in ("python3.10", "python3.11", "python3.9", "python3.8", "python3"):
        found = shutil.which(candidate)
        if found:
            rc = subprocess.run([found, "--version"], capture_output=True).returncode
            if rc == 0:
                return found
    return sys.executable


def _venv_python() -> str:
    return str(VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))


def _venv_pip() -> str:
    return str(VENV_DIR / ("Scripts/pip.exe" if os.name == "nt" else "bin/pip"))


# ── Helpers ───────────────────────────────────────────────────────────────────

def run(cmd: str, cwd=None, check=True) -> int:
    """Run a shell command, streaming output to the terminal."""
    print(f"\n$ {cmd}\n")
    result = subprocess.run(cmd, shell=True, cwd=str(cwd or SADTALKER_DIR))
    if check and result.returncode != 0:
        print(f"ERROR: command exited with code {result.returncode}")
        sys.exit(result.returncode)
    return result.returncode


def download(url: str, dest: Path):
    """Download a file with wget -c (resumable). Skips if already complete."""
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"  ✅ Already exists — skipping {dest.name}")
        return
    print(f"  ⬇️  Downloading {dest.name} ...")
    dest.parent.mkdir(parents=True, exist_ok=True)
    rc = run(f'wget -c --show-progress -O "{dest}" "{url}"', check=False)
    if rc != 0 or not dest.exists() or dest.stat().st_size < 100_000:
        print(f"  ❌  FAILED to download {dest.name}")
    else:
        print(f"  ✅  Saved {dest.name} ({dest.stat().st_size // 1_000_000} MB)")


def _patch_requirements() -> Path:
    """
    Write a patched requirements file:
    - Replaces version pins that fail to build on Python 3.12+
    - Removes torch/torchvision/torchaudio (installed separately with the right CUDA tag)
    """
    src = SADTALKER_DIR / "requirements.txt"
    out = SADTALKER_DIR / "requirements_patched.txt"
    lines_out = []
    for raw in src.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            lines_out.append(raw)
            continue
        pkg_lower = line.split("==")[0].split(">=")[0].split("[")[0].lower().strip()
        if pkg_lower in ("torch", "torchvision", "torchaudio"):
            lines_out.append(f"# (installed separately) {raw}")
            continue
        override = VERSION_OVERRIDES.get(pkg_lower)
        if override:
            lines_out.append(f"# was: {raw}")
            lines_out.append(override)
            continue
        lines_out.append(raw)
    out.write_text("\n".join(lines_out))
    print(f"  ✅ Patched requirements written → {out.name}")
    return out


# ── Commands ──────────────────────────────────────────────────────────────────

def cmd_setup():
    """Clone repo, create dedicated venv, install deps, download model weights."""

    # 1. Clone
    if SADTALKER_DIR.exists():
        print(f"✅ Repo already cloned at {SADTALKER_DIR}")
    else:
        print("── Cloning SadTalker ──")
        run(f'git clone https://github.com/OpenTalker/SadTalker.git "{SADTALKER_DIR}"',
            cwd=SADTALKER_DIR.parent)

    # 2. Create a dedicated venv inside SadTalker/ — never touches the pastor venv
    if VENV_DIR.exists():
        print(f"\n✅ SadTalker venv already exists ({VENV_DIR})")
    else:
        base_py = _find_base_python()
        ver = subprocess.run([base_py, "--version"], capture_output=True, text=True).stdout.strip()
        print(f"\n── Creating SadTalker venv with {base_py}  ({ver}) ──")
        run(f'"{base_py}" -m venv "{VENV_DIR}"', cwd=SADTALKER_DIR.parent)

    py  = _venv_python()
    pip = _venv_pip()

    # 3. Upgrade pip + setuptools to versions that support Python 3.12+
    #    (setuptools>=68 ships pkg_resources compatible with Python 3.12/3.13)
    print("\n── Upgrading pip & setuptools ──")
    run(f'"{py}" -m pip install --upgrade "pip>=24" "setuptools>=68" wheel')

    # 4. Install PyTorch (CUDA variant auto-detected from host environment)
    print("\n── Installing PyTorch ──")
    try:
        import torch
        if torch.cuda.is_available():
            cuda_tag = "cu" + torch.version.cuda.replace(".", "")[:4]
            print(f"  GPU detected — installing torch with {cuda_tag}")
            run(f'"{pip}" install torch torchvision torchaudio '
                f'--index-url https://download.pytorch.org/whl/{cuda_tag}')
        else:
            print("  No GPU — installing CPU torch")
            run(f'"{pip}" install torch torchvision torchaudio')
    except ImportError:
        print("  torch not found in host env — installing CPU torch")
        run(f'"{pip}" install torch torchvision torchaudio')

    # 5. Patch & install SadTalker requirements
    print("\n── Patching SadTalker requirements for Python 3.12+ ──")
    req_patched = _patch_requirements()
    print("\n── Installing SadTalker dependencies ──")
    run(f'"{pip}" install -r "{req_patched}"')

    # 6. Download SadTalker checkpoints
    print("\n── Downloading SadTalker checkpoints ──")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for fname in SADTALKER_FILES:
        download(f"{CKPT_BASE}/{fname}", CKPT_DIR / fname)

    # 7. Download GFPGAN weights
    print("\n── Downloading GFPGAN weights ──")
    GFPGAN_DIR.mkdir(parents=True, exist_ok=True)
    for url, fname in GFPGAN_FILES:
        download(url, GFPGAN_DIR / fname)

    print()
    cmd_verify()
    print("\n✅ SadTalker setup complete!")
    print("   Run:  python sadtalker_setup.py ui")


def cmd_verify():
    """Check all required model files are present."""
    required = {
        CKPT_DIR / "mapping_00109-model.pth.tar"        : "Mapping net (109)",
        CKPT_DIR / "mapping_00229-model.pth.tar"        : "Mapping net (229)",
        CKPT_DIR / "SadTalker_V0.0.2_256.safetensors"  : "SadTalker 256px weights",
        CKPT_DIR / "SadTalker_V0.0.2_512.safetensors"  : "SadTalker 512px weights",
        GFPGAN_DIR / "alignment_WFLW_4HG.pth"          : "Face alignment",
        GFPGAN_DIR / "detection_Resnet50_Final.pth"     : "Face detection",
        GFPGAN_DIR / "GFPGANv1.4.pth"                  : "GFPGAN enhancer",
        GFPGAN_DIR / "parsing_parsenet.pth"             : "Face parsing",
    }
    all_ok = True
    header = f"{'Status':<4}  {'Description':<38}  {'Size':>7}"
    print(header)
    print("-" * len(header))
    for path, desc in required.items():
        if path.exists():
            mb = path.stat().st_size // 1_000_000
            print(f"  ✅  {desc:<38}  {mb:>4} MB")
        else:
            print(f"  ❌  {desc:<38}  MISSING")
            all_ok = False
    print()
    if all_ok:
        print("🎉 All checkpoints present — ready to generate!")
    else:
        print("⚠️  Run: python sadtalker_setup.py setup")
    return all_ok


def cmd_ui():
    """Launch the Gradio web UI using SadTalker's own venv."""
    _check_setup()
    print("🌐 Starting Gradio UI — open the URL shown below ...\n")
    run(f'"{_venv_python()}" app_sadtalker.py', cwd=SADTALKER_DIR)


def cmd_run(image: str, audio: str, output_dir: str, size: int, enhancer: str, still: bool):
    """Run inference from the command line."""
    _check_setup()

    image_path = Path(image).resolve()
    audio_path = Path(audio).resolve()
    out_path   = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    if not image_path.exists():
        print(f"❌ Image not found: {image_path}"); sys.exit(1)
    if not audio_path.exists():
        print(f"❌ Audio not found: {audio_path}"); sys.exit(1)

    still_flag = "--still" if still else ""
    run(
        f'"{_venv_python()}" inference.py'
        f' --driven_audio "{audio_path}"'
        f' --source_image "{image_path}"'
        f' --result_dir "{out_path}"'
        f' --size {size}'
        f' --enhancer {enhancer}'
        f' {still_flag}',
        cwd=SADTALKER_DIR,
    )

    videos = sorted(glob.glob(str(out_path / "**" / "*.mp4"), recursive=True))
    if videos:
        print(f"\n✅ Output video: {videos[-1]}")
    else:
        print("\n⚠️  No output video found — check the logs above.")


def _check_setup():
    if not SADTALKER_DIR.exists() or not VENV_DIR.exists():
        print("SadTalker not set up yet. Run:\n  python sadtalker_setup.py setup")
        sys.exit(1)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="SadTalker — Talking Face from a Single Image + Audio",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python sadtalker_setup.py setup\n"
            "  python sadtalker_setup.py verify\n"
            "  python sadtalker_setup.py ui\n"
            "  python sadtalker_setup.py run --image face.jpg --audio speech.wav\n"
        ),
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("setup",  help="Clone + create venv + install deps + download models")
    sub.add_parser("verify", help="Check all model checkpoints are present")
    sub.add_parser("ui",     help="Launch Gradio web UI")

    run_p = sub.add_parser("run", help="Generate a talking-face video from CLI")
    run_p.add_argument("--image",    required=True, help="Portrait image path (jpg/png)")
    run_p.add_argument("--audio",    required=True, help="Speech audio path (wav)")
    run_p.add_argument("--output",   default="results", help="Output directory (default: results)")
    run_p.add_argument("--size",     type=int, choices=[256, 512], default=256,
                       help="Face resolution: 256 or 512 (default: 256)")
    run_p.add_argument("--enhancer", default="gfpgan",
                       choices=["gfpgan", "RestoreFormer", "none"],
                       help="Face enhancer (default: gfpgan)")
    run_p.add_argument("--no-still", dest="still", action="store_false",
                       help="Disable still mode (more head movement)")
    run_p.set_defaults(still=True)

    args = parser.parse_args()

    if args.command == "setup":
        cmd_setup()
    elif args.command == "verify":
        cmd_verify()
    elif args.command == "ui":
        cmd_ui()
    elif args.command == "run":
        cmd_run(args.image, args.audio, args.output, args.size, args.enhancer, args.still)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
