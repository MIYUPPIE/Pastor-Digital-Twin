"""
modules/downloader.py
──────────────────────
Downloads sermon audio files to data/sermons/.
Re-uses files already on disk (skip-if-exists).
Returns the local Path of each downloaded file.
"""

import hashlib
import logging
import re
from pathlib import Path
from urllib.parse import urlparse

import requests
from tqdm import tqdm

import config

logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


def _safe_filename(title: str, url: str, ext: str) -> str:
    """Generate a safe filename from title + URL hash."""
    slug = re.sub(r"[^\w\-]+", "_", title.strip())[:60] if title.strip() else ""
    url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
    name = f"{slug}_{url_hash}" if slug else url_hash
    return f"{name}{ext}"


def download_sermon(sermon: dict, dest_dir: Path = None) -> Path | None:
    """
    Download a single sermon dict: {"title": ..., "url": ...}.
    Returns the local Path on success, None on failure.
    """
    dest_dir = dest_dir or config.SERMONS_DIR
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    url = sermon["url"]
    title = sermon.get("title", "")

    # Determine extension
    raw_ext = Path(urlparse(url).path).suffix.lower()
    ext = raw_ext if raw_ext in (".mp3", ".m4a", ".wav", ".ogg", ".flac", ".aac", ".opus") else ".mp3"

    filename = _safe_filename(title, url, ext)
    dest = dest_dir / filename

    if dest.exists():
        logger.info(f"  Already downloaded: {filename}")
        return dest

    logger.info(f"  Downloading: {title or url}")
    try:
        with requests.get(url, headers=HEADERS, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            with open(dest, "wb") as fh, tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                desc=filename[:40],
                leave=False,
            ) as bar:
                for chunk in resp.iter_content(chunk_size=8192):
                    fh.write(chunk)
                    bar.update(len(chunk))
        logger.info(f"  Saved → {dest}")
        return dest
    except Exception as exc:
        logger.error(f"  Failed to download {url}: {exc}")
        if dest.exists():
            dest.unlink()   # remove partial file
        return None


def download_all(sermons: list[dict], dest_dir: Path = None) -> list[Path]:
    """
    Download every sermon in the list.
    Returns list of successfully downloaded Paths.
    """
    results = []
    for i, s in enumerate(sermons, 1):
        logger.info(f"[{i}/{len(sermons)}] {s.get('title') or s['url']}")
        path = download_sermon(s, dest_dir)
        if path:
            results.append(path)
    logger.info(f"Downloaded {len(results)}/{len(sermons)} sermons")
    return results
