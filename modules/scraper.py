"""
modules/scraper.py
──────────────────
Scrapes a pastor's website and returns a list of audio sermon URLs.

Strategy:
  1. Cloudup file-hosting links  (cloudup.com/files/*/download → resolve to .mp3)
  2. Direct .mp3/.m4a/<audio> tags
  3. RSS / Podcast feeds
  4. Paginated crawl  (WordPress /page/N/ style)
  5. Selenium fallback for JS-heavy pages

Returns: [{"title": "...", "url": "...", "page_url": "..."}, ...]
"""

import re
import time
import logging
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

import config

logger = logging.getLogger(__name__)

AUDIO_EXTS  = (".mp3", ".m4a", ".wav", ".ogg", ".flac", ".aac", ".opus")
AUDIO_MIMES = ("audio/", "application/ogg")
HEADERS     = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


# ── helpers ───────────────────────────────────────────────────────────────────

def _is_audio_url(url: str) -> bool:
    path = urlparse(url).path.lower().split("?")[0]
    return any(path.endswith(ext) for ext in AUDIO_EXTS)


def _is_cloudup_download(url: str) -> bool:
    """Match https://cloudup.com/files/{ID}/download links."""
    parsed = urlparse(url)
    return parsed.netloc in ("cloudup.com", "cldup.com") and "/files/" in parsed.path


def _resolve_cloudup(cloudup_url: str) -> str | None:
    """
    Follow the Cloudup redirect to get the real audio URL.
    e.g. https://cloudup.com/files/iJnVmZT50Xy/download
         → https://cldup.com/Cs1PtY2F15.mp3
    """
    try:
        for method in (requests.head, requests.get):
            resp = method(
                cloudup_url,
                headers=HEADERS,
                timeout=15,
                allow_redirects=True,
                stream=True,
            )
            final_url = resp.url
            clean = final_url.split("?")[0]
            if _is_audio_url(clean):
                return clean
            ct = resp.headers.get("content-type", "")
            if "audio" in ct:
                return final_url
        return None
    except Exception as exc:
        logger.warning(f"  Could not resolve Cloudup URL {cloudup_url}: {exc}")
        return None


def _get_soup(url: str, use_selenium: bool = False) -> BeautifulSoup:
    if use_selenium:
        return _selenium_soup(url)
    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "html.parser")


def _selenium_soup(url: str) -> BeautifulSoup:
    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
        from selenium.webdriver.chrome.service import Service
        from webdriver_manager.chrome import ChromeDriverManager

        opts = Options()
        opts.add_argument("--headless=new")
        opts.add_argument("--no-sandbox")
        opts.add_argument("--disable-dev-shm-usage")
        opts.add_argument(f"user-agent={HEADERS['User-Agent']}")

        driver = webdriver.Chrome(
            service=Service(ChromeDriverManager().install()), options=opts
        )
        driver.get(url)
        time.sleep(3)
        html = driver.page_source
        driver.quit()
        return BeautifulSoup(html, "html.parser")
    except ImportError:
        raise ImportError(
            "Selenium is required for JS-heavy sites. "
            "Run: pip install selenium webdriver-manager"
        )


def _nearest_heading(tag, soup: BeautifulSoup) -> str:
    """Walk up the DOM to find the nearest heading text above a tag."""
    for parent in tag.parents:
        heading = parent.find(["h1", "h2", "h3", "h4"])
        if heading:
            return heading.get_text(strip=True)
    return ""


def _extract_from_soup(soup: BeautifulSoup, base_url: str) -> list[dict]:
    """
    Extract sermon entries from a single page.
    Handles Cloudup links, direct audio hrefs, <audio> tags, inline JS URLs.
    Resolves Cloudup links to real .mp3 URLs.
    """
    found_cloudup: list[dict] = []
    found_direct:  list[dict] = []

    # 1. Cloudup download links
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if not href.startswith("http"):
            href = urljoin(base_url, href)
        if _is_cloudup_download(href):
            title = _nearest_heading(a, soup) or a.get_text(strip=True) or ""
            found_cloudup.append({"title": title, "cloudup": href, "page_url": base_url})

    # 2. Direct audio <a href> links
    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"])
        if _is_audio_url(href):
            title = a.get_text(strip=True) or a.get("title") or ""
            found_direct.append({"title": title, "url": href, "page_url": base_url})

    # 3. <audio> / <source> tags
    for tag in soup.find_all(["audio", "source"]):
        src = tag.get("src") or tag.get("data-src") or ""
        if src:
            full = urljoin(base_url, src)
            if _is_audio_url(full) or any(m in tag.get("type", "") for m in AUDIO_MIMES):
                title = tag.get("title") or tag.get("data-title") or ""
                found_direct.append({"title": title, "url": full, "page_url": base_url})

    # 4. Inline HTML / JS audio URLs
    for m in re.finditer(
        r'https?://[^\s\'"<>]+\.(?:mp3|m4a|ogg|wav|flac|aac|opus)(?:\?[^\s\'"<>]*)?',
        str(soup),
    ):
        url = m.group(0).rstrip("\\,;)")
        found_direct.append({"title": "", "url": url, "page_url": base_url})

    # Resolve Cloudup → real audio URLs
    resolved: list[dict] = []
    for item in found_cloudup:
        audio_url = _resolve_cloudup(item["cloudup"])
        if audio_url:
            resolved.append({"title": item["title"], "url": audio_url, "page_url": item["page_url"]})
            logger.info(f"    + {item['title'] or 'sermon'}  →  {audio_url}")
        else:
            logger.warning(f"    ✗ Could not resolve: {item['cloudup']}")

    all_items = resolved + found_direct

    # Deduplicate by URL
    seen: set[str] = set()
    unique = []
    for item in all_items:
        if item["url"] not in seen:
            seen.add(item["url"])
            unique.append(item)
    return unique


def _get_pagination_urls(soup: BeautifulSoup, base_url: str) -> list[str]:
    """
    Detect WordPress /page/N/ pagination and return all page URLs.
    """
    base_domain = urlparse(base_url).netloc
    base_root   = base_url.rstrip("/")
    max_page    = 1

    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"])
        m = re.search(r"/page/(\d+)/?", href)
        if m and urlparse(href).netloc == base_domain:
            max_page = max(max_page, int(m.group(1)))

    pages = []
    for n in range(2, max_page + 1):
        pages.append(f"{base_root}/page/{n}/")
    return pages


def _find_rss_feeds(soup: BeautifulSoup, base_url: str) -> list[str]:
    feeds = []
    for link in soup.find_all("link", type=True):
        t = link.get("type", "")
        if "rss" in t or "atom" in t or "podcast" in t:
            href = link.get("href", "")
            if href:
                feeds.append(urljoin(base_url, href))
    return list(set(feeds))


def _scrape_rss_feed(feed_url: str) -> list[dict]:
    try:
        import feedparser
    except ImportError:
        return []
    feed = feedparser.parse(feed_url)
    sermons = []
    for entry in feed.entries:
        title = entry.get("title", "")
        for enc in entry.get("enclosures", []):
            url = enc.get("url", "")
            if url and _is_audio_url(url):
                sermons.append({"title": title, "url": url, "page_url": feed_url})
                break
    return sermons


# ── public API ────────────────────────────────────────────────────────────────

def scrape_sermons(
    url: str = None,
    max_results: int = None,
    use_selenium: bool = False,
) -> list[dict]:
    """
    Main entry point.
    Returns [{"title", "url", "page_url"}, ...] capped at max_results.
    """
    url         = url or config.PASTOR_WEBSITE_URL
    max_results = max_results or config.MAX_SERMONS or 9999

    logger.info(f"Scraping: {url}")
    soup    = _get_soup(url, use_selenium=use_selenium)
    sermons: list[dict] = []

    # RSS feeds (usually empty enclosures for this site type)
    for feed in _find_rss_feeds(soup, url):
        sermons += _scrape_rss_feed(feed)

    # Page 1
    logger.info("  Scanning page 1 …")
    sermons += _extract_from_soup(soup, url)

    # Paginated pages
    pages = _get_pagination_urls(soup, url)
    logger.info(f"  Found {len(pages)} additional page(s)")
    for page_url in pages:
        if len(sermons) >= max_results:
            break
        logger.info(f"  Scanning {page_url} …")
        try:
            pg_soup = _get_soup(page_url, use_selenium=use_selenium)
            sermons += _extract_from_soup(pg_soup, page_url)
        except Exception as exc:
            logger.warning(f"  Could not load {page_url}: {exc}")

    # Final dedup & cap
    seen: set[str] = set()
    unique = []
    for s in sermons:
        if s["url"] not in seen:
            seen.add(s["url"])
            unique.append(s)

    result = unique[:max_results]
    logger.info(f"Total audio sermons found: {len(result)}")
    return result
