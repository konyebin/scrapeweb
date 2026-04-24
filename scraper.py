#!/usr/bin/env python3
"""
Local Recursive Web Scraper
----------------------------
Scrapes a website and recursively follows all links found on each page
(same domain only by default). Saves all results to a single timestamped
JSON file plus a crawl summary.

Usage:
    python scraper.py
    python scraper.py --url https://example.com
    python scraper.py --url https://example.com --depth 3 --max-pages 50
    python scraper.py --url https://example.com --all-domains   # follow external links too
"""

import argparse
import json
import os
import re
import sys
import time
from collections import deque
from datetime import datetime
from urllib.parse import urljoin, urlparse

try:
    import requests
    from bs4 import BeautifulSoup
except ImportError:
    print("\n[!] Missing dependencies. Run:\n")
    print("    pip install requests beautifulsoup4\n")
    sys.exit(1)


# ─── Helpers ─────────────────────────────────────────────────────────────────

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

# File extensions to skip (not HTML pages)
SKIP_EXTENSIONS = {
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp",
    ".mp4", ".mp3", ".zip", ".tar", ".gz", ".exe", ".dmg",
    ".css", ".js", ".xml", ".ico", ".woff", ".woff2", ".ttf",
}


def fetch(url: str, timeout: int = 15) -> requests.Response | None:
    """Fetch a URL. Returns None on non-HTML or error.

    Uses stream=True so that requests never decodes intermediate redirect
    response bodies — the exact place where UnicodeDecodeError was thrown
    when a redirect page contained non-UTF-8 characters (e.g. 0xe9 / é).
    We read the final response body ourselves via response.content (bytes)
    and hand raw bytes to BeautifulSoup for charset-aware parsing.
    """
    try:
        response = requests.get(
            url,
            headers=HEADERS,
            timeout=timeout,
            allow_redirects=True,
            stream=True,          # ← prevents decoding redirect bodies
        )
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "")
        if "text/html" not in content_type:
            response.close()
            return None

        # Force-read the body into bytes now that we've confirmed it's HTML.
        # We never call response.text — BeautifulSoup gets raw bytes and
        # detects the charset from <meta charset> / <?xml encoding?> itself.
        _ = response.content  # triggers download; stored in response._content
        return response

    except (requests.exceptions.RequestException, UnicodeDecodeError):
        # UnicodeDecodeError can still bubble up from urllib3 on some servers;
        # treat it as a skippable page rather than a crash.
        return None


def clean(text: str) -> str:
    """Strip extra whitespace from a string."""
    return re.sub(r"\s+", " ", text).strip()


def normalize_url(url: str) -> str:
    """Remove fragments and trailing slashes for deduplication."""
    parsed = urlparse(url)
    clean_url = parsed._replace(fragment="").geturl()
    return clean_url.rstrip("/")


def is_same_domain(url: str, base_domain: str) -> bool:
    """Check if a URL belongs to the same domain (including subdomains)."""
    host = urlparse(url).netloc.lower()
    return host == base_domain or host.endswith("." + base_domain)


def should_skip(url: str) -> bool:
    """Return True if the URL points to a non-HTML resource."""
    path = urlparse(url).path.lower()
    _, ext = os.path.splitext(path)
    return ext in SKIP_EXTENSIONS


# ─── Extraction ───────────────────────────────────────────────────────────────

# Tags whose text content we never want in the visible output
_NOISE_TAGS = {"script", "style", "noscript", "head", "meta", "link",
               "input", "button", "select", "option", "textarea",
               "nav", "footer", "header", "aside"}

# Block-level tags that act as logical text containers on modern sites
_CONTENT_TAGS = {"p", "div", "article", "section", "main", "aside",
                 "blockquote", "figcaption", "dd", "dt", "summary",
                 "td", "th", "li", "span"}


def _visible_text(soup: BeautifulSoup) -> str:
    """Return all visible human-readable text from the page as one string."""
    for tag in soup(list(_NOISE_TAGS)):
        tag.decompose()
    return clean(soup.get_text(separator=" "))


def _extract_text_blocks(soup: BeautifulSoup, min_len: int = 30) -> list[str]:
    """
    Extract meaningful text blocks from any content-bearing tag.
    Deduplicates so that parent-div text doesn't repeat child-p text.
    """
    seen: set[str] = set()
    blocks: list[str] = []
    for tag in soup.find_all(_CONTENT_TAGS):
        # Only look at the tag's *direct* text, not all descendants,
        # to avoid duplicating text already captured from child tags.
        direct = clean("".join(
            str(child) if isinstance(child, str) else ""
            for child in tag.children
        ))
        if not direct:
            # Fall back to full tag text when there are no direct text nodes
            direct = clean(tag.get_text(separator=" "))
        if len(direct) >= min_len and direct not in seen:
            seen.add(direct)
            blocks.append(direct)
    return blocks


def extract_data(url: str, soup: BeautifulSoup) -> dict:
    parsed = urlparse(url)
    base = f"{parsed.scheme}://{parsed.netloc}"

    # ── Work on a copy so decompose() calls don't affect link/image extraction
    soup_clean = BeautifulSoup(str(soup), "html.parser")

    # ── Title ─────────────────────────────────────────────────────────────────
    title = clean(soup.title.get_text()) if soup.title else "N/A"

    # ── Canonical URL ─────────────────────────────────────────────────────────
    canonical = ""
    canon_tag = soup.find("link", rel=lambda r: r and "canonical" in r)
    if canon_tag:
        canonical = canon_tag.get("href", "")

    # ── All <meta> tags ───────────────────────────────────────────────────────
    meta: dict[str, str] = {}
    for m in soup.find_all("meta"):
        key = m.get("name") or m.get("property") or m.get("http-equiv", "")
        val = m.get("content", "")
        if key and val:
            meta[key.lower()] = clean(val)

    # Commonly used meta shortcuts
    meta_desc     = meta.get("description", "")
    meta_keywords = meta.get("keywords", "")
    og_title      = meta.get("og:title", "")
    og_desc       = meta.get("og:description", "")
    og_image      = meta.get("og:image", "")
    og_type       = meta.get("og:type", "")
    twitter_title = meta.get("twitter:title", "")
    twitter_desc  = meta.get("twitter:description", "")

    # ── Headings ──────────────────────────────────────────────────────────────
    headings: dict[str, list[str]] = {}
    for level in range(1, 7):
        tags = soup.find_all(f"h{level}")
        if tags:
            headings[f"h{level}"] = [
                clean(h.get_text()) for h in tags if h.get_text(strip=True)
            ]

    # ── Text blocks (paragraphs + content from any block element) ─────────────
    text_blocks = _extract_text_blocks(soup_clean, min_len=30)

    # ── Lists ─────────────────────────────────────────────────────────────────
    lists: list[dict] = []
    for lst in soup.find_all(["ul", "ol"]):
        items = [clean(li.get_text()) for li in lst.find_all("li") if li.get_text(strip=True)]
        if items:
            lists.append({
                "type": lst.name,           # "ul" or "ol"
                "items": items,
            })

    # ── Blockquotes ───────────────────────────────────────────────────────────
    blockquotes = [
        clean(bq.get_text())
        for bq in soup.find_all("blockquote")
        if bq.get_text(strip=True)
    ]

    # ── Code blocks ───────────────────────────────────────────────────────────
    code_blocks = [
        clean(pre.get_text())
        for pre in soup.find_all(["pre", "code"])
        if len(pre.get_text(strip=True)) > 10
    ]

    # ── Links ─────────────────────────────────────────────────────────────────
    links: list[dict] = []
    seen_hrefs: set[str] = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:", "data:")):
            continue
        full = normalize_url(urljoin(base, href))
        if full not in seen_hrefs:
            seen_hrefs.add(full)
            links.append({"text": clean(a.get_text()) or "[no text]", "url": full})

    # ── Images ────────────────────────────────────────────────────────────────
    images: list[dict] = []
    for img in soup.find_all("img"):
        src = (img.get("src") or img.get("data-src") or "").strip()
        if not src:
            continue
        images.append({
            "src": urljoin(base, src),
            "alt": clean(img.get("alt", "")),
            "title": clean(img.get("title", "")),
        })

    # ── Tables ────────────────────────────────────────────────────────────────
    tables: list[list] = []
    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [clean(td.get_text()) for td in tr.find_all(["td", "th"])]
            if any(cells):
                rows.append(cells)
        if rows:
            tables.append(rows)

    # ── Full visible text (last resort / full-text search) ────────────────────
    full_text = _visible_text(soup_clean)

    return {
        "url": url,
        "scraped_at": datetime.now().isoformat(),
        # Identity
        "title": title,
        "canonical_url": canonical,
        # Meta
        "meta": {
            "description":     meta_desc,
            "keywords":        meta_keywords,
            "all":             meta,
        },
        # Open Graph / Social
        "open_graph": {
            "title":   og_title,
            "description": og_desc,
            "image":   og_image,
            "type":    og_type,
        },
        "twitter_card": {
            "title":       twitter_title,
            "description": twitter_desc,
        },
        # Content
        "headings":    headings,
        "text_blocks": text_blocks,      # all meaningful text from any element
        "lists":       lists,
        "blockquotes": blockquotes,
        "code_blocks": code_blocks,
        # Media & navigation
        "links":       links,
        "images":      images,
        "tables":      tables,
        # Raw full text (all visible text concatenated)
        "full_text":   full_text,
    }


# ─── Recursive Crawler ────────────────────────────────────────────────────────

def crawl(
    start_url: str,
    max_depth: int = 2,
    max_pages: int = 100,
    same_domain_only: bool = True,
    delay: float = 0.5,
) -> list[dict]:
    """
    BFS crawler. Visits pages up to `max_depth` levels deep.

    Returns a list of extracted page data dicts.
    """
    base_domain = urlparse(start_url).netloc.lower()
    visited = set()
    results = []

    # Queue entries: (url, depth)
    queue = deque([(normalize_url(start_url), 0)])

    print(f"\n[*] Starting crawl from: {start_url}")
    print(f"    Max depth  : {max_depth}")
    print(f"    Max pages  : {max_pages}")
    print(f"    Same domain: {same_domain_only}")
    print(f"    Delay      : {delay}s between requests\n")

    while queue and len(results) < max_pages:
        url, depth = queue.popleft()

        if url in visited:
            continue
        if should_skip(url):
            continue
        if same_domain_only and not is_same_domain(url, base_domain):
            continue

        visited.add(url)

        # Progress indicator
        bar = "  " + ("  " * depth) + f"[depth {depth}]"
        print(f"{bar} Scraping ({len(results)+1}/{max_pages}): {url}")

        response = fetch(url)
        if response is None:
            print(f"{bar} [skip] Could not fetch or not HTML: {url}")
            continue

        # Pass raw bytes so BeautifulSoup can detect encoding from
        # <meta charset> or <?xml encoding?> declarations itself.
        soup = BeautifulSoup(response.content, "html.parser")
        data = extract_data(url, soup)
        results.append(data)

        # Enqueue child links if we haven't hit max depth
        if depth < max_depth:
            for link in data["links"]:
                child_url = link["url"]
                if child_url not in visited and not should_skip(child_url):
                    if not same_domain_only or is_same_domain(child_url, base_domain):
                        queue.append((child_url, depth + 1))

        # Polite delay
        if delay > 0:
            time.sleep(delay)

    skipped = len(visited) - len(results)
    print(f"\n[✓] Crawl complete — {len(results)} pages scraped, {skipped} skipped/failed")
    return results


# ─── Save & Report ────────────────────────────────────────────────────────────

def save_results(pages: list[dict], start_url: str, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    slug = re.sub(r"[^\w]", "_", urlparse(start_url).netloc)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(output_dir, f"{slug}_{timestamp}_crawl.json")

    output = {
        "start_url": start_url,
        "crawled_at": datetime.now().isoformat(),
        "total_pages": len(pages),
        "pages": pages,
    }

    with open(filename, "w", encoding="utf-8", errors="replace") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    return filename


def print_final_summary(pages: list[dict], filename: str) -> None:
    total_links       = sum(len(p["links"])       for p in pages)
    total_images      = sum(len(p["images"])      for p in pages)
    total_text_blocks = sum(len(p["text_blocks"]) for p in pages)
    total_tables      = sum(len(p["tables"])      for p in pages)
    total_lists       = sum(len(p["lists"])       for p in pages)
    total_headings    = sum(sum(len(v) for v in p["headings"].values()) for p in pages)
    total_code        = sum(len(p["code_blocks"]) for p in pages)

    print("\n" + "=" * 60)
    print("  CRAWL SUMMARY")
    print("=" * 60)
    print(f"  Pages scraped   : {len(pages)}")
    print(f"  Total headings  : {total_headings}")
    print(f"  Total text blocks: {total_text_blocks}")
    print(f"  Total lists     : {total_lists}")
    print(f"  Total code blocks: {total_code}")
    print(f"  Total links     : {total_links}")
    print(f"  Total images    : {total_images}")
    print(f"  Total tables    : {total_tables}")
    print("=" * 60)
    print(f"\n  Pages crawled:")
    for i, p in enumerate(pages, 1):
        blocks = len(p["text_blocks"])
        print(f"    {i:>3}. {p['title'][:40]:<40}  {blocks:>4} text blocks  {p['url']}")
    print(f"\n[✓] Full data saved to: {filename}\n")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Recursive local web scraper")
    parser.add_argument("--url",         type=str,   default="",      help="Starting URL to scrape")
    parser.add_argument("--depth",       type=int,   default=2,        help="Max crawl depth (default: 2)")
    parser.add_argument("--max-pages",   type=int,   default=100,      help="Max pages to scrape (default: 100)")
    parser.add_argument("--delay",       type=float, default=0.5,      help="Delay in seconds between requests (default: 0.5)")
    parser.add_argument("--output",      type=str,   default="output", help="Output directory (default: ./output)")
    parser.add_argument("--all-domains", action="store_true",          help="Follow links to external domains too")
    args = parser.parse_args()

    # Get URL
    url = args.url.strip()
    if not url:
        url = input("\nEnter URL to scrape: ").strip()
    if not url:
        print("[!] No URL provided. Exiting.")
        sys.exit(1)
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    # Crawl
    pages = crawl(
        start_url=url,
        max_depth=args.depth,
        max_pages=args.max_pages,
        same_domain_only=not args.all_domains,
        delay=args.delay,
    )

    if not pages:
        print("[!] No pages were successfully scraped.")
        sys.exit(1)

    # Save
    output_file = save_results(pages, start_url=url, output_dir=args.output)

    # Final report
    print_final_summary(pages, output_file)


if __name__ == "__main__":
    main()
