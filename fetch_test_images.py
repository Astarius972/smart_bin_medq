#!/usr/bin/env python3
"""Download a few test photos (paper, plastic, metal, food waste) into test_images/.

Uses the lead photo of Wikipedia articles (via the Wikipedia API). Tries several
articles per category and keeps the first ones that download as real photos.
"""

from __future__ import annotations

import io
import json
import ssl
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

OUT = Path("test_images")
PER_CATEGORY = 2
HEADERS = {"User-Agent": "waste-classifier-test/1.0 (student project)"}

CANDIDATES = {
    "paper": ["Cardboard box", "Corrugated fiberboard", "Paper bag", "Newspaper", "Paper recycling"],
    "plastic": ["Plastic bottle", "Polyethylene terephthalate", "Plastic bag", "Plastic container"],
    "metal": ["Aluminum can", "Beverage can", "Tin can", "Steel and tin cans"],
    "food": ["Banana peel", "Food waste", "Apple core", "Compost"],
}


def _ssl_context() -> ssl.SSLContext:
    # python.org builds on macOS often have no CA certificates installed.
    # Use the macOS Keychain via truststore (installed with transformers) or certifi if available.
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        pass
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


SSL_CTX = _ssl_context()


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30, context=SSL_CTX) as r:
        return r.read()


def lead_image_url(title: str) -> str | None:
    q = urllib.parse.urlencode({
        "action": "query", "titles": title, "prop": "pageimages",
        "pithumbsize": 640, "format": "json", "redirects": 1,
    })
    data = json.loads(get(f"https://en.wikipedia.org/w/api.php?{q}"))
    for page in data.get("query", {}).get("pages", {}).values():
        src = page.get("thumbnail", {}).get("source")
        if src and ".svg" not in src.lower():  # skip drawings/diagrams
            return src
    return None


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for cat, titles in CANDIDATES.items():
        saved = 0
        for title in titles:
            if saved >= PER_CATEGORY:
                break
            try:
                url = lead_image_url(title)
                if not url:
                    print(f"  [{cat}] {title}: no photo, skipping")
                    continue
                img = Image.open(io.BytesIO(get(url))).convert("RGB")
                name = f"{cat}_{title.lower().replace(' ', '_')}.jpg"
                img.save(OUT / name, quality=92)
                saved += 1
                print(f"  [{cat}] saved {name}  <- {url}")
            except Exception as e:
                print(f"  [{cat}] {title}: failed ({e.__class__.__name__}: {e})")
        print(f"{cat}: {saved} image(s)")


if __name__ == "__main__":
    main()
