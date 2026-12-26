"""Check PyPhi documentation URLs used by the public quick start and package."""

import re
import time
import urllib.error
import urllib.request
from pathlib import Path

SITE = "https://pyphi.readthedocs.io/"
LINK = re.compile(re.escape(SITE) + r"[\w./-]*")


def check(url):
    for attempt in range(3):
        try:
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "PyPhi-documentation-check (+https://github.com/wmayner/pyphi)"
                },
            )
            with urllib.request.urlopen(request, timeout=15) as page:
                if page.status == 200:
                    print(page.status, url)
                    return True
        except (OSError, urllib.error.URLError) as exc:
            print(url, exc)
            if attempt < 2:
                time.sleep(2**attempt)
    return False


def main():
    files = [
        Path("README.md"),
        *Path("pyphi").rglob("*.py"),
        *Path("pyphi").rglob("*.md"),
    ]
    urls = set()
    for path in files:
        urls.update(LINK.findall(path.read_text(encoding="utf-8")))
    missing = [url for url in sorted(urls) if not check(url)]
    if missing:
        raise SystemExit(f"Unreachable URLs: {missing}")


if __name__ == "__main__":
    main()
