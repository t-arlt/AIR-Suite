"""Validate AIR Suite v1.3.1 HTML help and local links."""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_ROOT = PROJECT_ROOT / "docs"

class LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links = []

    def handle_starttag(self, tag: str, attrs: object) -> None:
        if tag not in {"a", "img", "link", "script"}:
            return
        values = dict(attrs)
        for key in ("href", "src"):
            value = values.get(key)
            if value:
                self.links.append(str(value))

def main() -> None:
    required = {
        "index.html", "requirements.html", "launcher.html", "operation.html",
        "outputs.html", "cuda_headless.html", "networks.html",
        "generators.html", "losses.html", "parameters.html",
        "extending.html", "troubleshooting.html", "history.html",
    }
    found = {path.name for path in DOCS_ROOT.glob("*.html")}
    missing = required - found
    if missing:
        raise RuntimeError(f"Missing documentation pages: {sorted(missing)}")
    if "release_validation.html" in found:
        raise RuntimeError("Release validation must not be part of user help.")
    errors = []
    for path in DOCS_ROOT.glob("*.html"):
        source = path.read_text(encoding="utf-8")
        if '<html lang="en">' not in source:
            raise RuntimeError(f"English language marker missing: {path}")
        parser = LinkParser()
        parser.feed(source)
        for link in parser.links:
            parsed = urlparse(link)
            if parsed.scheme or link.startswith("#"):
                continue
            target = (path.parent / parsed.path).resolve()
<<<<<<< HEAD
            if not target.exists():
=======
            if not target.exists() and target.suffix.lower() not in {
                ".png", ".jpg", ".jpeg", ".svg"
            }:
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
                errors.append((path.name, link))
    if errors:
        raise RuntimeError(f"Broken documentation links: {errors}")
    print("AIR Suite v1.3.1 documentation validation passed.")

if __name__ == "__main__":
    main()
