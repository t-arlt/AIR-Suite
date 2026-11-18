"""AIR Suite v2.0.2 documentation, imprint and searchable parameters."""

from __future__ import annotations

import json
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from air_trainer.config.manager import iter_leaf_values
from air_trainer.config.defaults import default_configuration


class DocumentParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links = []
        self.ids = set()

    def handle_starttag(self, tag: str, attributes: object) -> None:
        attrs = dict(attributes)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        for key in ("href", "src"):
            if key in attrs:
                self.links.append(attrs[key])


def main() -> None:
    docs = ROOT / "docs"
    config = json.loads((ROOT / "config/trainer_parameters.json")
                        .read_text(encoding="utf-8"))
    # Private controller snapshots are not editable user-facing parameters.
    expected = {
        ".".join(path) for path, _value in iter_leaf_values(config)
        if path and not path[0].startswith("_")
    }
    index = (docs / "parameter_index.js").read_text(encoding="utf-8")
    entries = json.loads(index.split("=", 1)[1].strip().rstrip(";"))
    assert len(entries) == len(expected), (len(entries), len(expected))
    assert {item["path"] for item in entries} == expected
    version = next(i for i in entries if i["path"] == "application.version")
    assert version["default"] == config["application"]["version"]
    html_files = list(docs.rglob("*.html"))
    assert len(html_files) >= 35
    parser_cache = {}
    for page in html_files:
        contents = page.read_text(encoding="utf-8")
        assert 'lang="en"' in contents, page
        assert "Earlier AIR Trainer stages" not in contents, page
        assert 'imprint.html' in contents or page.name == 'imprint.html', page
        parser = DocumentParser()
        parser.feed(contents)
        parser_cache[page.resolve()] = parser
    missing = []
    for page, parser in parser_cache.items():
        for link in parser.links:
            parsed = urlparse(link)
            if parsed.scheme or link.startswith(("#", "mailto:")):
                continue
            file = (page.parent / unquote(parsed.path)).resolve()
            if file.suffix.lower() in {
                ".png", ".jpg", ".jpeg", ".svg", ".ico", ".webp",
            }:
                continue  # Image placeholders deliberately retained.
            if not file.is_file():
                missing.append((page.relative_to(docs), link))
            elif parsed.fragment and file.suffix == ".html":
                if unquote(parsed.fragment) not in parser_cache[file].ids:
                    missing.append((page.relative_to(docs), link + " (anchor)"))
    for entry in entries:
        link = entry["href"]
        file, _sep, anchor = link.partition("#")
        target = (docs / file).resolve()
        if not target.exists() or (anchor and anchor not in parser_cache[target].ids):
            missing.append(("PARAMETER_INDEX", link))
    assert not missing, missing[:20]
    imprint = (docs / "imprint.html").read_text(encoding="utf-8")
    for text in (
        "Tobias Arlt", "Hahn-Meitner-Platz 1", "14109 Berlin",
        "https://github.com/t-arlt/AIR-Suite", "Apache License 2.0",
        "CC BY 4.0", "10.1038/s41467-019-13943-3",
        "not</em> an AIR Suite methods", "How to cite AIR Suite",
    ):
        assert text in imprint, text
    docs_js = (docs / "docs.js").read_text(encoding="utf-8")
    assert "AIR_PARAMETERS" in docs_js
    assert "data-table-filter" in docs_js
    assert "default:" in docs_js
    assert "item.range" in docs_js
    for page_name in ("training_modes", "resume", "inference"):
        contents = (docs / "how_to" / (page_name + ".html")).read_text(
            encoding="utf-8")
        assert "batch" in contents.lower(), page_name
    print("AIR Suite 2.0.2 documentation test passed:",
          len(entries), "indexed parameters;", len(html_files), "HTML pages.")


if __name__ == "__main__":
    main()
