"""Reject known German interface fragments in the English release."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".json", ".html", ".md", ".txt", ".bat", ".sh"}
EXCLUDED_NAMES = {"SHA256SUMS.txt"}
GERMAN_FRAGMENTS = (
    "Entrauscht",
    "Motion-korrigiert",
    "Einstellungen",
    "Auswählen",
    "Arbeitsordner",
    "Datensätze",
    "Vorschau",
    "Rauschentfernung",
    "Bewegungsartefakt",
    "Kontrolliert stoppen",
    "Training starten",
    "Standardwerte laden",
    "Schließen",
    "Speichern",
    "Abbrechen",
)


def main() -> None:
    """Scan text files that are shipped as part of the release."""
    matches = []
    for path in sorted(PROJECT_ROOT.rglob("*")):
        if not path.is_file() or path.name in EXCLUDED_NAMES:
            continue
        if path.resolve() == Path(__file__).resolve():
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        for fragment in GERMAN_FRAGMENTS:
            if fragment in source:
                matches.append(
                    f"{path.relative_to(PROJECT_ROOT)}: {fragment}"
                )
    if matches:
        raise RuntimeError(
            "German interface fragments remain:\n" + "\n".join(matches)
        )
    print("English interface scan passed.")


if __name__ == "__main__":
    main()
