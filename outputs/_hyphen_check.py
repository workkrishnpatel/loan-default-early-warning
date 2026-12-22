#!/usr/bin/env python3
"""Check README and notebook markdown for hyphen characters."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prose_segments(text: str) -> list[str]:
    parts = re.split(r"(```.*?```)", text, flags=re.S)
    return [p for p in parts if not p.startswith("```")]


def find_hyphens(label: str, text: str) -> list[str]:
    hits = []
    for seg in prose_segments(text):
        for m in re.finditer(r"-", seg):
            start = max(0, m.start() - 40)
            end = min(len(seg), m.end() + 40)
            hits.append(f"{label}: ...{seg[start:end]!r}...")
    return hits


def notebook_markdown(path: Path) -> str:
    nb = json.loads(path.read_text(encoding="utf-8"))
    chunks = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "markdown":
            src = cell.get("source", [])
            if isinstance(src, list):
                chunks.append("".join(src))
            else:
                chunks.append(str(src))
    return "\n".join(chunks)


def main() -> None:
    hits = []
    hits.extend(find_hyphens("README.md", (ROOT / "README.md").read_text(encoding="utf-8")))
    for nb in sorted((ROOT / "notebooks").glob("*.ipynb")):
        hits.extend(find_hyphens(nb.name, notebook_markdown(nb)))
    print(f"TOTAL_HITS={len(hits)}")
    for h in hits:
        print(h)


if __name__ == "__main__":
    main()
