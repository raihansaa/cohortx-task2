"""Stage 2 — section parser & atomic criterion splitter.

Detects Inclusion / Exclusion sections and counts the atomic criteria in each
so the scaffolding emitter knows how many `Inclusion Criterion {i}` /
`Exclusion Criterion {j}` triples to produce.
"""
from __future__ import annotations
import re

_INC_RE = re.compile(r"(?i)\binclusion[\s_]*criteria\b[:\-\.]?")
_EXC_RE = re.compile(r"(?i)\bexclusion[\s_]*criteria\b[:\-\.]?")

# Bullet/number markers at line start
_BULLET_RE = re.compile(r"^\s*(?:\d+[\.\)]|[\-\*\u2022])\s+")


def _split_sections(text: str) -> tuple[str, str]:
    """Return (inclusion_text, exclusion_text). Either may be empty."""
    inc_m = _INC_RE.search(text)
    exc_m = _EXC_RE.search(text)
    inc, exc = "", ""
    if inc_m and exc_m:
        if inc_m.start() < exc_m.start():
            inc = text[inc_m.end():exc_m.start()]
            exc = text[exc_m.end():]
        else:
            exc = text[exc_m.end():inc_m.start()]
            inc = text[inc_m.end():]
    elif inc_m:
        inc = text[inc_m.end():]
    elif exc_m:
        exc = text[exc_m.end():]
    else:
        # No headers — treat the whole text as a single inclusion block.
        inc = text
    return inc, exc


def _atomic_items(block: str) -> list[str]:
    
    if not block.strip():
        return []
    lines = block.splitlines()
    items: list[list[str]] = []
    current: list[str] | None = None
    saw_bullet = False
    for ln in lines:
        if not ln.strip():
            continue
        # Top-level bullet = bullet marker with little/no leading indent
        leading = len(ln) - len(ln.lstrip())
        is_bullet = bool(_BULLET_RE.match(ln))
        if is_bullet and leading <= 3:
            saw_bullet = True
            current = [_BULLET_RE.sub("", ln).strip()]
            items.append(current)
        else:
            if current is None:
                current = [ln.strip()]
                items.append(current)
            else:
                current.append(ln.strip())
    if not saw_bullet and len(items) == 1 and len(items[0]) > 1:
        # No bullets at all — keep as one criterion (don't over-split prose).
        pass
    return [" ".join(x).strip() for x in items if any(p.strip() for p in x)]


def parse(text: str) -> dict:
    inc, exc = _split_sections(text)
    return {
        "inclusion": _atomic_items(inc),
        "exclusion": _atomic_items(exc),
    }


if __name__ == "__main__":
    import json, sys
    from pathlib import Path
    rows = [json.loads(l) for l in (Path(__file__).resolve().parents[1] / "artifacts/val.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in rows[:2]:
        p = parse(r["text"])
        print("inc:", len(p["inclusion"]), "exc:", len(p["exclusion"]))
        for x in p["inclusion"][:3]:
            print("  I:", x[:80])
