"""Build the seq2seq training dataset: criterion_text -> linearized triples.

For each training row we align gold (rel, obj) pairs to atomic criteria via
the "Inclusion/Exclusion Criterion N" subject convention (same logic as the
retrieval index). Output lines:
    {"input": "<criterion text>", "target": "rel1 ||| obj1 || rel2 ||| obj2"}
Separator ` || ` between triples, ` ||| ` between rel and obj. These tokens
don't appear in the gold text so we can parse the T5 output reliably.
"""
from __future__ import annotations
import json, re
from pathlib import Path
from .splitter import parse as split_sections

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
CRIT = re.compile(r"^(Inclusion|Exclusion) Criterion (\d+)$")

TRIPLE_SEP = " || "
FIELD_SEP = " ||| "
PREFIX_INC = "extract inclusion triples: "
PREFIX_EXC = "extract exclusion triples: "
# Backwards-compat alias used by older code paths.
PREFIX = PREFIX_INC


def linearize(payload: list[tuple[str, str]]) -> str:
    return TRIPLE_SEP.join(f"{r}{FIELD_SEP}{o}" for r, o in payload)


def parse_linearized(s: str) -> list[tuple[str, str]]:
    # Protect ||| before splitting on ||; use a placeholder that can't occur in text.
    PLACEHOLDER = "\x00FIELD\x00"
    t = s.replace("|||", PLACEHOLDER)
    out = []
    for chunk in t.split("||"):
        if PLACEHOLDER not in chunk:
            continue
        parts = chunk.split(PLACEHOLDER)
        if len(parts) != 2:
            continue
        rel, obj = parts[0].strip(), parts[1].strip()
        if rel and obj:
            out.append((rel, obj))
    return out


def build_pairs(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        sections = split_sections(row["text"])
        by_label: dict[str, list[tuple[str, str]]] = {}
        for s, p, o in row["triples"]:
            if CRIT.match(s):
                by_label.setdefault(s, []).append((p, o))
        for sec_name, key_prefix in (("inclusion", "Inclusion Criterion"),
                                     ("exclusion", "Exclusion Criterion")):
            for i, text in enumerate(sections[sec_name], start=1):
                label = f"{key_prefix} {i}"
                payload = by_label.get(label, [])
                if not payload:
                    continue
                prefix = PREFIX_INC if sec_name == "inclusion" else PREFIX_EXC
                out.append({
                    "input": f"{prefix}{text}",
                    "target": linearize(payload),
                    "section": sec_name,
                })
    return out


def main():
    for split in ("train", "val"):
        rows = [json.loads(l) for l in (ART / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        pairs = build_pairs(rows)
        out = ART / f"t5_{split}.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"{split}: {len(pairs)} pairs -> {out}")


if __name__ == "__main__":
    main()
