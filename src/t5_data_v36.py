"""Build v36 training data: count-prompt + 2.25x multi-pair oversampling.

Prompt format:
  "extract <N> inclusion triples: <criterion_text>"
where N = min(gold_pair_count, 3). Clipping at 3 avoids training on rare 4-9
pair examples with unique N values that would never occur at inference.

Multi-pair oversampling (2.25x) preserved from v35 to match val distribution.
"""
from __future__ import annotations
import json, random, re
from pathlib import Path
from .splitter import parse as split_sections

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
CRIT = re.compile(r"^(Inclusion|Exclusion) Criterion (\d+)$")

TRIPLE_SEP = " || "
FIELD_SEP = " ||| "
MAX_N = 3
SEED = 42


def linearize(payload):
    return TRIPLE_SEP.join(f"{r}{FIELD_SEP}{o}" for r, o in payload)


def make_prompt(n: int, section: str, text: str) -> str:
    n_clip = min(n, MAX_N)
    return f"extract {n_clip} {section} triples: {text}"


def build_pairs(rows, oversample: bool = False):
    base = []
    for row in rows:
        sections = split_sections(row["text"])
        by_label = {}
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
                base.append({
                    "input": make_prompt(len(payload), sec_name, text),
                    "target": linearize(payload),
                    "section": sec_name,
                    "n_pairs": len(payload),
                    "text": text,
                })

    if not oversample:
        return base

    rng = random.Random(SEED)
    out = []
    for p in base:
        out.append(p)
        if p["n_pairs"] >= 2:
            out.append(p)
            if rng.random() < 0.25:
                out.append(p)
    return out


def main():
    for split in ("train", "val"):
        rows = [json.loads(l) for l in (ART / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        pairs = build_pairs(rows, oversample=(split == "train"))
        out = ART / f"t5_v36_{split}.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        singles = sum(1 for p in pairs if p["n_pairs"] == 1)
        multis = len(pairs) - singles
        print(f"{split}: {len(pairs)} pairs -> {out}")
        print(f"   single-pair: {singles}  multi-pair: {multis}  share: {multis*100/len(pairs):.1f}%")
        # show a sample of each N
        seen = set()
        for p in pairs:
            n = min(p["n_pairs"], 3)
            if n not in seen:
                seen.add(n)
                print(f"   sample N={n}: {p['input'][:100]}...")


if __name__ == "__main__":
    main()
