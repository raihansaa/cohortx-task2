"""v3 retrieval — keep v2's per-criterion k=1 transfer, ADD row-level deep dump.

Strategy:
- Per test criterion: k=1 nearest train criterion → copy (rel, obj) re-subjected
  to scaffold label. Same as v2.
- Per test row: find the single nearest train row by whole-text Jaccard, then
  dump ALL of its deep triples (subject is neither a scaffold nor a
  `Inclusion/Exclusion Criterion N` label) verbatim.

This adds depth without inflating per-criterion breadth. Targets the 38% deeper
sub-tree slice that v2 left untouched.
"""
from __future__ import annotations
import json, re
from pathlib import Path
from .splitter import parse as split_sections

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"

_CRIT_RE = re.compile(r"^(Inclusion|Exclusion) Criterion (\d+)$")
_SCAFFOLD_SUBJ = {"Study", "Inclusion Criteria", "Exclusion Criteria",
                  "Inclusion Criteria Set", "Exclusion Criteria Set"}
_TOK = re.compile(r"[A-Za-z0-9]+")
_STOP = {
    "a","an","the","of","to","in","on","for","with","and","or","is","are","be",
    "by","at","as","from","that","this","than","not","no","any","all","have",
    "has","had","who","whose","which","prior","previous","other","such",
    "patient","patients","subject","subjects",
}


def _toks(s: str) -> set[str]:
    return {t.lower() for t in _TOK.findall(s or "") if t.lower() not in _STOP and len(t) > 1}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def build_index(train_rows: list[dict]) -> dict:
   
    crit_index = []
    row_index = []
    for row in train_rows:
        sections = split_sections(row["text"])
        row_triples = [tuple(t) for t in row["triples"]]
        by_label: dict[str, list[tuple[str, str]]] = {}
        for s, p, o in row_triples:
            if _CRIT_RE.match(s):
                by_label.setdefault(s, []).append((p, o))
        for sec_name, key_prefix in (("inclusion", "Inclusion Criterion"),
                                     ("exclusion", "Exclusion Criterion")):
            for i, text in enumerate(sections[sec_name], start=1):
                label = f"{key_prefix} {i}"
                payload = by_label.get(label, [])
                if not payload:
                    continue
                crit_index.append({
                    "section": sec_name,
                    "text": text,
                    "tokens": _toks(text),
                    "payload": payload,
                })
        deep = [(s, p, o) for (s, p, o) in row_triples
                if s not in _SCAFFOLD_SUBJ and not _CRIT_RE.match(s)]
        row_index.append({
            "tokens": _toks(row["text"]),
            "deep": deep,
        })
    return {"crit": crit_index, "row": row_index}


def emit_for_row(text: str, index: dict, deep_topn: int = 1,
                 max_payload_per_crit: int | None = None) -> list[tuple[str, str, str]]:
    sections = split_sections(text)
    out: list[tuple[str, str, str]] = []
    seen = set()

    # Per-criterion k=1 transfer
    for sec_name, key_prefix in (("inclusion", "Inclusion Criterion"),
                                 ("exclusion", "Exclusion Criterion")):
        for i, ctext in enumerate(sections[sec_name], start=1):
            label = f"{key_prefix} {i}"
            qtok = _toks(ctext)
            best_score, best = 0.0, None
            for entry in index["crit"]:
                if entry["section"] != sec_name:
                    continue
                s = _jaccard(qtok, entry["tokens"])
                if s > best_score:
                    best_score, best = s, entry
            if best is None:
                continue
            payload = best["payload"]
            if max_payload_per_crit is not None:
                payload = payload[:max_payload_per_crit]
            for rel, obj in payload:
                t = (label, rel, obj)
                if t not in seen:
                    seen.add(t)
                    out.append(t)

    # Row-level deep dump from top-N nearest train rows
    qtok_row = _toks(text)
    scored_rows = sorted(
        ((_jaccard(qtok_row, e["tokens"]), e) for e in index["row"]),
        key=lambda x: -x[0],
    )[:deep_topn]
    for _, entry in scored_rows:
        for t in entry["deep"]:
            if t not in seen:
                seen.add(t)
                out.append(t)
    return out


def load_train_index() -> dict:
    rows = [json.loads(l) for l in (ART / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    return build_index(rows)
