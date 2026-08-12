"""Stage 0 — load Task_2.xlsx and split into train/val/test JSONL."""
from __future__ import annotations
import json, random, re
from pathlib import Path
import openpyxl

ROOT = Path(__file__).resolve().parents[1]
XLSX = ROOT / "Task_2.xlsx"
ART = ROOT / "artifacts"
SEED = 13
VAL_FRAC = 0.2

TRIPLE_SEP = " — "  
ROW_SEP = "\n\n"

_TRIPLE_RE = re.compile(r'"\s*([^"]*?)\s*"\s*—\s*"\s*([^"]*?)\s*"\s*—\s*"\s*([^"]*?)\s*"')


def parse_structured(text: str) -> list[tuple[str, str, str]]:
    """Parse a gold `structured` cell into list of (s,p,o) triples."""
    if not text:
        return []
    return [(m.group(1), m.group(2), m.group(3)) for m in _TRIPLE_RE.finditer(text)]


def serialize_triples(triples: list[tuple[str, str, str]]) -> str:
    """Emit triples in the exact submission format."""
    return ROW_SEP.join(f'"{s}"{TRIPLE_SEP}"{p}"{TRIPLE_SEP}"{o}"' for s, p, o in triples)


def load_xlsx():
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    train_rows, test_rows = [], []
    for r in list(wb["Train"].iter_rows(values_only=True))[1:]:
        if r[0]:
            train_rows.append({"text": r[0], "gold_raw": r[1] or "", "triples": parse_structured(r[1] or "")})
    for i, r in enumerate(list(wb["Test"].iter_rows(values_only=True))[1:]):
        if r[0]:
            test_rows.append({"id": i, "text": r[0]})
    return train_rows, test_rows


def main():
    ART.mkdir(exist_ok=True)
    train, test = load_xlsx()
    rng = random.Random(SEED)
    idx = list(range(len(train)))
    rng.shuffle(idx)
    n_val = int(round(len(idx) * VAL_FRAC))
    val_idx = set(idx[:n_val])
    tr = [train[i] for i in idx[n_val:]]
    va = [train[i] for i in idx[:n_val]]
    for name, rows in [("train", tr), ("val", va), ("test", test)]:
        with open(ART / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_triples = sum(len(r["triples"]) for r in train)
    print(f"train rows: {len(tr)}  val rows: {len(va)}  test rows: {len(test)}")
    print(f"total parsed gold triples (full train): {n_triples}")


if __name__ == "__main__":
    main()
