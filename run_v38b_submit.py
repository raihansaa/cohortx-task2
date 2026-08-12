"""v38b_submit — generate C1/C2 on test, apply best rule, write submission.

Best rule from v38b val sweep: exact2+long(>=60)+distinct.
Caches test C1/C2 to artifacts/v38_test_candidates.json so v38c can reuse
without regenerating.
"""
from __future__ import annotations
import csv, json, re, time
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.data import serialize_triples
from src.splitter import parse as split_sections
from src.t5_data import parse_linearized
from src.retrieval3 import load_train_index, emit_for_row

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
SUB = ROOT / "submissions"
MODEL_DIR = ART / "t5_model_v36"
TEST_CACHE = ART / "v38_test_candidates.json"
INC_CAP, EXC_CAP = 11, 20
CRIT_RE = re.compile(r"^(Inclusion|Exclusion) Criterion (\d+)$")
TOKENS_PER_PAIR = 14
N_FOR_C2 = 2

_TOK = re.compile(r"[A-Za-z0-9]+")


def tokens(s): return set(t.lower() for t in _TOK.findall(s or ""))
def load_test(): return [json.loads(l) for l in (ART / "test.jsonl").read_text(encoding="utf-8").splitlines()]
def make_prompt(n, section, text): return f"extract {n} {section} triples: {text}"


def gen_c1(tok, model, device, prompt):
    enc = tok(prompt, truncation=True, max_length=256, return_tensors="pt").to(device)
    with torch.no_grad():
        gen = model.generate(**enc, max_length=192, num_beams=4,
                             early_stopping=True, no_repeat_ngram_size=3)
    return tok.decode(gen[0], skip_special_tokens=True)


def gen_c2(tok, model, device, prompt, n_pairs=N_FOR_C2):
    enc = tok(prompt, truncation=True, max_length=256, return_tensors="pt").to(device)
    with torch.no_grad():
        gen = model.generate(
            **enc, max_length=192,
            min_length=max(8, TOKENS_PER_PAIR * (n_pairs - 1)),
            num_beams=8, early_stopping=False, length_penalty=1.5,
            no_repeat_ngram_size=0,
        )
    return tok.decode(gen[0], skip_special_tokens=True)


def parse_clean(raw, n_cap=None):
    pairs = parse_linearized(raw)
    cleaned, seen = [], set()
    for rel, obj in pairs:
        rel = rel.strip().strip('"\'').strip()
        obj = obj.strip().strip('"\'').strip()
        if not rel or not obj: continue
        if len(rel) > 80 or len(obj) > 200: continue
        key = (rel.lower(), obj.lower())
        if key in seen: continue
        seen.add(key)
        cleaned.append((rel, obj))
    if n_cap is not None:
        cleaned = cleaned[:n_cap]
    return cleaned


def generate_and_cache_test(test, tok, model, device):
    if TEST_CACHE.exists():
        print(f"loading cached test C1/C2 from {TEST_CACHE}", flush=True)
        with open(TEST_CACHE, encoding="utf-8") as f:
            cache = json.load(f)
        if len(cache) == len(test):
            return cache
        print("  cache mismatch, regenerating", flush=True)

    print(f"\n=== GENERATING C1 & C2 ON TEST ({len(test)} rows) ===", flush=True)
    t0 = time.time()
    cache = []
    for ri, row in enumerate(test):
        sec = split_sections(row["text"])
        inc = sec["inclusion"][:INC_CAP]
        exc = sec["exclusion"][:EXC_CAP]
        items = [("Inclusion Criterion", i, c, "inclusion") for i, c in enumerate(inc, 1)] + \
                [("Exclusion Criterion", j, c, "exclusion") for j, c in enumerate(exc, 1)]
        per = {}
        for prefix, idx, ctext, sec_name in items:
            label = f"{prefix} {idx}"
            c1_raw = gen_c1(tok, model, device, make_prompt(1, sec_name, ctext))
            c2_raw = gen_c2(tok, model, device, make_prompt(N_FOR_C2, sec_name, ctext))
            per[label] = {
                "c1": parse_clean(c1_raw, n_cap=None),
                "c2": parse_clean(c2_raw, n_cap=N_FOR_C2),
                "ctext": ctext,
                "section": sec_name,
            }
        cache.append({
            "row_idx": ri,
            "id": row.get("id", ri),
            "text": row["text"],
            "inc": inc,
            "exc": exc,
            "items": [{"prefix": p, "idx": i, "ctext": c, "section": s} for p, i, c, s in items],
            "per": per,
        })
        if (ri + 1) % 5 == 0:
            print(f"  row {ri+1}/{len(test)}  ({(time.time()-t0)/60:.1f}m)", flush=True)
    print(f"  total wall: {(time.time()-t0)/60:.1f}m", flush=True)
    with open(TEST_CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f)
    print(f"  cached to {TEST_CACHE}", flush=True)
    return cache


# ---------- Best rule from v38b sweep ----------
def rule_exact2_long_distinct(ctext, c1, c2):
    if len(c2) != 2: return "c1"
    if len(ctext) < 60: return "c1"
    rels = [r.lower() for r, _ in c2]
    objs = [o.lower() for _, o in c2]
    if rels[0] == rels[1] and objs[0] == objs[1]: return "c1"
    t0, t1 = tokens(objs[0]), tokens(objs[1])
    if t0 and t1 and len(t0 & t1) / len(t0 | t1) > 0.7: return "c1"
    return "c2"


def build_row_pred(inc, exc, items, pair_source, crit_index, row_text):
    out, seen = [], set()
    def add(t):
        if t not in seen:
            seen.add(t)
            out.append(t)
    if inc: add(("Study", "has inclusion criteria", "Inclusion Criteria"))
    if exc: add(("Study", "has exclusion criteria", "Exclusion Criteria"))
    for i in range(1, len(inc)+1):
        add(("Inclusion Criteria", "includes criterion", f"Inclusion Criterion {i}"))
    for j in range(1, len(exc)+1):
        add(("Exclusion Criteria", "includes criterion", f"Exclusion Criterion {j}"))
    filled = set()
    for prefix, idx, _, _ in items:
        label = f"{prefix} {idx}"
        pairs = pair_source.get(label, [])
        for rel, obj in pairs:
            if rel and obj:
                filled.add(label)
                add((label, rel, obj))
    for s, p, o in emit_for_row(row_text, crit_index, deep_topn=0):
        m = CRIT_RE.match(s)
        if m:
            n = int(m.group(2))
            if m.group(1) == "Inclusion" and n > len(inc): continue
            if m.group(1) == "Exclusion" and n > len(exc): continue
            if s in filled: continue
        add((s, p, o))
    return out


def main():
    device = "cpu"
    print(f"device: {device}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR).to(device)
    model.eval()

    test = load_test()
    crit_index = load_train_index()
    cache = generate_and_cache_test(test, tok, model, device)

    print(f"\n=== APPLYING RULE exact2+long(>=60)+distinct ON TEST ===", flush=True)
    preds = []
    c2_picks = 0
    total = 0
    for cache_row in cache:
        items_list = [(x["prefix"], x["idx"], x["ctext"], x["section"]) for x in cache_row["items"]]
        pair_src = {}
        for (prefix, idx, ctext, sec_name) in items_list:
            label = f"{prefix} {idx}"
            info = cache_row["per"][label]
            c1 = [tuple(p) for p in info["c1"]]
            c2 = [tuple(p) for p in info["c2"]]
            choice = rule_exact2_long_distinct(ctext, c1, c2)
            pair_src[label] = info["c1"] if choice == "c1" else info["c2"]
            c2_picks += (choice == "c2")
            total += 1
        preds.append(build_row_pred(cache_row["inc"], cache_row["exc"], items_list,
                                    pair_src, crit_index, cache_row["text"]))
    n_pred = sum(len(p) for p in preds)
    mx = max(len(p) for p in preds)
    print(f"  total pred: {n_pred}  max/row: {mx}  c2_picks: {c2_picks}/{total} ({c2_picks*100/total:.0f}%)", flush=True)

    SUB.mkdir(parents=True, exist_ok=True)
    out = SUB / "submission_v38b_rule_exact2_long_distinct.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["id", "eligibility_criteria", "structured"])
        for r, p in zip(test, preds):
            w.writerow([r.get("id", r.get("row_idx")), r["text"], serialize_triples(p)])
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
