"""v38a_fixed — correct per-row greedy oracle + cache C1/C2 for reuse.

Fixes v38a's broken local-score oracle. The true oracle requires computing
FULL-ROW FM3S under each per-criterion choice, because the metric uses
Hungarian matching across all triples in a row.

Greedy hill-climb per row:
  start = all-C1 (v11 baseline equivalent)
  repeat:
    find the single criterion flip (C1→C2 or C2→C1) that improves row FM3S most
    apply if positive; else stop

This finds a local max ≥ max(all_c1, all_c2). We also report an EXHAUSTIVE
oracle for rows where the number of criteria ≤ 12 (2^12=4096 configs).

Caches C1/C2 to artifacts/v38_val_candidates.json so v38b can reuse without
regeneration.
"""
from __future__ import annotations
import json, re, time, itertools
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.splitter import parse as split_sections
from src.t5_data import parse_linearized
from src.retrieval3 import load_train_index, emit_for_row
from src.scorer import corpus_score, row_score

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
MODEL_DIR = ART / "t5_model_v36"
INC_CAP, EXC_CAP = 11, 20
CRIT_RE = re.compile(r"^(Inclusion|Exclusion) Criterion (\d+)$")
TOKENS_PER_PAIR = 14
N_FOR_C2 = 2
CACHE_PATH = ART / "v38_val_candidates.json"
EXHAUSTIVE_CUTOFF = 12   # only do exhaustive for rows with ≤ this many criteria


def load(name):
    return [json.loads(l) for l in (ART / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def make_prompt(n, section, text):
    return f"extract {n} {section} triples: {text}"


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


def build_full_row_pred(inc, exc, items, pair_source, crit_index, row_text):
    """Build the full row prediction given per-criterion pair choices."""
    out = []
    seen = set()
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


def generate_and_cache(val, tok, model, device):
    print(f"\n=== GENERATING C1 & C2 ON VAL ({len(val)} rows) ===", flush=True)
    t0 = time.time()
    cache = []
    for ri, row in enumerate(val):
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
            "text": row["text"],
            "inc": inc,
            "exc": exc,
            "items": [{"prefix": p, "idx": i, "ctext": c, "section": s} for p, i, c, s in items],
            "per": per,
        })
        if (ri + 1) % 5 == 0:
            print(f"  row {ri+1}/{len(val)}  ({(time.time()-t0)/60:.1f}m)", flush=True)
    print(f"  total wall: {(time.time()-t0)/60:.1f}m", flush=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f)
    print(f"  cached to {CACHE_PATH}", flush=True)
    return cache


def load_cache_or_gen(val, tok, model, device):
    if CACHE_PATH.exists():
        print(f"loading cached C1/C2 from {CACHE_PATH}", flush=True)
        with open(CACHE_PATH, encoding="utf-8") as f:
            cache = json.load(f)
        # Sanity check
        if len(cache) == len(val):
            return cache
        print("  cache row count mismatch, regenerating", flush=True)
    return generate_and_cache(val, tok, model, device)


def eval_row(cache_row, config, crit_index, gold_triples):
    """Given per-criterion choice ('c1' or 'c2'), build row pred and score."""
    items_list = [(x["prefix"], x["idx"], x["ctext"], x["section"]) for x in cache_row["items"]]
    pair_source = {}
    for (prefix, idx, _, _), choice in zip(items_list, config):
        label = f"{prefix} {idx}"
        pair_source[label] = cache_row["per"][label][choice]
    pred = build_full_row_pred(cache_row["inc"], cache_row["exc"], items_list,
                               pair_source, crit_index, cache_row["text"])
    return row_score(gold_triples, pred), pred


def greedy_oracle(cache_row, crit_index, gold_triples):
    """Greedy hill-climb starting from all-C1."""
    n = len(cache_row["items"])
    config = ["c1"] * n
    current_score, _ = eval_row(cache_row, config, crit_index, gold_triples)
    improved = True
    while improved:
        improved = False
        best_flip, best_score = None, current_score
        for i in range(n):
            trial = list(config)
            trial[i] = "c2" if config[i] == "c1" else "c1"
            s, _ = eval_row(cache_row, trial, crit_index, gold_triples)
            if s > best_score:
                best_score = s
                best_flip = i
        if best_flip is not None:
            config[best_flip] = "c2" if config[best_flip] == "c1" else "c1"
            current_score = best_score
            improved = True
    return current_score, config


def exhaustive_oracle(cache_row, crit_index, gold_triples):
   
    n = len(cache_row["items"])
    if n > EXHAUSTIVE_CUTOFF:
        return None, None
    best_score, best_config = -1.0, None
    for mask in range(1 << n):
        config = ["c2" if (mask >> i) & 1 else "c1" for i in range(n)]
        s, _ = eval_row(cache_row, config, crit_index, gold_triples)
        if s > best_score:
            best_score = s
            best_config = config
    return best_score, best_config


def main():
    device = "cpu"
    print(f"device: {device}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR).to(device)
    model.eval()

    val = load("val")
    val_golds = [[tuple(t) for t in r["triples"]] for r in val]
    crit_index = load_train_index()

    cache = load_cache_or_gen(val, tok, model, device)

    # Mode evaluations
    print(f"\n=== COMPUTING MODES ===", flush=True)
    scores_by_mode = {"all_c1": [], "all_c2": [], "greedy": [], "exhaustive": []}
    greedy_configs = []
    greedy_c2_count = 0
    greedy_total = 0

    for cache_row, gold_triples in zip(cache, val_golds):
        n = len(cache_row["items"])
        # all_c1
        s, _ = eval_row(cache_row, ["c1"]*n, crit_index, gold_triples)
        scores_by_mode["all_c1"].append(s)
        # all_c2
        s, _ = eval_row(cache_row, ["c2"]*n, crit_index, gold_triples)
        scores_by_mode["all_c2"].append(s)
        # greedy
        gs, gconfig = greedy_oracle(cache_row, crit_index, gold_triples)
        scores_by_mode["greedy"].append(gs)
        greedy_configs.append(gconfig)
        greedy_c2_count += sum(1 for c in gconfig if c == "c2")
        greedy_total += n
        # exhaustive (if feasible)
        es, _ = exhaustive_oracle(cache_row, crit_index, gold_triples)
        if es is not None:
            scores_by_mode["exhaustive"].append(es)
        else:
            scores_by_mode["exhaustive"].append(gs)  # fall back to greedy
        # print per-row summary
        print(f"  row {cache_row['row_idx']}: n={n}  all_c1={scores_by_mode['all_c1'][-1]:.3f}  "
              f"all_c2={scores_by_mode['all_c2'][-1]:.3f}  greedy={gs:.3f}  "
              f"exh={scores_by_mode['exhaustive'][-1]:.3f}  c2_picks={sum(1 for c in gconfig if c == 'c2')}/{n}", flush=True)

    def mean(xs): return sum(xs) / len(xs)

    print(f"\n=== VAL FM3S BY MODE (macro mean over 20 rows) ===", flush=True)
    print(f"  all_c1     : {mean(scores_by_mode['all_c1']):.4f}", flush=True)
    print(f"  all_c2     : {mean(scores_by_mode['all_c2']):.4f}", flush=True)
    print(f"  greedy     : {mean(scores_by_mode['greedy']):.4f}", flush=True)
    print(f"  exhaustive : {mean(scores_by_mode['exhaustive']):.4f}", flush=True)

    print(f"\n=== GREEDY CONFIG STATS ===", flush=True)
    print(f"  total criteria: {greedy_total}", flush=True)
    print(f"  C2 picked     : {greedy_c2_count} ({greedy_c2_count*100/greedy_total:.1f}%)", flush=True)
    print(f"  C1 picked     : {greedy_total-greedy_c2_count} ({(greedy_total-greedy_c2_count)*100/greedy_total:.1f}%)", flush=True)

    headroom = mean(scores_by_mode["greedy"]) - mean(scores_by_mode["all_c1"])
    print(f"\n=== HEADROOM ===", flush=True)
    print(f"  greedy - all_c1 = {headroom:+.4f}", flush=True)
    if headroom < 0.01:
        print("  → no meaningful headroom. STOP. Bank v11.", flush=True)
    elif headroom < 0.02:
        print("  → marginal headroom. Rule-based gate only.", flush=True)
    else:
        print("  → real headroom. Proceed to v38b.", flush=True)


if __name__ == "__main__":
    main()
