"""v55 — Ensemble per-row selection: Llama-3.1 vs BioMistral v50.

For each row, we have outputs from both models. We pick the better one
using cross-scoring: score each candidate against ALL other candidates
from the same row. The candidate that is most "agreed upon" wins.

Since we don't have gold for test, we use self-consistency:
  - For val: also compare against gold (oracle) to verify the approach
  - For test: cross-score between the two candidates + triple count heuristic

"""
from __future__ import annotations
import csv, json, re
from pathlib import Path
import numpy as np

from src.data import serialize_triples
from src.scorer import corpus_score, row_score, triple_sim
from src.retrieval3 import load_train_index, emit_for_row

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
SUB = ROOT / "submissions"

CRIT_RE = re.compile(r"^(Inclusion|Exclusion) Criterion (\d+)$")


def load(name):
    return [json.loads(l) for l in (ART / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def build_v50_preds(cache, bio, crit_index):
    """Rebuild v50 bio_long_100 predictions from caches."""
    use_bio = lambda ct, c1, b: len(ct) >= 100 and len(b) >= 2
    all_preds = []
    for cr, br in zip(cache, bio):
        inc, exc = cr["inc"], cr["exc"]
        out, seen = [], set()
        def add(t):
            if t not in seen:
                seen.add(t); out.append(t)
        if inc: add(("Study", "has inclusion criteria", "Inclusion Criteria"))
        if exc: add(("Study", "has exclusion criteria", "Exclusion Criteria"))
        for i in range(1, len(inc)+1): add(("Inclusion Criteria", "includes criterion", f"Inclusion Criterion {i}"))
        for j in range(1, len(exc)+1): add(("Exclusion Criteria", "includes criterion", f"Exclusion Criterion {j}"))
        filled = set()
        for item in cr["items"]:
            label = f"{item['prefix']} {item['idx']}"
            c1 = cr["per"][label]["c1"]
            bio_pairs = br.get(label, {}).get("pairs", [])
            chosen = bio_pairs if use_bio(item["ctext"], c1, bio_pairs) else c1
            for rel, obj in chosen:
                if rel and obj:
                    filled.add(label)
                    add((label, rel, obj))
        for s, p, o in emit_for_row(cr["text"], crit_index, deep_topn=0):
            m = CRIT_RE.match(s)
            if m:
                n = int(m.group(2))
                if m.group(1) == "Inclusion" and n > len(inc): continue
                if m.group(1) == "Exclusion" and n > len(exc): continue
                if s in filled: continue
            add((s, p, o))
        all_preds.append(out)
    return all_preds


def cross_score(pred_a, pred_b):
    """Score pred_a against pred_b using row_score (asymmetric-ish via Hungarian)."""
    if not pred_a or not pred_b:
        return 0.0
    return row_score(pred_a, pred_b)


def pick_best_per_row(preds_a, preds_b):
    """For each row, pick the candidate that scores higher against the other."""
    chosen = []
    picks = {"a": 0, "b": 0}
    for pa, pb in zip(preds_a, preds_b):
        # Cross-score: how well does A explain B, and vice versa
        ab = cross_score(pa, pb)  # score A as "gold", B as "pred"
        ba = cross_score(pb, pa)  # score B as "gold", A as "pred"
        # The one that better "covers" the other is likely more complete
        # Also consider: the one with more triples is likely more complete (under-extraction is #1 issue)
        score_a = ba + 0.001 * len(pa)  # slight preference for more triples
        score_b = ab + 0.001 * len(pb)
        if score_a >= score_b:
            chosen.append(pa)
            picks["a"] += 1
        else:
            chosen.append(pb)
            picks["b"] += 1
    return chosen, picks


def pick_longer_per_row(preds_a, preds_b):
    """Simply pick whichever has more triples."""
    chosen = []
    for pa, pb in zip(preds_a, preds_b):
        chosen.append(pa if len(pa) >= len(pb) else pb)
    return chosen


def union_per_row(preds_a, preds_b):
    """Combine triples from both, deduplicate by subject+high sim."""
    combined = []
    for pa, pb in zip(preds_a, preds_b):
        out = list(pa)
        seen = set(pa)
        for t in pb:
            # Add if not too similar to existing
            is_dup = False
            for existing in out:
                if triple_sim(t, existing) > 0.9:
                    is_dup = True
                    break
            if not is_dup:
                out.append(t)
        combined.append(out)
    return combined


def main():
    print("=" * 60)
    print("v55: Ensemble per-row selection")
    print("=" * 60)

    val = load("val")
    test = load("test")
    crit_index = load_train_index()
    val_golds = [[tuple(t) for t in r["triples"]] for r in val]

    # Load v50 BioMistral caches
    with open(ART / "v38_val_candidates.json", encoding="utf-8") as f:
        val_t5 = json.load(f)
    with open(ART / "v38_test_candidates.json", encoding="utf-8") as f:
        test_t5 = json.load(f)
    with open(ART / "v50_biomistral_val_outputs.json", encoding="utf-8") as f:
        val_bio = json.load(f)
    with open(ART / "v50_biomistral_test_outputs.json", encoding="utf-8") as f:
        test_bio = json.load(f)

    # Load v54 Llama-3.1 outputs
    with open(ART / "v54_llama31_val_outputs.json", encoding="utf-8") as f:
        val_llama = json.load(f)
    with open(ART / "v54_llama31_test_outputs.json", encoding="utf-8") as f:
        test_llama = json.load(f)

    # Build predictions
    v50_val = build_v50_preds(val_t5, val_bio, crit_index)
    v50_test = build_v50_preds(test_t5, test_bio, crit_index)
    llama_val = [[tuple(t) for t in o["triples"]] for o in val_llama]
    llama_test = [[tuple(t) for t in o["triples"]] for o in test_llama]

    # Individual scores
    sc_v50 = corpus_score(val_golds, v50_val)
    sc_llama = corpus_score(val_golds, llama_val)
    print(f"\nIndividual val scores:")
    print(f"  v50 BioMistral:  {sc_v50:.4f}")
    print(f"  v54 Llama-3.1:   {sc_llama:.4f}")

    # Per-row comparison
    print(f"\nPer-row comparison (val):")
    print(f"{'Row':>4s}  {'v50':>6s}  {'Llama':>6s}  {'Winner':>7s}  {'v50tri':>6s}  {'Lltri':>6s}")
    print("-" * 50)
    from src.scorer import row_score as rs
    v50_wins = 0
    llama_wins = 0
    for i, (g, pa, pb) in enumerate(zip(val_golds, v50_val, llama_val)):
        sa = rs(g, pa)
        sb = rs(g, pb)
        winner = "v50" if sa > sb else ("llama" if sb > sa else "tie")
        if sa > sb: v50_wins += 1
        elif sb > sa: llama_wins += 1
        print(f"{i:4d}  {sa:6.3f}  {sb:6.3f}  {winner:>7s}  {len(pa):6d}  {len(pb):6d}")
    print(f"\nv50 wins: {v50_wins}, Llama wins: {llama_wins}, ties: {len(val_golds)-v50_wins-llama_wins}")

    # === ENSEMBLE STRATEGIES ===
    print(f"\n{'='*60}")
    print("ENSEMBLE STRATEGIES (val scores)")
    print(f"{'='*60}")

    # Strategy 1: Oracle (pick best per row — upper bound)
    oracle = [pa if rs(g, pa) >= rs(g, pb) else pb
              for g, pa, pb in zip(val_golds, v50_val, llama_val)]
    sc_oracle = corpus_score(val_golds, oracle)
    print(f"  Oracle (best per row):       {sc_oracle:.4f} (+{sc_oracle-max(sc_v50,sc_llama):.4f})")

    # Strategy 2: Cross-score selection
    cross_sel, picks = pick_best_per_row(v50_val, llama_val)
    sc_cross = corpus_score(val_golds, cross_sel)
    print(f"  Cross-score selection:       {sc_cross:.4f} (+{sc_cross-max(sc_v50,sc_llama):.4f})  picks: v50={picks['a']}, llama={picks['b']}")

    # Strategy 3: Pick longer
    longer = pick_longer_per_row(v50_val, llama_val)
    sc_longer = corpus_score(val_golds, longer)
    print(f"  Pick longer:                 {sc_longer:.4f} (+{sc_longer-max(sc_v50,sc_llama):.4f})")

    # Strategy 4: Union (combine both, dedup)
    unioned = union_per_row(v50_val, llama_val)
    sc_union = corpus_score(val_golds, unioned)
    print(f"  Union (combine, dedup>0.9):  {sc_union:.4f} (+{sc_union-max(sc_v50,sc_llama):.4f})")

    # === GENERATE TEST SUBMISSIONS ===
    SUB.mkdir(exist_ok=True)
    print(f"\n=== GENERATING TEST SUBMISSIONS ===")

    # Cross-score for test
    test_cross, test_picks = pick_best_per_row(v50_test, llama_test)
    out = SUB / "submission_v55_cross.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["id", "eligibility_criteria", "structured"])
        for r, p in zip(test, test_cross):
            w.writerow([r["id"], r["text"], serialize_triples(p)])
    print(f"  {out.name}  ({sum(len(p) for p in test_cross)} triples, picks: v50={test_picks['a']}, llama={test_picks['b']})")

    # Pick longer for test
    test_longer = pick_longer_per_row(v50_test, llama_test)
    out = SUB / "submission_v55_longer.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["id", "eligibility_criteria", "structured"])
        for r, p in zip(test, test_longer):
            w.writerow([r["id"], r["text"], serialize_triples(p)])
    print(f"  {out.name}  ({sum(len(p) for p in test_longer)} triples)")

    # Union for test
    test_union = union_per_row(v50_test, llama_test)
    out = SUB / "submission_v55_union.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["id", "eligibility_criteria", "structured"])
        for r, p in zip(test, test_union):
            w.writerow([r["id"], r["text"], serialize_triples(p)])
    print(f"  {out.name}  ({sum(len(p) for p in test_union)} triples)")

    print("\n=== DONE ===")


if __name__ == "__main__":
    main()
