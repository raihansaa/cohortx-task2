"""v56 — Multi-sample decoding with Llama-3.1.

Generate 5 samples at temp=0.3 for each row. Pick the most self-consistent
output by cross-scoring all samples against each other.

The "consensus winner" is the sample that has the highest average similarity
to all other samples — it represents the model's most stable output.

"""
from __future__ import annotations
import csv, json, re, time
from pathlib import Path
import numpy as np
from llama_cpp import Llama
from sentence_transformers import SentenceTransformer
from src.data import serialize_triples
from src.scorer import corpus_score, row_score

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
SUB = ROOT / "submissions"

LLAMA_PATH = ART / "llama31_model" / "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
EMBED_NAME = "FremyCompany/BioLORD-2023"

N_SAMPLES = 5
TEMPERATURE = 0.3

VAL_CACHE = ART / "v56_multisample_val.json"
TEST_CACHE = ART / "v56_multisample_test.json"

TRIPLE_RE = re.compile(r'"([^"]*?)"\s*\u2014\s*"([^"]*?)"\s*\u2014\s*"([^"]*?)"')


def load(name):
    return [json.loads(l) for l in (ART / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def build_exemplar_db(train_rows, embed_model):
    texts = [r["text"][:500] for r in train_rows]
    embeds = embed_model.encode(texts, batch_size=16, show_progress_bar=False,
                                convert_to_numpy=True, normalize_embeddings=True)
    return embeds


def retrieve_exemplars(query_text, train_rows, train_embeds, embed_model, k=3):
    q = embed_model.encode([query_text[:500]], normalize_embeddings=True,
                           convert_to_numpy=True)[0]
    sims = train_embeds @ q
    top_k = np.argsort(-sims)[:k]
    return [train_rows[i] for i in top_k]


def build_prompt(input_text, exemplars):
    system = (
        "You are an expert at structuring clinical trial eligibility criteria into triples.\n\n"
        "Given free-text eligibility criteria, output a structured triple-based representation.\n"
        'Each triple has the format: "Subject" \u2014 "predicate" \u2014 "object"\n'
        "Separate each triple with a double newline.\n\n"
        "Rules:\n"
        '- Start with "Study" \u2014 "has inclusion criteria" \u2014 "Inclusion Criteria"\n'
        '- Start with "Study" \u2014 "has exclusion criteria" \u2014 "Exclusion Criteria"\n'
        '- Link criteria: "Inclusion Criteria" \u2014 "includes criterion" \u2014 "Inclusion Criterion N"\n'
        "- For each criterion, extract one or more (predicate, object) pairs\n"
        '- Use concise, generic predicate names (e.g., "age", "consent", "diagnosis", "procedure")\n'
        '- For exclusion criteria, commonly use "excludes patients with" as the predicate\n'
        "- Keep objects close to the original text wording\n"
        "- Extract ALL criteria and ALL relevant details - do not skip any\n"
        "- Output ONLY the triples, nothing else"
    )

    examples = ""
    for ex in exemplars:
        examples += f"Input:\n{ex['text']}\n\nOutput:\n{ex['gold_raw']}\n\n---\n\n"

    user = f"{examples}Input:\n{input_text}\n\nOutput:"

    prompt = (
        f"<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    return prompt


def parse_output(raw):
    text = raw.strip()
    for stop in ["<|eot_id|>", "<|end_of_turn|>", "</s>"]:
        text = text.split(stop)[0]
    triples = []
    seen = set()
    for m in TRIPLE_RE.finditer(text):
        s, p, o = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        if s and p and o:
            key = (s, p, o)
            if key not in seen:
                seen.add(key)
                triples.append(key)
    return triples


def pick_consensus(samples):
    """Pick the sample with highest average similarity to all others."""
    n = len(samples)
    if n == 0:
        return []
    if n == 1:
        return samples[0]

    # Build cross-similarity matrix
    scores = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j and samples[i] and samples[j]:
                scores[i, j] = row_score(samples[i], samples[j])

    # Average similarity of each sample to all others
    avg_scores = scores.sum(axis=1) / max(1, n - 1)
    best = int(np.argmax(avg_scores))
    return samples[best]


def generate_multisample(rows, cache_path, llm, train_rows, train_embeds,
                         embed_model, label=""):
    if cache_path.exists():
        print(f"  Loading cache from {cache_path}", flush=True)
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)

    print(f"\n=== MULTI-SAMPLE LLAMA-3.1 ON {label.upper()} ({len(rows)} rows, {N_SAMPLES} samples each) ===", flush=True)
    t0 = time.time()
    outputs = []

    for i, row in enumerate(rows):
        text = row["text"]
        k = 1 if len(text) > 1500 else (2 if len(text) > 800 else 3)
        exemplars = retrieve_exemplars(text, train_rows, train_embeds, embed_model, k=k)
        prompt = build_prompt(text, exemplars)

        n_criteria = text.count("\n") + text.count("*") + text.count("1.")
        max_tokens = min(2048, max(512, n_criteria * 80))

        samples_raw = []
        samples_parsed = []

        for s in range(N_SAMPLES):
            try:
                temp = 0.0 if s == 0 else TEMPERATURE  # first sample is greedy
                r = llm(prompt, max_tokens=max_tokens, temperature=temp,
                        stop=["<|eot_id|>", "<|end_of_turn|>", "Input:"])
                raw = r["choices"][0]["text"]
            except Exception as e:
                raw = ""
            triples = parse_output(raw)
            samples_raw.append(raw)
            samples_parsed.append(triples)

        # Pick consensus
        consensus = pick_consensus(samples_parsed)

        outputs.append({
            "n_samples": len(samples_parsed),
            "sample_sizes": [len(s) for s in samples_parsed],
            "consensus_triples": [list(t) for t in consensus],
        })

        if (i + 1) % 5 == 0 or i == 0:
            elapsed = (time.time() - t0) / 60
            sizes = [len(s) for s in samples_parsed]
            print(f"  {label} row {i+1}/{len(rows)}  ({elapsed:.1f}m)  "
                  f"samples={sizes}  consensus={len(consensus)}", flush=True)

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(outputs, f)
    print(f"  Cached to {cache_path}  wall={(time.time()-t0)/60:.1f}m", flush=True)
    return outputs


def main():
    print("=" * 60, flush=True)
    print(f"v56: Multi-sample decoding ({N_SAMPLES} samples, temp={TEMPERATURE})", flush=True)
    print("=" * 60, flush=True)

    if not LLAMA_PATH.exists():
        print(f"ERROR: {LLAMA_PATH} not found.", flush=True)
        return

    print(f"Loading Llama-3.1-8B-Instruct...", flush=True)
    llm = Llama(model_path=str(LLAMA_PATH), n_ctx=8192, n_threads=8, verbose=False)
    embed_model = SentenceTransformer(EMBED_NAME, device="cpu")

    train = load("train")
    val = load("val")
    test = load("test")
    train_embeds = build_exemplar_db(train, embed_model)
    val_golds = [[tuple(t) for t in r["triples"]] for r in val]

    # Generate
    val_out = generate_multisample(val, VAL_CACHE, llm, train, train_embeds,
                                    embed_model, "val")
    test_out = generate_multisample(test, TEST_CACHE, llm, train, train_embeds,
                                     embed_model, "test")

    # Evaluate
    val_preds = [[tuple(t) for t in o["consensus_triples"]] for o in val_out]
    sc = corpus_score(val_golds, val_preds)
    print(f"\n=== VAL SCORE (consensus): {sc:.4f} ===", flush=True)

    # Compare to greedy (v54)
    if (ART / "v54_llama31_val_outputs.json").exists():
        with open(ART / "v54_llama31_val_outputs.json", encoding="utf-8") as f:
            v54 = json.load(f)
        v54_preds = [[tuple(t) for t in o["triples"]] for o in v54]
        sc54 = corpus_score(val_golds, v54_preds)
        print(f"  v54 greedy:    {sc54:.4f}")
        print(f"  v56 consensus: {sc:.4f} ({sc-sc54:+.4f})")

    # Per-row
    from src.scorer import row_score as rs
    print(f"\nPer-row:")
    for i, (g, p) in enumerate(zip(val_golds, val_preds)):
        s = rs(g, p)
        sizes = val_out[i]["sample_sizes"]
        print(f"  Row {i:2d}: score={s:.3f}  triples={len(p)}  samples={sizes}")

    # Generate test submission
    SUB.mkdir(exist_ok=True)
    test_preds = [[tuple(t) for t in o["consensus_triples"]] for o in test_out]
    out = SUB / "submission_v56_consensus.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["id", "eligibility_criteria", "structured"])
        for r, p in zip(test, test_preds):
            w.writerow([r["id"], r["text"], serialize_triples(p)])
    n = sum(len(p) for p in test_preds)
    print(f"\nWrote {out}  ({n} triples)", flush=True)

    # Also: ensemble consensus with v50
    print(f"\n--- Ensemble: v56 consensus + v50 BioMistral ---")
    CRIT_RE_local = re.compile(r"^(Inclusion|Exclusion) Criterion (\d+)$")
    with open(ART / "v38_val_candidates.json", encoding="utf-8") as f:
        val_t5 = json.load(f)
    with open(ART / "v38_test_candidates.json", encoding="utf-8") as f:
        test_t5 = json.load(f)
    with open(ART / "v50_biomistral_val_outputs.json", encoding="utf-8") as f:
        val_bio = json.load(f)
    with open(ART / "v50_biomistral_test_outputs.json", encoding="utf-8") as f:
        test_bio = json.load(f)

    from run_v55_ensemble import build_v50_preds, pick_best_per_row
    v50_val = build_v50_preds(val_t5, val_bio, crit_index=load_train_index())
    v50_test = build_v50_preds(test_t5, test_bio, crit_index=load_train_index())

    ens_val, _ = pick_best_per_row(v50_val, val_preds)
    sc_ens = corpus_score(val_golds, ens_val)
    print(f"  Ensemble val score: {sc_ens:.4f}")

    ens_test, picks = pick_best_per_row(v50_test, test_preds)
    out2 = SUB / "submission_v56_ensemble.csv"
    with open(out2, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["id", "eligibility_criteria", "structured"])
        for r, p in zip(test, ens_test):
            w.writerow([r["id"], r["text"], serialize_triples(p)])
    print(f"  Wrote {out2}  (picks: v50={picks['a']}, consensus={picks['b']})")

    print("\n=== DONE ===", flush=True)


if __name__ == "__main__":
    main()
