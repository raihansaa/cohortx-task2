"""v50 — Fine-tuned BioMistral-7B hybrid (QLoRA trained on challenge data).
"""
from __future__ import annotations
import csv, json, re, time
from pathlib import Path
from collections import Counter
import numpy as np
from llama_cpp import Llama, LlamaGrammar
from sentence_transformers import SentenceTransformer
from src.data import serialize_triples
from src.splitter import parse as split_sections
from src.t5_data import parse_linearized, TRIPLE_SEP, FIELD_SEP
from src.retrieval3 import load_train_index, emit_for_row
from src.scorer import corpus_score, row_score

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
SUB = ROOT / "submissions"


BIOMISTRAL_PATH = ART / "biomistral_finetuned" / "BioMistral-7B-finetuned.Q4_K_M.gguf"
EMBED_NAME = "FremyCompany/BioLORD-2023"

VAL_T5_CACHE = ART / "v38_val_candidates.json"
TEST_T5_CACHE = ART / "v38_test_candidates.json"

VAL_BIO = ART / "v50_biomistral_val_outputs.json"
TEST_BIO = ART / "v50_biomistral_test_outputs.json"

INC_CAP, EXC_CAP = 11, 20
K_EXEMPLARS_TOTAL = 6
MAX_NEW_TOKENS = 200
MAX_PAIRS_PER_CRIT = 4
CRIT_RE = re.compile(r"^(Inclusion|Exclusion) Criterion (\d+)$")


def load(name):
    return [json.loads(l) for l in (ART / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def linearize_payload(payload):
    return TRIPLE_SEP.join(f"{r}{FIELD_SEP}{o}" for r, o in payload)


def build_exemplar_db(train_rows, embed_model):
    entries = []
    for row in train_rows:
        sections = split_sections(row["text"])
        by_label = {}
        for s, p, o in row["triples"]:
            if CRIT_RE.match(s):
                by_label.setdefault(s, []).append((p, o))
        for sec_name, key_prefix in (("inclusion", "Inclusion Criterion"),
                                     ("exclusion", "Exclusion Criterion")):
            for i, text in enumerate(sections[sec_name], start=1):
                label = f"{key_prefix} {i}"
                payload = by_label.get(label, [])
                if not payload:
                    continue
                entries.append({"text": text, "section": sec_name, "payload": payload,
                                "n_pairs": len(payload)})
    texts = [e["text"] for e in entries]
    embeds = embed_model.encode(texts, batch_size=32, show_progress_bar=False,
                                convert_to_numpy=True, normalize_embeddings=True)
    return entries, embeds


def retrieve_diverse(query, sec, entries, embeds, embed_model, k_total=K_EXEMPLARS_TOTAL):
    q = embed_model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
    sims = embeds @ q
    for i, e in enumerate(entries):
        if e["section"] != sec:
            sims[i] *= 0.5
    order = np.argsort(-sims)
    buckets = {"1": [], "2": [], "3+": []}
    k_per = k_total // 3
    for idx in order:
        e = entries[idx]
        key = "1" if e["n_pairs"] == 1 else ("2" if e["n_pairs"] == 2 else "3+")
        if len(buckets[key]) < k_per:
            buckets[key].append(e)
        if all(len(b) >= k_per for b in buckets.values()):
            break
    chosen = buckets["1"] + buckets["2"] + buckets["3+"]
    if len(chosen) < k_total:
        for idx in order:
            e = entries[idx]
            if e not in chosen:
                chosen.append(e)
            if len(chosen) >= k_total:
                break
    return chosen[:k_total]


def build_gold_vocab_list(train_rows, top_n=30):
    rels = Counter()
    for row in train_rows:
        for s, p, o in row["triples"]:
            if CRIT_RE.match(s):
                rels[p] += 1
    return [r for r, _ in rels.most_common(top_n)]


def build_prompt(criterion_text, section, exemplars, gold_vocab):
    sec_label = "inclusion" if section == "inclusion" else "exclusion"
    vocab_str = ", ".join(f'"{v}"' for v in gold_vocab[:15])
    examples_str = ""
    for ex in exemplars:
        examples_str += f'Criterion: {ex["text"]}\nTriples: {linearize_payload(ex["payload"])}\n\n'
    system = (
        f"You extract structured medical triples from a single clinical trial {sec_label} criterion. "
        'Output format: "relation1 ||| object1 || relation2 ||| object2" on ONE line. '
        "Use exactly the relation vocabulary from the examples. "
        f"Common relations include: {vocab_str}. "
        "Do NOT invent new relation names. Do NOT add explanations."
    )
    user = f"{examples_str}Criterion: {criterion_text}\nTriples:"
    return f"[INST] {system}\n\n{user} [/INST]"


def make_grammar():
    gbnf = r'''
root ::= pair (" || " pair)*
pair ::= relation " ||| " object
relation ::= nonbar+
object ::= nonbar+
nonbar ::= [^|\n]
'''
    return LlamaGrammar.from_string(gbnf)


def parse_output(raw):
    text = raw.strip()
    text = re.split(r"</s>|\[INST\]|<\|im_end\|>", text)[0].strip()
    text = re.sub(r"^(triples\s*:\s*)", "", text, flags=re.IGNORECASE).strip()
    text = re.split(r"\n\s*(?:Criterion\s*:|Triples\s*:)", text)[0].strip()
    FIELD = "\x00F\x00"
    text = text.replace("|||", FIELD)
    text = re.sub(r"\s*[\n;]\s*", " || ", text)
    text = re.sub(r"(\s*\|\|\s*)+", " || ", text)
    text = text.replace(FIELD, "|||")
    pairs = parse_linearized(text)
    cleaned, seen = [], set()
    for rel, obj in pairs:
        rel = rel.strip().strip('"\'').strip()
        obj = obj.strip().strip('"\'').strip()
        if not rel or not obj:
            continue
        if len(rel) > 80 or len(obj) > 200:
            continue
        key = (rel.lower(), obj.lower())
        if key in seen:
            continue
        seen.add(key)
        cleaned.append((rel, obj))
    return cleaned[:MAX_PAIRS_PER_CRIT]


def generate_biomistral_outputs(cache, cache_path, llm, grammar, entries, embeds,
                                 embed_model, gold_vocab, label=""):
    if cache_path.exists():
        print(f"  loading cache from {cache_path}", flush=True)
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)
    print(f"\n=== GENERATING FINE-TUNED BIOMISTRAL ON {label.upper()} ===", flush=True)
    t0 = time.time()
    outputs = []
    total = sum(len(r["items"]) for r in cache)
    count = 0
    for ri, cache_row in enumerate(cache):
        row_out = {}
        for item in cache_row["items"]:
            label_k = f"{item['prefix']} {item['idx']}"
            exemplars = retrieve_diverse(item["ctext"], item["section"], entries, embeds, embed_model)
            prompt = build_prompt(item["ctext"], item["section"], exemplars, gold_vocab)
            try:
                r = llm(prompt, max_tokens=MAX_NEW_TOKENS, temperature=0.0,
                        grammar=grammar, stop=["</s>", "\n\nCriterion:", "\nCriterion:"])
                raw = r["choices"][0]["text"]
            except Exception:
                raw = ""
            row_out[label_k] = {"raw": raw, "pairs": parse_output(raw)}
            count += 1
        outputs.append(row_out)
        if (ri + 1) % 3 == 0:
            print(f"  {label} row {ri+1}/{len(cache)}  ({(time.time()-t0)/60:.1f}m, {count}/{total})",
                  flush=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(outputs, f)
    print(f"  cached to {cache_path}  wall={(time.time()-t0)/60:.1f}m", flush=True)
    return outputs


def build_row_pred(cache_row, bio_row, use_bio_fn, crit_index):
    inc, exc = cache_row["inc"], cache_row["exc"]
    items_list = [(x["prefix"], x["idx"], x["ctext"], x["section"]) for x in cache_row["items"]]
    out, seen = [], set()

    def add(t):
        if t not in seen:
            seen.add(t); out.append(t)

    if inc:
        add(("Study", "has inclusion criteria", "Inclusion Criteria"))
    if exc:
        add(("Study", "has exclusion criteria", "Exclusion Criteria"))
    for i in range(1, len(inc) + 1):
        add(("Inclusion Criteria", "includes criterion", f"Inclusion Criterion {i}"))
    for j in range(1, len(exc) + 1):
        add(("Exclusion Criteria", "includes criterion", f"Exclusion Criterion {j}"))

    filled = set()
    for prefix, idx, ctext, _ in items_list:
        label = f"{prefix} {idx}"
        c1 = cache_row["per"][label]["c1"]
        bio = bio_row.get(label, {}).get("pairs", [])
        chosen = bio if use_bio_fn(ctext, c1, bio) else c1
        for rel, obj in chosen:
            if rel and obj:
                filled.add(label)
                add((label, rel, obj))
    for s, p, o in emit_for_row(cache_row["text"], crit_index, deep_topn=0):
        m = CRIT_RE.match(s)
        if m:
            n = int(m.group(2))
            if m.group(1) == "Inclusion" and n > len(inc):
                continue
            if m.group(1) == "Exclusion" and n > len(exc):
                continue
            if s in filled:
                continue
        add((s, p, o))
    return out


def main():
    print("=" * 60, flush=True)
    print("v50: Fine-tuned BioMistral-7B hybrid", flush=True)
    print("=" * 60, flush=True)

    print(f"Loading fine-tuned BioMistral from {BIOMISTRAL_PATH}", flush=True)
    llm = Llama(model_path=str(BIOMISTRAL_PATH), n_ctx=3072, n_threads=8, verbose=False)
    grammar = make_grammar()
    embed_model = SentenceTransformer(EMBED_NAME, device="cpu")

    train = load("train")
    val = load("val")
    test = load("test")
    entries, embeds = build_exemplar_db(train, embed_model)
    gold_vocab = build_gold_vocab_list(train, top_n=30)
    crit_index = load_train_index()
    val_golds = [[tuple(t) for t in r["triples"]] for r in val]

    with open(VAL_T5_CACHE, encoding="utf-8") as f:
        val_cache = json.load(f)
    with open(TEST_T5_CACHE, encoding="utf-8") as f:
        test_cache = json.load(f)

    # Generate fine-tuned BioMistral outputs
    val_bio = generate_biomistral_outputs(val_cache, VAL_BIO, llm, grammar,
                                           entries, embeds, embed_model, gold_vocab, "val")
    test_bio = generate_biomistral_outputs(test_cache, TEST_BIO, llm, grammar,
                                            entries, embeds, embed_model, gold_vocab, "test")

    
    with open(ART / "v42_biomistral_val_outputs.json", encoding="utf-8") as f:
        v42_val_bio = json.load(f)
    fn_100 = lambda ct, c1, b: len(ct) >= 100 and len(b) >= 2
    preds_v42 = [build_row_pred(cr, br, fn_100, crit_index) for cr, br in zip(val_cache, v42_val_bio)]
    sc_v42 = corpus_score(val_golds, preds_v42)

    # Rule sweep
    rules = {
        "c1_only":      lambda ct, c1, b: False,
        "bio_2pairs":   lambda ct, c1, b: len(b) == 2,
        "bio_long_80":  lambda ct, c1, b: len(ct) >= 80 and len(b) >= 2,
        "bio_long_100": lambda ct, c1, b: len(ct) >= 100 and len(b) >= 2,
        "bio_long_130": lambda ct, c1, b: len(ct) >= 130 and len(b) >= 2,
        "bio_any_1":    lambda ct, c1, b: len(b) >= 1,
    }

    print(f"\n=== VAL RESULTS ===", flush=True)
    print(f"  v42 frozen baseline:  {sc_v42:.4f}", flush=True)

    best_name, best_sc, best_fn = None, 0, None
    for name, fn in rules.items():
        preds = [build_row_pred(cr, br, fn, crit_index) for cr, br in zip(val_cache, val_bio)]
        sc = corpus_score(val_golds, preds)
        picks = sum(1 for cr, br in zip(val_cache, val_bio)
                    for item in cr["items"]
                    if fn(item["ctext"], cr["per"][f"{item['prefix']} {item['idx']}"]["c1"],
                          br.get(f"{item['prefix']} {item['idx']}", {}).get("pairs", [])))
        total_items = sum(len(cr["items"]) for cr in val_cache)
        delta = sc - sc_v42
        print(f"  v50 {name:15s}  val={sc:.4f} ({delta:+.4f})  picks={picks}/{total_items} ({picks*100/total_items:.0f}%)",
              flush=True)
        if sc > best_sc:
            best_name, best_sc, best_fn = name, sc, fn

    print(f"\n  BEST: {best_name}  val={best_sc:.4f}", flush=True)

    # Generate test submissions for bio_long_100 and best rule
    SUB.mkdir(exist_ok=True)
    submitted = set()
    for name, fn in [("bio_long_100", fn_100), (best_name, best_fn)]:
        if name in submitted:
            continue
        submitted.add(name)
        preds = [build_row_pred(cr, br, fn, crit_index) for cr, br in zip(test_cache, test_bio)]
        out = SUB / f"submission_v50_{name}.csv"
        with open(out, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, quoting=csv.QUOTE_ALL)
            w.writerow(["id", "eligibility_criteria", "structured"])
            for r, p in zip(test, preds):
                w.writerow([r["id"], r["text"], serialize_triples(p)])
        n = sum(len(p) for p in preds)
        print(f"  Wrote {out}  ({n} triples)", flush=True)

    print("\n=== DONE ===", flush=True)


if __name__ == "__main__":
    main()
