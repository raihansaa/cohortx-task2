"""QLoRA fine-tune BioMistral-7B on CohortX Task 2 training data.

After training, merge LoRA weights and export to GGUF for CPU inference.

"""
from __future__ import annotations
import json, re, os, sys
from pathlib import Path
from collections import Counter

import torch
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
    TrainingArguments, Trainer,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
OUTPUT_DIR = ART / "biomistral_qlora"
MERGED_DIR = ART / "biomistral_merged"

# BioMistral from HuggingFace (will download if not cached)
MODEL_NAME = "BioMistral/BioMistral-7B"

CRIT_RE = re.compile(r"^(Inclusion|Exclusion) Criterion (\d+)$")

# Output format: same as our inference pipeline
TRIPLE_SEP = " || "
FIELD_SEP = " ||| "


def load_jsonl(name):
    return [json.loads(l) for l in (ART / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def build_training_data():
    """Build training examples from challenge data."""
    from src.splitter import parse as split_sections

    train_rows = load_jsonl("train")
    val_rows = load_jsonl("val")
    all_rows = train_rows + val_rows  # Use ALL 100 rows for fine-tuning

    # Build gold predicate vocabulary for the system prompt
    gold_preds = Counter()
    for r in all_rows:
        for s, p, o in r["triples"]:
            if CRIT_RE.match(s):
                gold_preds[p] += 1
    top_preds = [p for p, _ in gold_preds.most_common(30)]
    vocab_str = ", ".join(f'"{v}"' for v in top_preds[:15])

    examples = []
    for r in all_rows:
        sec = split_sections(r["text"])
        by_label = {}
        for s, p, o in r["triples"]:
            if CRIT_RE.match(s):
                by_label.setdefault(s, []).append((p, o))

        for sec_name, key_prefix in [("inclusion", "Inclusion Criterion"),
                                     ("exclusion", "Exclusion Criterion")]:
            for i, text in enumerate(sec[sec_name], 1):
                label = f"{key_prefix} {i}"
                payload = by_label.get(label, [])
                if not payload:
                    continue

                # Format output
                output = TRIPLE_SEP.join(f"{rel}{FIELD_SEP}{obj}" for rel, obj in payload)

                # Build Mistral chat prompt
                system = (
                    f"You extract structured medical triples from a single clinical trial {sec_name} criterion. "
                    f'Output format: "relation1 ||| object1 || relation2 ||| object2" on ONE line. '
                    f"Common relations include: {vocab_str}. "
                    "Do NOT invent new relation names. Do NOT add explanations."
                )
                user = f"Criterion: {text}\nTriples:"

                # Mistral chat format
                prompt = f"<s>[INST] {system}\n\n{user} [/INST] {output}</s>"
                examples.append({"text": prompt})

    return examples, top_preds


def main():
    print("=" * 60, flush=True)
    print("QLoRA Fine-tuning BioMistral-7B for CohortX Task 2", flush=True)
    print("=" * 60, flush=True)

    # Build training data
    print("\n--- Building training data ---", flush=True)
    examples, top_preds = build_training_data()
    print(f"Training examples: {len(examples)}", flush=True)

    # Oversample multi-pair examples
    multi_pair = [e for e in examples if e["text"].count(" || ") >= 1]
    single_pair = [e for e in examples if e["text"].count(" || ") < 1]
    print(f"Single-pair: {len(single_pair)}, Multi-pair: {len(multi_pair)}", flush=True)

    
    oversampled = examples + multi_pair
    print(f"After 2x multi-pair oversampling: {len(oversampled)}", flush=True)

    dataset = Dataset.from_list(oversampled)

   
    print("\n--- Loading BioMistral-7B with 4-bit quantization ---", flush=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )

    model = prepare_model_for_kbit_training(model)

    # LoRA config
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / {total:,} ({trainable*100/total:.2f}%)", flush=True)

    # Tokenize dataset
    print("\n--- Tokenizing dataset ---", flush=True)
    MAX_SEQ_LEN = 512

    def tokenize_fn(example):
        tokens = tokenizer(
            example["text"],
            truncation=True,
            max_length=MAX_SEQ_LEN,
            padding=False,
        )
        tokens["labels"] = tokens["input_ids"][:]
        return tokens

    tokenized = dataset.map(tokenize_fn, remove_columns=["text"])
    print(f"Tokenized: {len(tokenized)} examples", flush=True)

    # Training config
    print("\n--- Starting training ---", flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        fp16=True,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
        seed=42,
        optim="paged_adamw_8bit",
    )

    def collate_fn(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attention_mask = []
        labels = []
        for x in batch:
            pad_len = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [tokenizer.pad_token_id] * pad_len)
            attention_mask.append(x["attention_mask"] + [0] * pad_len)
            labels.append(x["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attention_mask),
            "labels": torch.tensor(labels),
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=collate_fn,
    )

    trainer.train()

    # Save LoRA adapter
    print("\n--- Saving LoRA adapter ---", flush=True)
    model.save_pretrained(str(OUTPUT_DIR / "final_adapter"))
    tokenizer.save_pretrained(str(OUTPUT_DIR / "final_adapter"))
    print(f"Saved to {OUTPUT_DIR / 'final_adapter'}", flush=True)

   
    print("\n--- Merging LoRA weights into base model (CPU) ---", flush=True)

    
    del model, trainer
    torch.cuda.empty_cache()
    import gc; gc.collect()

    from peft import PeftModel

    # Load base model on CPU in fp16
    print("  Loading base model on CPU (this uses ~14 GB RAM)...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True,
    )

    # Load and merge LoRA adapter
    print("  Loading LoRA adapter...", flush=True)
    merged_model = PeftModel.from_pretrained(
        base_model,
        str(OUTPUT_DIR / "final_adapter"),
        device_map="cpu",
    )
    print("  Merging weights...", flush=True)
    merged_model = merged_model.merge_and_unload()

    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(MERGED_DIR))
    tokenizer.save_pretrained(str(MERGED_DIR))
    print(f"Merged model saved to {MERGED_DIR}", flush=True)

    print("\n=== TRAINING COMPLETE ===", flush=True)
    print(f"Next step: Convert to GGUF with:", flush=True)
    print(f"  python convert_to_gguf.py", flush=True)


if __name__ == "__main__":
    main()
