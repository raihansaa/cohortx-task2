"""Merge LoRA adapter into base BioMistral model on CPU.

The full fp16 model is ~14 GB so it must be merged on CPU, not GPU.
Run this after train_qlora_biomistral.py finishes training.
"""
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
ADAPTER_DIR = ART / "biomistral_qlora" / "final_adapter"
MERGED_DIR = ART / "biomistral_merged"
MODEL_NAME = "BioMistral/BioMistral-7B"


def main():
    if not ADAPTER_DIR.exists():
        print(f"ERROR: {ADAPTER_DIR} not found. Run train_qlora_biomistral.py first.")
        return

    print("--- Merging LoRA weights into base model (CPU, ~14 GB RAM) ---", flush=True)

    print("  Loading tokenizer...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)

    print("  Loading base model on CPU (this takes a few minutes)...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True,
    )

    print("  Loading LoRA adapter...", flush=True)
    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_DIR),
        device_map="cpu",
    )

    print("  Merging weights...", flush=True)
    model = model.merge_and_unload()

    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(MERGED_DIR))
    tokenizer.save_pretrained(str(MERGED_DIR))

    print(f"\n  Merged model saved to {MERGED_DIR}", flush=True)
    print(f"  Next: python convert_to_gguf.py", flush=True)


if __name__ == "__main__":
    main()
