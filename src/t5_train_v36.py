"""Fine-tune flan-t5-base on v36 count-prompt oversampled data.

Reads artifacts/t5_v36_{train,val}.jsonl, saves to artifacts/t5_model_v36/.
Everything else identical to src.t5_train.
"""
from __future__ import annotations
import json, random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
MODEL_DIR = ART / "t5_model_v36"
MODEL_NAME = "google/flan-t5-base"
MAX_SRC = 256
MAX_TGT = 192
BATCH = 2
EPOCHS = 5
LR = 1e-4
SEED = 13

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


class TripleDataset(Dataset):
    def __init__(self, path, tok):
        self.items = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines()]
        self.tok = tok

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        x = self.tok(it["input"], truncation=True, max_length=MAX_SRC, padding="max_length", return_tensors="pt")
        y = self.tok(it["target"], truncation=True, max_length=MAX_TGT, padding="max_length", return_tensors="pt")
        labels = y["input_ids"].squeeze(0)
        labels[labels == self.tok.pad_token_id] = -100
        return {
            "input_ids": x["input_ids"].squeeze(0),
            "attention_mask": x["attention_mask"].squeeze(0),
            "labels": labels,
        }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
    train_ds = TripleDataset(ART / "t5_v36_train.jsonl", tok)
    val_ds = TripleDataset(ART / "t5_v36_val.jsonl", tok)
    print(f"train {len(train_ds)}  val {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH)

    optim = torch.optim.AdamW(model.parameters(), lr=LR)
    steps = EPOCHS * len(train_loader)
    sched = get_linear_schedule_with_warmup(optim, num_warmup_steps=int(0.05 * steps), num_training_steps=steps)

    import gc
    best_val = float("inf")
    MODEL_DIR.mkdir(exist_ok=True)
    for epoch in range(EPOCHS):
        gc.collect()
        model.train()
        tot = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            out.loss.backward()
            optim.step(); sched.step(); optim.zero_grad()
            tot += out.loss.item()
        model.eval()
        vloss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                vloss += model(**batch).loss.item()
        vloss /= len(val_loader)
        mark = ""
        if vloss < best_val:
            best_val = vloss
            model.save_pretrained(MODEL_DIR)
            tok.save_pretrained(MODEL_DIR)
            mark = " *"
        print(f"epoch {epoch+1}/{EPOCHS}  train_loss={tot/len(train_loader):.4f}  val_loss={vloss:.4f}{mark}", flush=True)
    print(f"best val_loss {best_val:.4f} saved -> {MODEL_DIR}")


if __name__ == "__main__":
    main()
