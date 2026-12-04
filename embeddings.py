"""Sentence embeddings of every prompt, computed once for the classical models.

    python embeddings.py

Uses paraphrase-multilingual-MiniLM-L12-v2 (frozen, 384 dimensions, 50+ languages)
with mean pooling over tokens, which is how sentence-transformers runs this model.
Writes data/processed/embeddings_{train,val,test}.npz in the same row order as the
parquet files; read them back with common.load_embeddings(split, df).
"""
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from common import DATA_DIR, load_split, pretrained_path
from finalProject.neural_common import pick_device

CHECKPOINT = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "sentencepiece.bpe.model"]
MAX_LEN = 256  # median prompt is 23 tokens; only 6% are longer than this and get cut


@torch.no_grad()
def embed(texts, tokenizer, model, device, batch_size=256):
    # sort by length so each batch needs little padding, then put rows back in order
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        idx = order[start:start + batch_size]
        batch = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                          max_length=MAX_LEN, return_tensors="pt").to(device)
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        out[idx] = ((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy()
    return out


def main():
    device = pick_device("auto")
    path = pretrained_path(CHECKPOINT, REVISION, FILES)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path).to(device).eval()

    for split in ["train", "val", "test"]:
        df = load_split(split)
        # swapped training rows repeat a prompt, so embed each distinct prompt once
        codes, unique_prompts = pd.factorize(df["prompt"])
        vectors = embed(list(unique_prompts), tokenizer, model, device)[codes]
        np.savez(DATA_DIR / f"embeddings_{split}.npz", embedding=vectors,
                 row_id=df["row_id"].to_numpy(dtype=str), swapped=df["swapped"].to_numpy())
        print(f"{split}: {len(unique_prompts):,} distinct prompts -> {vectors.shape}")


if __name__ == "__main__":
    main()
