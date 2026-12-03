"""Training code shared by the neural models (Transformer, DistilBERT, mDeBERTa-v3, and the BiGRU).

A model notebook supplies:
    encode(texts) -> list of token-id lists
    build_model(n_tabular, config) -> FusionClassifier around its own encoder
    its search space, the number of settings to try and the TrainConfig fields that stay fixed
and calls encode_splits(), search() and save_run() from here. Batching, the fusion head,
early stopping on the validation week, the tuning protocol and the saved outputs are the
same for every neural model.
"""
import json
import random
import time
from dataclasses import asdict, dataclass
from math import ceil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import get_linear_schedule_with_warmup

from common import (LABELS, SEED, feature_columns, is_better, output_dir, sample_settings, save_predictions,
                    score)


@dataclass
class TrainConfig:
    lr: float
    class_weight: str | None = None  # None or "balanced"
    head_lr: float | None = None     # learning rate of the new head; defaults to lr
    epochs: int = 3
    patience: int = 1                # epochs without a better val score before stopping
    batch_size: int = 32
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    dropout: float = 0.1
    layers: int | None = None        # architecture of models trained from scratch;
    width: int | None = None         # pretrained models ignore these two


class PretrainedEncoder(nn.Module):
    """Wraps a Hugging Face AutoModel so it returns the last hidden states."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.hidden_size = model.config.hidden_size

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


class FusionClassifier(nn.Module):
    """Mean-pooled prompt encoding, concatenated with the tabular features, then a small MLP.

    The prompt is the same for both sides, so it can't tell A from B by itself.
    The head is where the prompt meets the two models' attributes.
    """

    def __init__(self, encoder, n_tabular, dropout=0.1, hidden=256):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(encoder.hidden_size + n_tabular, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, len(LABELS)),
        )

    def forward(self, input_ids, attention_mask, tabular):
        hidden = self.encoder(input_ids, attention_mask)
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.head(torch.cat([pooled.float(), tabular], dim=1))


class EncodedSplit:
    """Token ids, tabular features and labels of one split, kept on the CPU until batching."""

    def __init__(self, ids, tabular, labels):
        self.ids = ids
        self.lengths = np.array([len(x) for x in ids])
        self.tabular = np.asarray(tabular, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self):
        return len(self.ids)

    def batch(self, idx, pad_id, device):
        width = self.lengths[idx].max()
        input_ids = np.full((len(idx), width), pad_id, dtype=np.int64)
        mask = np.zeros((len(idx), width), dtype=np.int64)
        for row, i in enumerate(idx):
            input_ids[row, :self.lengths[i]] = self.ids[i]
            mask[row, :self.lengths[i]] = 1
        arrays = (input_ids, mask, self.tabular[idx], self.labels[idx])
        return tuple(torch.from_numpy(a).to(device) for a in arrays)


def encode_prompts(prompts, encode):
    # swapped training rows repeat each prompt, so tokenize every distinct prompt once
    codes, unique_prompts = pd.factorize(prompts)
    encoded = encode(list(unique_prompts))
    return [encoded[c] for c in codes]


def train_batches(lengths, batch_size, rng):
    """Random batches of similar length (the idea behind Hugging Face's group_by_length).

    Shuffle, sort inside windows of 50 batches, cut into batches, shuffle the batches.
    Most prompts are short, so this removes most of the padding work.
    """
    order = rng.permutation(len(lengths))
    window = batch_size * 50
    batches = []
    for start in range(0, len(order), window):
        chunk = order[start:start + window]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        batches += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]


def autocast(device):
    # bf16 on recent NVIDIA GPUs is about twice as fast and needs no loss scaling; fp32 elsewhere
    enabled = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


@torch.no_grad()
def predict(model, data, pad_id, device, batch_size=128):
    model.eval()
    if device.type == "cuda":
        # Free the memory cached during training first. Without this, DeBERTa's first
        # evaluation after an epoch took ~95 s instead of ~4 s on our RTX 5090 (Windows):
        # the training cache plus large eval batches no longer fit on the GPU.
        torch.cuda.empty_cache()
    probs = np.zeros((len(data), len(LABELS)))
    order = np.argsort(data.lengths, kind="stable")
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        input_ids, mask, tabular, _ = data.batch(idx, pad_id, device)
        with autocast(device):
            logits = model(input_ids, mask, tabular)
        probs[idx] = torch.softmax(logits.float(), dim=1).cpu().numpy()
    return probs


def fit(model, train, val, config, pad_id, device):
    """Train with early stopping on the validation week; returns the best epoch's weights in place."""
    head_ids = {id(p) for p in model.head.parameters()}
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": config.lr},
        {"params": list(model.head.parameters()), "lr": config.head_lr or config.lr},
    ], weight_decay=config.weight_decay)
    total_steps = ceil(len(train) / config.batch_size) * config.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(config.warmup_ratio * total_steps), total_steps)

    weight = None
    if config.class_weight == "balanced":  # same formula as sklearn's class_weight="balanced"
        counts = np.bincount(train.labels, minlength=len(LABELS))
        weight = torch.tensor(len(train) / (len(LABELS) * counts), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)

    rng = np.random.default_rng(SEED)
    best, best_state, bad_epochs, history = None, None, 0, []
    for epoch in range(1, config.epochs + 1):
        model.train()
        start, running = time.time(), torch.zeros((), device=device)
        batches = train_batches(train.lengths, config.batch_size, rng)
        for step, idx in enumerate(batches, 1):
            input_ids, mask, tabular, labels = train.batch(idx, pad_id, device)
            with autocast(device):
                logits = model(input_ids, mask, tabular)
            loss = loss_fn(logits.float(), labels)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.detach()
            if step % 1000 == 0:
                print(f"    step {step}/{len(batches)}  loss {running.item() / step:.4f}", flush=True)

        val_scores = score(val.labels, predict(model, val, pad_id, device))
        history.append({"epoch": epoch, "train_loss": running.item() / len(batches),
                        **{f"val_{k}": v for k, v in val_scores.items()},
                        "minutes": (time.time() - start) / 60})
        print(f"  epoch {epoch}: train loss {history[-1]['train_loss']:.4f}  "
              f"val macro-F1 {val_scores['macro_f1']:.4f}  val log loss {val_scores['log_loss']:.4f}  "
              f"({history[-1]['minutes']:.1f} min)", flush=True)
        if is_better(val_scores, best):
            best, bad_epochs = val_scores, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= config.patience:
                break
    model.load_state_dict(best_state)
    return best, history


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def encode_splits(splits, encode):
    """Tokenize every split once and pair the ids with the shared tabular features and labels."""
    cols = feature_columns(splits["train"])
    return {name: EncodedSplit(encode_prompts(df["prompt"], encode), df[cols].to_numpy(), df["label"].to_numpy())
            for name, df in splits.items()}


def tune(grid, build_model, data, pad_id, device):
    """Train every setting in `grid` with early stopping; keep the one with the best val score.

    Returns (history, best_model, best_config, best_val_scores). The history has one row per
    (setting, epoch), which is what the learning-curve plots use.
    """
    n_tabular = data["train"].tabular.shape[1]
    history, best, best_model, best_config = [], None, None, None
    for i, config in enumerate(grid):
        print(f"setting {i}: {config}", flush=True)
        set_seed(SEED)
        model = build_model(n_tabular, config).to(device)
        val_scores, curve = fit(model, data["train"], data["val"], config, pad_id, device)
        history += [{"setting": i, **asdict(config), **row} for row in curve]
        if is_better(val_scores, best):
            best, best_config = val_scores, config
            best_model = model.cpu()  # keep the winner off the GPU while the next setting trains
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    history = pd.DataFrame(history)
    history["class_weight"] = history["class_weight"].fillna("none")
    return history, best_model.to(device), best_config, best


def search(space, n_trials, settings, build_model, data, pad_id, device):
    """The tuning protocol shared by every model in the project (README, "Tuning protocol").

    One search over `space` (hyperparameter -> candidate values, always including class_weight):
    every combination when n_trials is None, otherwise n_trials combinations drawn at random with
    a fixed seed (common.sample_settings). `settings` holds the TrainConfig fields that stay fixed.
    Each setting trains with early stopping on the validation week; the best one is returned.
    """
    grid = [TrainConfig(**settings, **params) for params in sample_settings(space, n_trials)]
    print(f"{len(grid)} settings to try", flush=True)
    return tune(grid, build_model, data, pad_id, device)


def plot_tuning(history):
    """Validation macro-F1 and log loss after every epoch, one line per setting."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    varied = [k for k in ["batch_size", "layers", "width", "dropout"] if history[k].nunique() > 1]
    for _, run in history.groupby("setting"):
        label = f"lr={run['lr'].iloc[0]:g}, {run['class_weight'].iloc[0]}"
        label += "".join(f", {k}={run[k].iloc[0]:g}" for k in varied)  # only the knobs that were searched
        axes[0].plot(run["epoch"], run["train_loss"], "o-", label=label)
        axes[1].plot(run["epoch"], run["val_macro_f1"], "o-", label=label)
        axes[2].plot(run["epoch"], run["val_log_loss"], "o-", label=label)
    axes[0].set(xlabel="epoch", ylabel="training loss (class-weighted if balanced)")
    axes[1].set(xlabel="epoch", ylabel="val macro-F1")
    axes[2].set(xlabel="epoch", ylabel="val log loss")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def length_summary(data, max_len):
    """Token counts per split and how many prompts hit the length limit."""
    rows = []
    for name, split in data.items():
        lengths = split.lengths
        rows.append({"split": name, "median_tokens": np.median(lengths), "p95_tokens": np.percentile(lengths, 95),
                     "truncated_share": (lengths >= max_len).mean()})
    return pd.DataFrame(rows)


def tokens_by_language(train, encode, max_len, per_language=300):
    """Tokens per 100 characters and truncation share by language, on up to 300 training prompts each.

    A tokenizer that cuts a language into many small pieces fits less of the prompt into max_len
    and usually represents that language less well.
    """
    votes = train[~train["swapped"]]
    sample = votes.groupby("language_group").head(per_language)
    ids = encode(sample["prompt"].tolist())
    table = pd.DataFrame({"language": sample["language_group"].to_numpy(), "tokens": [len(x) for x in ids],
                          "chars": sample["prompt_chars"].to_numpy(), "truncated": [len(x) >= max_len for x in ids]})
    table = table.groupby("language").agg(prompts=("tokens", "size"), tokens=("tokens", "sum"),
                                          chars=("chars", "sum"), truncated_share=("truncated", "mean"))
    table["tokens_per_100_chars"] = 100 * table["tokens"] / table["chars"]
    return table[["prompts", "tokens_per_100_chars", "truncated_share"]].sort_values("tokens_per_100_chars")


def save_run(name, model, config, best, history, splits, data, pad_id, device):
    """Save what every model saves: the tuning history, val/test predictions and best.json.

    The test split is predicted here for the first and only time, after the setting is fixed.
    """
    out_dir = output_dir(name)
    history.to_csv(out_dir / "tuning.csv", index=False)
    for split in ["val", "test"]:
        save_predictions(name, split, splits[split], predict(model, data[split], pad_id, device))
    with open(out_dir / "best.json", "w") as f:
        json.dump({"model": name, "config": asdict(config), "val_scores": best,
                   "n_parameters": sum(p.numel() for p in model.parameters()),
                   "n_train_rows": len(splits["train"]), "device": str(device)}, f, indent=2)
