"""Constants and helpers shared by every script and notebook.

Anything that has to be identical across the models lives here: where the data is,
the label order, how a model is picked on the validation week, and the format of
the prediction files. preprocessing.py writes the data, the model_*.ipynb notebooks
read it, and evaluation.py scores what they write.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
DATA_DIR = ROOT / "data" / "processed"
PRED_DIR = ROOT / "predictions"
OUTPUT_DIR = ROOT / "outputs"
HF_CACHE = ROOT / ".si670-hf-cache" / "hub"

SEED = 670

# label 0 = model A preferred, 1 = model B preferred, 2 = tie (includes "both bad")
LABELS = [0, 1, 2]
CLASS_NAMES = ["A", "B", "tie"]
PROB_COLUMNS = ["p_a", "p_b", "p_tie"]

# Arena's prompt-level annotations -> one boolean column each.
# value = where the flag sits in the raw category_tag dict
CATEGORIES = {
    "cat_creative_writing": ("creative_writing_v0.1", "creative_writing"),
    "cat_complexity": ("criteria_v0.1", "complexity"),
    "cat_creativity": ("criteria_v0.1", "creativity"),
    "cat_domain_knowledge": ("criteria_v0.1", "domain_knowledge"),
    "cat_problem_solving": ("criteria_v0.1", "problem_solving"),
    "cat_real_world": ("criteria_v0.1", "real_world"),
    "cat_specificity": ("criteria_v0.1", "specificity"),
    "cat_technical_accuracy": ("criteria_v0.1", "technical_accuracy"),
    "cat_instruction_following": ("if_v0.1", "if"),
    "cat_math": ("math_v0.1", "math"),
}
CATEGORY_COLUMNS = list(CATEGORIES)

ATTRIBUTES = ["provider", "tier", "reasoning", "open_weight"]


def pretrained_path(checkpoint, revision, files):
    """Local folder of a pinned Hugging Face checkpoint, downloading only `files` the first time.

    Loading from the local folder (instead of the repo name) also stops transformers from
    fetching extra copies of the weights in the background.
    """
    from huggingface_hub import snapshot_download

    return snapshot_download(checkpoint, revision=revision, cache_dir=HF_CACHE, allow_patterns=files)


def load_split(split):
    """Read 'train', 'val' or 'test'. Train already includes the A/B-swapped copies."""
    path = DATA_DIR / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run preprocessing.py first")
    return pd.read_parquet(path)


def feature_columns(df):
    """The model-ready tabular features written by preprocessing.py."""
    return [c for c in df.columns if c.startswith("feat_")]


def load_embeddings(split, df):
    """Sentence embeddings from embeddings.py, in the same row order as load_split(split)."""
    path = DATA_DIR / f"embeddings_{split}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run embeddings.py first")
    saved = np.load(path)
    same_rows = (np.array_equal(saved["row_id"], df["row_id"].to_numpy(dtype=str))
                 and np.array_equal(saved["swapped"], df["swapped"].to_numpy()))
    if not same_rows:
        raise ValueError(f"{path.name} is out of date - rerun embeddings.py after preprocessing.py")
    return saved["embedding"]


def ab_correct(y_true, probs):
    """Per vote: did the side with the larger of p_a, p_b win? Plus a mask of votes with a winner.

    Only the masked rows count (ties are left out), which makes this comparable with binary
    A-vs-B benchmarks such as the WSDM Cup 2025.
    """
    y_true = np.asarray(y_true)
    picked = np.where(probs[:, 0] >= probs[:, 1], 0, 1)
    return picked == y_true, y_true < 2


def score(y_true, probs):
    """Macro-F1 and accuracy use the argmax class; log loss uses the probabilities;
    ab_accuracy is the A-vs-B accuracy on votes that had a winner (ties excluded)."""
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / probs.sum(axis=1, keepdims=True)  # float32 softmax output is off by ~1e-7
    pred = probs.argmax(axis=1)
    correct, decisive = ab_correct(y_true, probs)
    return {
        "macro_f1": f1_score(y_true, pred, labels=LABELS, average="macro", zero_division=0),
        "log_loss": log_loss(y_true, probs, labels=LABELS),
        "accuracy": accuracy_score(y_true, pred),
        "ab_accuracy": float(correct[decisive].mean()) if decisive.any() else float("nan"),
    }


def is_better(new, best):
    """Selection rule for every model: higher val macro-F1, ties broken by lower log loss."""
    if best is None:
        return True
    return (new["macro_f1"], -new["log_loss"]) > (best["macro_f1"], -best["log_loss"])


# Tuning protocol (README): every model's search space includes both of these.
CLASS_WEIGHTS = [None, "balanced"]


def sample_settings(space, n=None):
    """The settings a model is tuned on: one search, fixed in advance (README, "Tuning protocol").

    `space` maps each hyperparameter to its candidate values. With n=None every combination is
    tried (a grid); otherwise n combinations are drawn without replacement with a fixed seed
    (random search), so every rerun, and both of us, get exactly the same draw.
    """
    from sklearn.model_selection import ParameterGrid, ParameterSampler

    grid = list(ParameterGrid(space))
    if n is None or n >= len(grid):
        return grid
    return list(ParameterSampler(space, n_iter=n, random_state=SEED))


def output_dir(model_name):
    """outputs/<model_name>/, where a model keeps its tuning table, plots and saved weights."""
    out_dir = OUTPUT_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def save_predictions(model_name, split, df, probs):
    """Write predictions/<model_name>_<split>.csv with row_id, p_a, p_b, p_tie.

    This file is the only thing evaluation.py reads, so every model must go through here.
    """
    probs = np.asarray(probs, dtype=float)
    if probs.shape != (len(df), len(LABELS)):
        raise ValueError(f"expected {len(df)} x {len(LABELS)} probabilities, got {probs.shape}")
    if not np.allclose(probs.sum(axis=1), 1, atol=1e-4):
        raise ValueError("every row of probabilities has to sum to 1")
    out = pd.DataFrame(probs, columns=PROB_COLUMNS)
    out.insert(0, "row_id", df["row_id"].to_numpy())
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    path = PRED_DIR / f"{model_name}_{split}.csv"
    out.to_csv(path, index=False)
    print(f"saved {path}")
    return path
