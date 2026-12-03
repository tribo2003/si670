"""Shared evaluation. Every model, Jesse's and Bonnie's, is scored by these functions.

In a model notebook, after common.save_predictions(...) has written the val and test files:

    import evaluation as ev
    ev.report("DistilBERT", "val")    # one model in detail
    ev.report("DistilBERT", "test")
    ev.compare("test")                # every model with predictions so far, plus the baselines

Tables and figures are shown in the notebook; nothing is written to disk.

What is computed, the same way for every model:
- macro-F1 and accuracy from the argmax of the probabilities, log loss, calibration error (ECE)
- A-vs-B accuracy on the votes that had a winner (ties left out), comparable to binary benchmarks
- 95% bootstrap intervals; every model gets the same resamples, so differences are paired
- on test: log loss after temperature scaling fitted on the model's own validation predictions
- per-class precision / recall / F1, confusion matrices, reliability diagrams
- subgroups: same provider, new model, repeated prompt, is_code, task tag, language, prompt length
- two reference points: the majority class, and a Bradley-Terry style model that only knows
  model names (the idea behind the Arena leaderboard, the "existing work" in the proposal)
"""
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Markdown, display
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from common import (CATEGORY_COLUMNS, CLASS_NAMES, CLASS_WEIGHTS, LABELS, PRED_DIR, PROB_COLUMNS, SEED,
                    ab_correct, is_better, load_split, sample_settings, score)

METRICS = ["macro_f1", "log_loss", "accuracy", "ab_accuracy"]  # column order of the bootstrap draws
BASELINES = ["Baseline_majority", "Baseline_BradleyTerry"]


# ---------------------------------------------------------------- data and predictions

@cache
def truth(split):
    return load_split(split)


def read_predictions(model, split):
    """Probabilities from predictions/<model>_<split>.csv, in the row order of load_split(split)."""
    path = PRED_DIR / f"{model}_{split}.csv"
    df = truth(split)
    pred = pd.read_csv(path, dtype={"row_id": str})
    missing = {"row_id", *PROB_COLUMNS} - set(pred.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns {sorted(missing)}")
    if pred["row_id"].duplicated().any():
        raise ValueError(f"{path.name} has duplicated row_ids")
    if set(pred["row_id"]) != set(df["row_id"]):
        n_missing = len(set(df["row_id"]) - set(pred["row_id"]))
        n_extra = len(set(pred["row_id"]) - set(df["row_id"]))
        raise ValueError(f"{path.name}: {n_missing} rows missing, {n_extra} unknown row_ids. "
                         f"Predict every row of load_split('{split}').")
    probs = pred.set_index("row_id").loc[df["row_id"], PROB_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(probs).all() or (probs < 0).any() or not np.allclose(probs.sum(1), 1, atol=1e-3):
        raise ValueError(f"{path.name}: probabilities must be finite, non-negative and sum to 1")
    return probs / probs.sum(axis=1, keepdims=True)


def available_models(split):
    return sorted(p.stem.removesuffix(f"_{split}") for p in PRED_DIR.glob(f"*_{split}.csv"))


@cache
def baselines(split):
    """Majority class and a name-only Bradley-Terry model, both fit on train and tuned on val.

    The Bradley-Terry baseline is a multinomial logistic regression on
    one-hot(model A) - one-hot(model B): one strength per model name plus a tie
    intercept, with no prompt and no attributes. A model never seen in training gets
    all zeros, i.e. average strength. It is tuned with the same protocol as every model.
    """
    train, val, df = load_split("train"), truth("val"), truth(split)
    original = train[~train["swapped"]]
    prior = np.bincount(original["label"], minlength=len(LABELS)) / len(original)

    names = sorted(set(train["model_a"]) | set(train["model_b"]))

    def design(d):
        a = pd.get_dummies(pd.Categorical(d["model_a"], categories=names)).to_numpy(float)
        b = pd.get_dummies(pd.Categorical(d["model_b"], categories=names)).to_numpy(float)
        return a - b

    best, chosen = None, None
    for params in sample_settings({"C": [0.1, 1.0, 10.0], "class_weight": CLASS_WEIGHTS}):
        model = LogisticRegression(**params, max_iter=1000, random_state=SEED)
        model.fit(design(train), train["label"])
        val_scores = score(val["label"], model.predict_proba(design(val)))
        if is_better(val_scores, best):
            best, chosen = val_scores, model
    return {"Baseline_majority": np.tile(prior, (len(df), 1)),
            "Baseline_BradleyTerry": chosen.predict_proba(design(df))}


def collect(split, models=None):
    """Baselines first, then the requested models (default: everything in predictions/)."""
    models = available_models(split) if models is None else models
    return {**baselines(split), **{m: read_predictions(m, split) for m in models}}


# ---------------------------------------------------------------- metrics

def fit_temperature(probs, y):
    """One scalar T so that softmax(log p / T) has the lowest log loss on (probs, y).

    Dividing every log-probability by the same T never changes the argmax, so macro-F1
    and accuracy stay the same; only how confident the probabilities are changes.
    """
    logp = np.log(np.clip(probs, 1e-12, 1))

    def nll(log_t):
        return -np.log(apply_temperature_logp(logp, np.exp(log_t))[np.arange(len(y)), y] + 1e-12).mean()

    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def apply_temperature_logp(logp, t):
    z = logp / t
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def apply_temperature(probs, t):
    return apply_temperature_logp(np.log(np.clip(probs, 1e-12, 1)), t)


def ece(y, probs, bins=10):
    """Expected calibration error of the top class: average |accuracy - confidence| over 10 bins."""
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    which = np.minimum((confidence * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        in_bin = which == b
        if in_bin.any():
            total += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return total


def macro_f1_fast(y, pred):
    # same as sklearn's macro F1, but fast enough to run 1000 times per model
    counts = np.bincount(y * 3 + pred, minlength=9).reshape(3, 3)
    tp = np.diag(counts)
    precision = tp / np.maximum(counts.sum(axis=0), 1)
    recall = tp / np.maximum(counts.sum(axis=1), 1)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0)
    return f1.mean()


def bootstrap(y, all_probs, n_boot=1000):
    """Resample rows with replacement; every model gets the same resamples (paired)."""
    rng = np.random.default_rng(SEED)
    pred = {name: p.argmax(1) for name, p in all_probs.items()}
    row_loss = {name: -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)) for name, p in all_probs.items()}
    ab_row = {name: ab_correct(y, p)[0] for name, p in all_probs.items()}  # counted on rows with a winner
    decisive = y < 2
    draws = {name: np.zeros((n_boot, len(METRICS))) for name in all_probs}
    for b in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        kept = i[decisive[i]]
        for name in all_probs:
            draws[name][b] = [macro_f1_fast(y[i], pred[name][i]), row_loss[name][i].mean(),
                              (pred[name][i] == y[i]).mean(), ab_row[name][kept].mean()]
    return draws


def summary_table(split, all_probs, draws):
    y = truth(split)["label"].to_numpy()
    rows = []
    for name, p in all_probs.items():
        row = {"model": name, **score(y, p), "ece": ece(y, p)}
        for k, metric in enumerate(METRICS):
            row[f"{metric}_low"], row[f"{metric}_high"] = np.percentile(draws[name][:, k], [2.5, 97.5])
        if split == "test":
            val_probs = baselines("val")[name] if name in BASELINES else _val_probs(name)
            if val_probs is not None:
                t = fit_temperature(val_probs, truth("val")["label"].to_numpy())
                calibrated = apply_temperature(p, t)
                row.update({"temperature": t, "log_loss_calibrated": score(y, calibrated)["log_loss"],
                            "ece_calibrated": ece(y, calibrated)})
        rows.append(row)
    order = ["model", "macro_f1", "macro_f1_low", "macro_f1_high", "log_loss", "log_loss_low", "log_loss_high",
             "accuracy", "accuracy_low", "accuracy_high", "ab_accuracy", "ab_accuracy_low", "ab_accuracy_high",
             "ece", "temperature", "log_loss_calibrated", "ece_calibrated"]
    table = pd.DataFrame(rows)
    return table[[c for c in order if c in table]].sort_values("macro_f1", ascending=False, ignore_index=True)


def _val_probs(name):
    try:
        return read_predictions(name, "val")
    except FileNotFoundError:
        return None


def per_class_table(y, all_probs):
    rows = []
    for name, p in all_probs.items():
        pred = p.argmax(1)
        precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
        for k, cls in enumerate(CLASS_NAMES):
            rows.append({"model": name, "class": cls, "precision": precision[k], "recall": recall[k],
                         "f1": f1[k], "support": support[k], "predicted_share": (pred == k).mean()})
    return pd.DataFrame(rows)


def subgroup_masks(df):
    """(dimension, group, boolean mask) for every breakdown in the report."""
    yield "all", "all", np.ones(len(df), dtype=bool)
    for col, dim in [("feat_same_provider", "same_provider"), ("new_model", "new_model"),
                     ("prompt_in_train", "prompt_in_train"), ("is_code", "is_code")]:
        values = df[col].astype(bool).to_numpy()
        yield dim, "yes", values
        yield dim, "no", ~values
    # task tags overlap, so these groups don't add up to the split size
    for col in CATEGORY_COLUMNS:
        yield "category", col.removeprefix("cat_"), df[col].to_numpy()
    yield "category", "none", ~df[CATEGORY_COLUMNS].any(axis=1).to_numpy()
    for lang in df["language_group"].value_counts().index:
        yield "language", lang, (df["language_group"] == lang).to_numpy()
    bins = pd.cut(df["prompt_chars"], [0, 100, 300, 1000, 3000, np.inf],
                  labels=["<100", "100-300", "300-1k", "1k-3k", ">3k"])
    for label in bins.cat.categories:
        yield "prompt_chars", label, (bins == label).to_numpy()


def subgroup_table(split, all_probs):
    df = truth(split)
    y = df["label"].to_numpy()
    rows = []
    for dim, group, mask in subgroup_masks(df):
        if mask.sum() == 0:
            continue
        for name, p in all_probs.items():
            rows.append({"dimension": dim, "group": group, "model": name, "n": int(mask.sum()),
                         "tie_share": (y[mask] == 2).mean(), **score(y[mask], p[mask])})
    return pd.DataFrame(rows)


def paired_differences(split, all_probs, draws, reference):
    y = truth(split)["label"].to_numpy()
    ref_point = score(y, all_probs[reference])
    rows = []
    for name, p in all_probs.items():
        if name == reference:
            continue
        point = score(y, p)
        d = draws[name] - draws[reference]
        row = {"model": name, "reference": reference}
        for k, metric in enumerate(METRICS):
            low, high = np.percentile(d[:, k], [2.5, 97.5])
            row.update({f"{metric}_diff": point[metric] - ref_point[metric],
                        f"{metric}_diff_low": low, f"{metric}_diff_high": high})
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- display

def _show(table, title):
    display(Markdown(f"**{title}**"))
    display(table.round(4))


def plot_confusions(y, all_probs, title="Confusion matrices (each row sums to 1)"):
    n = len(all_probs)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows), squeeze=False)
    for ax, (name, p) in zip(axes.flat, all_probs.items()):
        cm = confusion_matrix(y, p.argmax(1), labels=LABELS, normalize="true")
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, cbar=False,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
        ax.set(title=name, xlabel="predicted", ylabel="actual")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_reliability(y, all_probs, bins=10):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for name, p in all_probs.items():
        if name == "Baseline_majority":
            continue  # a single constant confidence, not a curve
        confidence, correct = p.max(1), p.argmax(1) == y
        which = np.minimum((confidence * bins).astype(int), bins - 1)
        frame = pd.DataFrame({"bin": which, "confidence": confidence, "correct": correct})
        curve = frame.groupby("bin").agg(confidence=("confidence", "mean"), accuracy=("correct", "mean"),
                                         n=("correct", "size"))
        curve = curve[curve["n"] >= 30]
        ax.plot(curve["confidence"], curve["accuracy"], "o-", label=name)
    ax.set(xlabel="predicted probability of the chosen class", ylabel="share correct",
           xlim=(0.3, 1), ylim=(0.2, 1), title="Reliability diagram (bins with n >= 30)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def plot_comparison(summary):
    summary = summary.sort_values("macro_f1")
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.5 * len(summary) + 2))
    for ax, metric, title in [(axes[0], "macro_f1", "Macro-F1 (higher is better)"),
                              (axes[1], "log_loss", "Log loss (lower is better)")]:
        err = [summary[metric] - summary[f"{metric}_low"], summary[f"{metric}_high"] - summary[metric]]
        ax.barh(summary["model"], summary[metric], xerr=err, color="steelblue", capsize=3)
        ax.set(title=title)
    if "log_loss_calibrated" in summary:
        axes[1].scatter(summary["log_loss_calibrated"], summary["model"], color="darkorange", zorder=3,
                        label="after temperature scaling")
        axes[1].legend(loc="lower right")
    axes[1].set_xlim(left=min(1.0, summary["log_loss"].min() - 0.02))
    axes[1].set_yticklabels([])
    fig.suptitle("95% bootstrap intervals")
    fig.tight_layout()
    plt.show()


def plot_subgroups(subgroups, dimension, metric="macro_f1"):
    part = subgroups[subgroups["dimension"] == dimension]
    table = part.pivot(index="group", columns="model", values=metric)
    sizes = part.drop_duplicates("group").set_index("group")["n"]
    table.index = [f"{g} (n={sizes[g]:,})" for g in table.index]
    # colour range from the real models, so the majority baseline doesn't wash out their differences
    others = table.drop(columns="Baseline_majority", errors="ignore")
    vmin = others.min().min() if not others.empty else None
    fig, ax = plt.subplots(figsize=(1.1 * len(table.columns) + 3, 0.45 * len(table) + 1.5))
    sns.heatmap(table, annot=True, fmt=".3f", cmap="viridis", cbar=False, vmin=vmin, ax=ax)
    ax.set(title=f"{metric} by {dimension}", xlabel="", ylabel="")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    plt.show()


# ---------------------------------------------------------------- reports

def report(model, split="test", n_boot=1000):
    """Everything about one model on one split, next to the two baselines."""
    y = truth(split)["label"].to_numpy()
    all_probs = {**baselines(split), model: read_predictions(model, split)}

    draws = bootstrap(y, all_probs, n_boot)
    summary = summary_table(split, all_probs, draws)
    _show(summary, f"{model} on {split}: overall scores with 95% bootstrap intervals")
    per_class = per_class_table(y, all_probs)
    _show(per_class[per_class["model"] == model].drop(columns="model"), f"{model} on {split}: per class")
    plot_confusions(y, all_probs, title=f"{split}: confusion matrices (rows sum to 1)")
    plot_reliability(y, all_probs)
    subgroups = subgroup_table(split, all_probs)
    mine = subgroups[subgroups["model"] == model].drop(columns="model")
    _show(mine, f"{model} on {split}: subgroups (tags overlap; check n before reading small groups)")
    for dim in ["language", "category"]:
        plot_subgroups(subgroups, dim)
    return {"summary": summary, "per_class": per_class, "subgroups": subgroups}


def compare(split="test", models=None, reference="DistilBERT", n_boot=1000):
    """All models side by side (default: every file in predictions/), plus the two baselines."""
    y = truth(split)["label"].to_numpy()
    all_probs = collect(split, models)

    draws = bootstrap(y, all_probs, n_boot)
    summary = summary_table(split, all_probs, draws)
    _show(summary, f"All models on {split}")
    plot_comparison(summary)

    diffs = None
    if reference in all_probs:
        diffs = paired_differences(split, all_probs, draws, reference)
        _show(diffs, f"Difference from {reference} (paired bootstrap; an interval that excludes 0 is a real gap)")
    per_class = per_class_table(y, all_probs)
    _show(per_class.pivot(index="model", columns="class", values="f1").loc[summary["model"]],
          "F1 per class")
    plot_confusions(y, all_probs)
    plot_reliability(y, all_probs)
    subgroups = subgroup_table(split, all_probs)
    for dim in ["new_model", "same_provider", "prompt_in_train", "is_code", "prompt_chars", "language", "category"]:
        plot_subgroups(subgroups, dim)
    return {"summary": summary, "differences": diffs, "per_class": per_class, "subgroups": subgroups}
