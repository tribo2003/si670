"""Evaluate final test predictions from the chronological test split."""
from __future__ import annotations

from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss

from preprocessing import (CLASS_NAMES, LABELS, dump_json, load_evaluation_data,
                           normalized_labels, subgroup_indices, training_priors)


def read_predictions(path, test_labels):
    """Use the exact test row order returned by final_test_split."""
    table = pd.read_csv(path, keep_default_na=False)
    if set(table.columns) != {"y_pred", "y_test"} or not isinstance(table.index, pd.RangeIndex):
        raise ValueError(f"{path.name} must contain exactly y_pred and y_test")
    if len(table) != len(test_labels):
        raise ValueError(f"{path.name} has {len(table):,} rows. Expected {len(test_labels):,} test rows")
    if not np.array_equal(normalized_labels(table.y_test), test_labels):
        raise ValueError(f"{path.name} has y_test labels out of order or different from the shared test set")
    return normalized_labels(table.y_pred)


def read_probabilities(path, predictions):
    """Optional separate probability file, in the same order as the label file."""
    if not path.exists():
        return None
    expected = ["p_a", "p_b", "p_tie"]
    table = pd.read_csv(path, keep_default_na=False)
    if (set(table.columns) != set(expected) or len(table) != len(predictions)
            or not isinstance(table.index, pd.RangeIndex)):
        raise ValueError(f"{path.name} must have p_a,p_b,p_tie and one row per test prediction")
    probabilities = table[expected].to_numpy(dtype=float)
    totals = probabilities.sum(axis=1)
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any() or
            (probabilities > 1).any() or not np.allclose(totals, 1, atol=1e-5, rtol=0)):
        raise ValueError(f"{path.name} must have finite probabilities in [0,1] that sum to 1 on each row")
    if not np.array_equal(probabilities.argmax(axis=1), predictions):
        raise ValueError(f"{path.name} disagrees with y_pred. Check probability class order, row order and run version.")
    return probabilities / totals[:, None]


def scores(actual, predicted, probabilities=None):
    return {
        "n": len(actual),
        "macro_f1": float(f1_score(actual, predicted, labels=LABELS, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "log_loss": None if probabilities is None else float(log_loss(actual, probabilities, labels=LABELS)),
    }


def save_class_results(folder, actual, predicted):
    report = classification_report(
        actual, predicted, labels=LABELS, target_names=CLASS_NAMES, zero_division=0, output_dict=True
    )
    pd.DataFrame(report).T.to_csv(folder / "classification_report.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for axis, normalize, title in zip(axes, [None, "true"], ["Counts", "Proportion within actual class"]):
        matrix = confusion_matrix(actual, predicted, labels=LABELS, normalize=normalize)
        sns.heatmap(matrix, annot=True, fmt="d" if normalize is None else ".2f", cmap="Blues",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axis, cbar=False)
        axis.set(xlabel="Predicted", ylabel="Actual", title=title)
    fig.suptitle("Final test confusion matrices")
    fig.savefig(folder / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def save_subgroup_scores(folder, test, actual, predicted, probabilities):
    dimensions = ["same_provider", "any_unseen_train", "language", "category", "prompt_length_chars"]
    rows = []
    for dimension, group, positions in subgroup_indices(test, dimensions):
        group_probabilities = probabilities[positions] if probabilities is not None else None
        rows.append({"dimension": dimension, "group": str(group),
                     **scores(actual[positions], predicted[positions], group_probabilities)})
    pd.DataFrame(rows).to_csv(folder / "subgroup_metrics.csv", index=False)


def save_comparison(folder, comparison):
    comparison.to_csv(folder / "test_model_comparison.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    comparison.plot.bar(x="model", y=["macro_f1", "accuracy"], ax=axes[0], rot=30, ylim=(0, 1))
    comparison.dropna(subset=["log_loss"]).plot.bar(x="model", y="log_loss", ax=axes[1], rot=30, legend=False)
    axes[0].set(xlabel="", title="Classification scores")
    axes[1].set(xlabel="", title="Log loss (lower is better)")
    fig.suptitle("Shared final test set")
    fig.savefig(folder / "test_model_comparison.png", dpi=160)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent
    paths = sorted((root / "predictions").glob("*_prediction.csv"))
    if not paths:
        raise FileNotFoundError("Place final test *_prediction.csv files in predictions/ first")
    development, test, data_path = load_evaluation_data()
    actual = test.label.to_numpy(dtype=int)

    # Check each input before replacing any existing evaluation output.
    evaluated = []
    for path in paths:
        name = path.stem.removesuffix("_prediction")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError(f"Invalid model name in prediction filename: {name!r}")
        predicted = read_predictions(path, actual)
        probabilities = read_probabilities(path.with_name(f"{name}_probabilities.csv"), predicted)
        evaluated.append((name, predicted, probabilities))

    # One baseline for all models. Estimate class priors only from original development rows.
    priors = training_priors(development)
    baseline = scores(actual, np.full(len(actual), priors.argmax()), np.tile(priors, (len(actual), 1)))
    alignment_note = "Prediction length and y_test sequence are verified. Permutations among rows with the same label cannot be detected without row IDs."
    print(alignment_note)
    out = root / "outputs" / "test_evaluation"
    if out.is_symlink() or any((out / name).is_symlink() for name, _, _ in evaluated):
        raise ValueError("Evaluation output directories must not be symbolic links")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as staging:
        staging = Path(staging)
        comparison = [{"model": "Development majority baseline", **baseline}]
        for name, predicted, probabilities in evaluated:
            folder = staging / name
            folder.mkdir()
            result = scores(actual, predicted, probabilities)
            dump_json(folder / "test_metrics.json", result)
            save_class_results(folder, actual, predicted)
            save_subgroup_scores(folder, test, actual, predicted, probabilities)
            comparison.append({"model": name, **result})
            print(f"{name}: macro-F1={result['macro_f1']:.4f}, accuracy={result['accuracy']:.4f}")
        save_comparison(staging, pd.DataFrame(comparison))
        dump_json(staging / "test_evaluation_summary.json", {
            "source_dataset": str(data_path), "test_split": test.attrs["test_split"],
            "class_order": CLASS_NAMES, "alignment_check": alignment_note,
            "subgroup_note": "Subgroups can be small. Categories can overlap, so their counts need not sum to the test size.",
            "development_majority_baseline": baseline,
        })
        for item in staging.iterdir():
            destination = out / item.name
            if item.is_dir() and destination.exists():
                shutil.rmtree(destination)
            item.replace(destination)
        (out / "test_log_loss_comparison.png").unlink(missing_ok=True)  # Legacy standalone plot.
    print(f"Final test results: {out}")


if __name__ == "__main__":
    main()
