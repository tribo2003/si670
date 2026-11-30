"""Train a bidirectional GRU from scratch using the complete BiGRU CSV inputs.

All chunks contribute to one vote-level prediction. Tuning and validation reports
are local to this script. Run directly without command-line arguments.
"""
from __future__ import annotations

from pathlib import Path
import os
import random
import shutil
from tempfile import TemporaryDirectory

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.checkpoint import checkpoint
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score, log_loss,
    precision_recall_curve, roc_curve, roc_auc_score, average_precision_score,
)

from preprocessing import (
    CLASS_NAMES, LABELS, GRUData, balanced_class_weights, dump_json,
    final_test_split, load_model_data, prepare_gru_training, subgroup_indices,
    temporal_validation_folds, training_priors, validation_audit,
)

def score_probabilities(y, probabilities):
    pred = probabilities.argmax(axis=1)
    return {"macro_f1": float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)),
            "log_loss": float(log_loss(y, probabilities, labels=LABELS)),
            "accuracy": float(accuracy_score(y, pred))}


def save_validation_analysis(frame, probabilities, baseline, folder):
    """Only CV validation predictions enter these plots; no test metrics here."""
    folder.mkdir(parents=True, exist_ok=True)
    y = frame.label.to_numpy(dtype=int)
    pred = probabilities.argmax(axis=1)
    pd.DataFrame(classification_report(y, pred, labels=LABELS, target_names=CLASS_NAMES,
                                      zero_division=0, output_dict=True)).T.to_csv(folder / "classification_report.csv")
    for normalize, name in [(None, "confusion_counts"), ("true", "confusion_normalized")]:
        cm = confusion_matrix(y, pred, labels=LABELS, normalize=normalize)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d" if normalize is None else ".3f", cmap="Blues",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title("CV validation only")
        plt.tight_layout()
        plt.savefig(folder / f"{name}.png", dpi=160)
        plt.close()
    for curve in ["roc", "precision_recall"]:
        plt.figure(figsize=(7, 6))
        for k, name in enumerate(CLASS_NAMES):
            binary = y == k
            if len(np.unique(binary)) < 2:
                continue
            if curve == "roc":
                x, z, _ = roc_curve(binary, probabilities[:, k])
                plt.plot(x, z, label=f"{name}: AUC={roc_auc_score(binary, probabilities[:, k]):.3f}")
            else:
                precision, recall, _ = precision_recall_curve(binary, probabilities[:, k])
                plt.plot(recall, precision, label=f"{name}: AP={average_precision_score(binary, probabilities[:, k]):.3f}")
        plt.xlabel("False positive rate" if curve == "roc" else "Recall")
        plt.ylabel("True positive rate" if curve == "roc" else "Precision")
        plt.title("CV validation only")
        plt.legend()
        plt.tight_layout()
        plt.savefig(folder / f"{curve}.png", dpi=160)
        plt.close()
    rows = []
    dimensions = ["fold_id", "language", "is_code", "same_provider", "same_tier",
                  "any_unseen_train", "category", "prompt_length_chars"]
    for dimension, group, idx in subgroup_indices(frame, dimensions):
        rows.append({"dimension": dimension, "group": str(group), "n": len(idx),
                     **score_probabilities(y[idx], probabilities[idx])})
    subgroup = pd.DataFrame(rows)
    subgroup.to_csv(folder / "subgroup_metrics.csv", index=False)
    for dimension in ["fold_id", "same_provider", "is_code", "any_unseen_train", "category", "language", "prompt_length_chars"]:
        part = subgroup[(subgroup.dimension == dimension) & subgroup.n.ge(30)].nlargest(20, "n")
        if part.empty:
            continue
        plt.figure(figsize=(9, max(4, len(part) * .3)))
        sns.barplot(data=part, x="macro_f1", y="group", color="steelblue")
        plt.xlim(0, 1)
        plt.title(f"CV validation: {dimension} (n >= 30)")
        plt.tight_layout()
        plt.savefig(folder / f"subgroup_{dimension}.png", dpi=160, bbox_inches="tight")
        plt.close()
    confidence = probabilities.max(axis=1)
    calibration = pd.DataFrame({"confidence": confidence, "correct": pred == y,
                                "bin": np.minimum((confidence * 10).astype(int), 9)}).groupby("bin").agg(
                                    confidence=("confidence", "mean"), accuracy=("correct", "mean"), n=("correct", "size"))
    plt.figure(figsize=(6, 6))
    plt.plot(calibration.confidence, calibration.accuracy, "o-")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("Confidence")
    plt.ylabel("Observed accuracy")
    plt.title("CV validation calibration")
    plt.tight_layout()
    plt.savefig(folder / "calibration.png", dpi=160)
    plt.close()
    dump_json(folder / "summary.json", {"stage": "validation", "selected_model": score_probabilities(y, probabilities),
                                       "fold_training_prior_baseline": score_probabilities(y, baseline),
                                       "note": "Selected using these CV folds; not an unbiased final test estimate"})



def seed_training():
    random.seed(670)
    np.random.seed(670)
    torch.manual_seed(670)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(670)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class BiGRUClassifier(nn.Module):
    def __init__(self, tabular_dimensions, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(259, 64, padding_idx=0)
        self.gru = nn.GRU(64, hidden_size, batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2 + tabular_dimensions, 64),
            nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 3),
        )

    def encode_chunks(self, ids, lengths):
        embedded = self.embedding(ids)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return torch.cat([hidden[-2], hidden[-1]], dim=1)

    def forward(self, data, positions):
        device = self.embedding.weight.device
        totals = torch.zeros(len(positions), self.gru.hidden_size * 2, device=device)
        weights = torch.zeros(len(positions), device=device)
        # Recompute chunk activations during backward for unusually long batches.
        # This keeps every chunk while reducing stored intermediate tensors.
        recompute = self.training and data.batch_cost[positions].sum() > 8192
        for ids, lengths, rows, counts in data.chunk_batches(positions):
            ids = torch.as_tensor(ids, device=device)
            lengths = torch.as_tensor(lengths)
            rows = torch.as_tensor(rows, dtype=torch.long, device=device)
            counts = torch.as_tensor(counts, device=device)
            if recompute:
                encoded = checkpoint(self.encode_chunks, ids, lengths, use_reentrant=False)
            else:
                encoded = self.encode_chunks(ids, lengths)
            totals = totals.index_add(0, rows, encoded * counts[:, None])
            weights = weights.index_add(0, rows, counts)
        pooled = totals / weights[:, None]
        tabular = torch.as_tensor(data.tabular[positions], device=device)
        return self.classifier(torch.cat([pooled, tabular], dim=1))


def predict_probabilities(model, data):
    model.eval()
    probabilities = np.empty((len(data.targets), 3), dtype=np.float32)
    with torch.no_grad():
        for positions in data.batches():
            probabilities[positions] = model(data, positions).softmax(dim=1).cpu().numpy()
    if not np.isfinite(probabilities).all():
        raise RuntimeError("GRU produced invalid probabilities")
    return probabilities


def fit_model(training, validation, hidden_size, weight, device, epochs=12):
    seed_training()
    model = BiGRUClassifier(training.tabular.shape[1], hidden_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    class_weights = None
    if weight == "balanced":
        class_weights = torch.as_tensor(balanced_class_weights(training.targets), device=device)
    history, best_state, best_probability = [], None, None
    best_key, best_epoch, stale = (-np.inf, -np.inf), 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        loss_total, weight_total = 0.0, 0.0
        for positions in training.batches(shuffle=True, seed=670 + epoch):
            targets = torch.as_tensor(training.targets[positions], device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(training, positions)
            loss_sum = nn.functional.cross_entropy(logits, targets, weight=class_weights, reduction="sum")
            denominator = len(positions) if class_weights is None else class_weights[targets].sum()
            loss = loss_sum / denominator
            if not torch.isfinite(loss):
                raise RuntimeError("GRU training loss is nonfinite")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_total += float(loss_sum.detach().cpu())
            weight_total += float(denominator)
        record = {"epoch": epoch, "training_weighted_loss": loss_total / weight_total}
        if validation is None:
            history.append(record)
            print(f"Final fit epoch {epoch}/{epochs}: loss={record['training_weighted_loss']:.4f}")
            continue
        probabilities = predict_probabilities(model, validation)
        scores = score_probabilities(validation.targets, probabilities)
        record.update({f"validation_{name}": value for name, value in scores.items()})
        history.append(record)
        print(f"  epoch {epoch}: validation macro-F1={scores['macro_f1']:.4f}, log loss={scores['log_loss']:.4f}")
        key = (scores["macro_f1"], -scores["log_loss"])
        if key > best_key:
            best_key, best_epoch, stale = key, epoch, 0
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            best_probability = probabilities.copy()
        else:
            stale += 1
        if stale >= 3:
            break
    if validation is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, best_probability, history


def save_learning_curves(history, hidden_size, weight, out):
    chosen = history[(history.hidden_size == hidden_size) & (history.class_weight == weight)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for (fold, part), axis in zip(chosen.groupby("fold_id"), axes.flat):
        axis.plot(part.epoch, part.training_weighted_loss, label="Training weighted loss")
        axis.plot(part.epoch, part.validation_log_loss, label="Validation log loss")
        axis.set(title=f"CV fold {fold}", xlabel="Epoch", ylabel="Loss")
        axis.legend()
    fig.savefig(out / "validation_learning_curves.png", dpi=160)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    for fold, part in chosen.groupby("fold_id"):
        axis.plot(part.epoch, part.validation_macro_f1, marker="o", label=f"Fold {fold}")
    axis.set(xlabel="Epoch", ylabel="Validation macro-F1", ylim=(0, 1))
    axis.legend()
    fig.savefig(out / "validation_learning_macro_f1.png", dpi=160)
    plt.close(fig)


def train_and_report(development, test, out):
    # CUDA supports packed recurrent inputs. CPU is the portable default on Macs.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    print(f"BiGRU device: {device}")
    settings = [(hidden, weight) for hidden in [64, 128] for weight in ["none", "balanced"]]
    records, histories, audits, baselines = [], [], [], []
    cached_probabilities = {setting: [] for setting in settings}
    for fold, training, validation, purged_n in temporal_validation_folds(development):
        print(f"CV {fold}: training={len(training):,}, validation={len(validation):,}")
        features, train_data = prepare_gru_training(training)
        validation_data = GRUData(validation, features)
        audits.append(validation_audit(training, validation, fold))
        baselines.append(np.tile(training_priors(training), (len(validation), 1)))
        for hidden, weight in settings:
            print(f"Hidden size={hidden}, class weight={weight}")
            model, best_epoch, probability, history = fit_model(
                train_data, validation_data, hidden, weight, device,
            )
            cached_probabilities[(hidden, weight)].append(probability)
            records.append({
                "fold_id": fold, "hidden_size": hidden, "class_weight": weight,
                "best_epoch": best_epoch, "epochs_run": len(history),
                "n_training_original": len(training), "n_training_augmented": len(train_data.targets),
                "n_validation": len(validation), "training_rows_purged": purged_n,
                **score_probabilities(validation_data.targets, probability),
            })
            histories.extend({**row, "fold_id": fold, "hidden_size": hidden, "class_weight": weight} for row in history)
            del model
        del train_data, validation_data, features

    results = pd.DataFrame(records)
    results.to_csv(out / "cv_results.csv", index=False)
    history = pd.DataFrame(histories)
    history.to_csv(out / "learning_history.csv", index=False)
    summary = results.groupby(["hidden_size", "class_weight"], as_index=False).agg(
        mean_macro_f1=("macro_f1", "mean"), std_macro_f1=("macro_f1", "std"),
        mean_log_loss=("log_loss", "mean"), std_log_loss=("log_loss", "std"),
    )
    summary.to_csv(out / "cv_summary.csv", index=False)
    for metric in ["macro_f1", "log_loss"]:
        plt.figure(figsize=(8, 5))
        for weight, group in summary.groupby("class_weight"):
            plt.errorbar(group.hidden_size, group[f"mean_{metric}"], yerr=group[f"std_{metric}"],
                         marker="o", capsize=4, label=weight)
        plt.xlabel("GRU hidden units per direction")
        plt.ylabel(f"CV mean {metric} +/- fold SD")
        plt.legend(title="class weight")
        plt.tight_layout()
        plt.savefig(out / f"validation_tuning_{metric}.png", dpi=160)
        plt.close()
    best = summary.sort_values(["mean_macro_f1", "mean_log_loss", "hidden_size"],
                               ascending=[False, True, True]).iloc[0]
    chosen = (int(best.hidden_size), str(best.class_weight))
    selected = results[(results.hidden_size == chosen[0]) & (results.class_weight == chosen[1])]
    epochs = max(1, int(np.ceil(selected.best_epoch.median())))
    save_learning_curves(history, chosen[0], chosen[1], out)
    save_validation_analysis(pd.concat(audits, ignore_index=True),
                             np.vstack(cached_probabilities[chosen]), np.vstack(baselines), out / "validation")

    features, train_data = prepare_gru_training(development)
    # Reinitialize and fit all development for the epoch count fixed by CV.
    model, _, _, final_history = fit_model(train_data, None, chosen[0], chosen[1], device, epochs)
    pd.DataFrame(final_history).to_csv(out / "final_training_history.csv", index=False)
    del train_data
    test_data = GRUData(test, features)
    probabilities = predict_probabilities(model, test_data)
    torch.save({
        "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
        "hidden_size": chosen[0], "embedding_dimensions": 64,
        "tabular_dimensions": test_data.tabular.shape[1], "class_order": CLASS_NAMES,
        "vocabulary_size": 259, "chunk_content_limit": 510, "dropout": 0.3,
    }, out / "BiGRU.pt")
    joblib.dump(features, out / "BiGRU_features.joblib")
    dump_json(out / "training_summary.json", {
        "model": "BiGRU", "selected_hidden_size": chosen[0], "selected_class_weight": chosen[1],
        "final_epochs": epochs, "max_cv_epochs": 12, "early_stopping_patience": 3,
        "early_stopping_rule": "higher validation macro-F1, then lower log loss",
        "selection_rule": "mean validation macro-F1, then lower log loss, then fewer hidden units",
        "final_epoch_rule": "ceiling of the median best epoch across selected CV folds",
        "embedding_dimensions": 64, "dropout": 0.3, "learning_rate": 0.001,
        "weight_decay": 0.0001, "optimizer": "AdamW", "gradient_clip_norm": 1.0,
        "device": str(device), "test_split": test.attrs["test_split"],
        "n_development_original": len(development), "n_final_test": len(test),
        "architecture": "Shared bidirectional GRU on every UTF-8 chunk, content-length-weighted mean, then concatenate tabular features",
        "long_prompt_note": "All content is included; recurrent context resets between chunks",
        "scope": "Validation analysis here; final test metrics are produced by evaluation.py",
    })
    return (pd.DataFrame({"y_pred": probabilities.argmax(axis=1), "y_test": test.label.to_numpy(dtype=int)}),
            pd.DataFrame(probabilities, columns=["p_a", "p_b", "p_tie"]))


def main():
    root = Path(__file__).resolve().parent
    development, test = final_test_split(load_model_data("BiGRU"))
    out = root / "outputs" / "BiGRU_training"
    predictions = root / "predictions"
    if out.is_symlink() or predictions.is_symlink():
        raise ValueError("Model output directories must not be symbolic links")
    out.parent.mkdir(parents=True, exist_ok=True)
    split = test.attrs["test_split"]
    print(f"Test cutoff: {split['cutoff_timestamp_utc']}; "
          f"{len(test):,}/{split['eligible_original_rows']:,} samples "
          f"({split['actual_test_fraction']:.2%}), including timestamp ties")
    with TemporaryDirectory(dir=root) as staging:
        staging = Path(staging)
        report = staging / out.name
        report.mkdir()
        prediction, probabilities = train_and_report(development, test, report)
        prediction.to_csv(staging / "BiGRU_prediction.csv", index=False)
        probabilities.to_csv(staging / "BiGRU_probabilities.csv", index=False)
        predictions.mkdir(exist_ok=True)
        # Publish only completed artifacts and replace only this model's files.
        if out.exists():
            shutil.rmtree(out)
        report.replace(out)
        for name in ["BiGRU_probabilities.csv", "BiGRU_prediction.csv"]:
            (staging / name).replace(predictions / name)
    print(f"Validation analysis and fitted model: {out}")
    print("Final test predictions: predictions/BiGRU_prediction.csv; no test metrics computed here.")



if __name__ == "__main__":
    main()
