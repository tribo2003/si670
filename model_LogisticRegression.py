"""Train LogisticRegression with temporal CV; write FINAL TEST predictions only.

Run directly without arguments. All validation metrics and plots are produced here.
The test period is never used to select features, regularization or class weights.
"""
from __future__ import annotations

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, log_loss, precision_recall_curve, roc_curve,
                             roc_auc_score, average_precision_score)

from preprocessing import (CLASS_NAMES, LABELS, dump_json, final_test_split, load_model_data,
                           prepare_classical_training, subgroup_indices, temporal_validation_folds,
                           training_priors, validation_audit)


def score_probabilities(y, probabilities):
    pred = probabilities.argmax(axis=1)
    return {"macro_f1": float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)),
            "log_loss": float(log_loss(y, probabilities, labels=LABELS)),
            "accuracy": float(accuracy_score(y, pred))}


def fit_classifier(X, y, regularization, class_weight):
    """saga preserves float32 sparse inputs; fail closed on nonconverged final fits."""
    classifier = LogisticRegression(C=float(regularization), class_weight=class_weight,
                                    solver="saga", max_iter=1500, tol=1e-3, random_state=670)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        classifier.fit(X, y)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    # Never silently swallow other sklearn warnings.
    for warning in caught:
        if not issubclass(warning.category, ConvergenceWarning):
            warnings.warn(str(warning.message), warning.category)
    if not np.array_equal(classifier.classes_, LABELS):
        raise ValueError("Classifier probability columns must correspond to A/B/tie")
    return classifier, converged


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


def train_and_report(development, test, out):
    cv_records, validation_frames, baseline_predictions = [], [], []
    settings = [(c, weight) for c in [0.1, 1.0, 10.0] for weight in ["none", "balanced"]]
    cached_probabilities = {setting: [] for setting in settings}
    for fold, training, validation, purged_n in temporal_validation_folds(development):
        print(f"CV {fold}: training={len(training):,}, validation={len(validation):,}, purged training={purged_n:,}")
        features, X_train, y_train = prepare_classical_training(training, model="LogisticRegression")
        X_valid = features.transform(validation)
        y_valid = validation.label.to_numpy(dtype=int)
        validation_frames.append(validation_audit(training, validation, fold))
        baseline = np.tile(training_priors(training), (len(validation), 1))
        baseline_predictions.append(baseline)
        for c, weight in settings:
            classifier, converged = fit_classifier(X_train, y_train, c, None if weight == "none" else weight)
            prob = classifier.predict_proba(X_valid)
            cv_records.append({"fold_id": fold, "C": c, "class_weight": weight, "converged": converged,
                               "iterations": int(classifier.n_iter_.max()), "n_training_original": len(training),
                               "n_training_augmented": len(y_train), "n_validation": len(validation),
                               "training_rows_purged": purged_n, "validation_start": validation.timestamp.min(),
                               "validation_end": validation.timestamp.max(), **score_probabilities(y_valid, prob)})
            cached_probabilities[(c, weight)].append(prob.astype(np.float32))
            if not converged:
                print(f"  C={c}, weight={weight}: did not converge; excluded from selection")
        del X_train, X_valid, y_train, features
    results = pd.DataFrame(cv_records)
    results.to_csv(out / "cv_results.csv", index=False)
    summary = results.groupby(["C", "class_weight"], as_index=False).agg(
        mean_macro_f1=("macro_f1", "mean"), std_macro_f1=("macro_f1", "std"),
        mean_log_loss=("log_loss", "mean"), std_log_loss=("log_loss", "std"),
        all_folds_converged=("converged", "all"))
    summary.to_csv(out / "cv_summary.csv", index=False)
    for metric in ["macro_f1", "log_loss"]:
        plt.figure(figsize=(8, 5))
        for weight, group in summary.groupby("class_weight"):
            plt.errorbar(group.C, group[f"mean_{metric}"], yerr=group[f"std_{metric}"], marker="o", capsize=4, label=weight)
        plt.xscale("log")
        plt.xlabel("C (larger = weaker regularization)")
        plt.ylabel(f"CV mean {metric} +/- fold SD")
        plt.legend(title="class weight")
        plt.tight_layout()
        plt.savefig(out / f"validation_tuning_{metric}.png", dpi=160)
        plt.close()
    candidates = summary[summary.all_folds_converged].sort_values(["mean_macro_f1", "mean_log_loss", "C"], ascending=[False, True, True])
    if candidates.empty:
        raise RuntimeError("No candidate converged on all CV folds")
    best = candidates.iloc[0]
    chosen = (float(best.C), str(best.class_weight))
    validation = pd.concat(validation_frames, ignore_index=True)
    save_validation_analysis(validation, np.vstack(cached_probabilities[chosen]), np.vstack(baseline_predictions), out / "validation")
    # Refit only after fixing hyperparameters. Test rows never enter any fit call.
    features, X_final, y_final = prepare_classical_training(development, model="LogisticRegression")
    classifier, converged = fit_classifier(X_final, y_final, chosen[0],
                                           None if chosen[1] == "none" else chosen[1])
    if not converged:
        raise RuntimeError("Final development fit did not converge; no final test predictions were written")
    del X_final, y_final
    # Predict once. Final test metrics and figures belong to evaluation.py.
    probabilities = classifier.predict_proba(features.transform(test))
    prediction = pd.DataFrame({"y_pred": probabilities.argmax(axis=1), "y_test": test.label.to_numpy(dtype=int)})
    joblib.dump({"features": features, "classifier": classifier, "class_order": CLASS_NAMES}, out / "LogisticRegression.joblib")
    # Explainable coefficients from the final development fit; no test labels are used.
    names = np.asarray(features.feature_names_)
    explanatory = np.array([not (n.startswith("text:") or n.startswith("reasoning_difference*text:")) for n in names])
    rows = []
    for k, label in enumerate(CLASS_NAMES):
        weights = classifier.coef_[k][explanatory]
        candidate_names = names[explanatory]
        chosen_indices = np.argsort(np.abs(weights))[-15:][::-1]
        for i in chosen_indices:
            rows.append({"class": label, "feature": candidate_names[i], "coefficient": float(weights[i])})
        plt.figure(figsize=(10, 6))
        sns.barplot(x=weights[chosen_indices], y=candidate_names[chosen_indices], color="steelblue")
        plt.title(f"Development-fit coefficients for {label} (associations, not causal effects)")
        plt.tight_layout()
        plt.savefig(out / f"coefficients_{label}.png", dpi=160, bbox_inches="tight")
        plt.close()
    pd.DataFrame(rows).to_csv(out / "explainable_coefficients.csv", index=False)
    dump_json(out / "training_summary.json", {
        "model": "LogisticRegression", "selected_C": chosen[0], "selected_class_weight": chosen[1],
        "selection_rule": "mean validation macro-F1 descending, then log loss ascending, then smaller C",
        "cv": "4 expanding UTC-week folds; training groups overlapping validation are removed",
        "test_rule": test.attrs["test_split"]["definition"],
        "test_split": test.attrs["test_split"],
        "n_development_original": len(development), "n_final_test": len(test),
        "development_end": development.timestamp.max(), "test_start": test.timestamp.min(), "test_end": test.timestamp.max(),
        "n_input_dimensions": len(features.feature_names_), "final_fit_converged": converged,
        "features": "whole-prompt TF-IDF, candidate attributes, and four derived prompt/pair features",
        "reasoning_text_interaction": "TF-IDF multiplied by reasoning_a - reasoning_b; zero when equal or unknown",
        "audit_metadata": "Language, is_code and category are evaluation slices only",
        "scope": "All metrics in this directory are validation-only. Run evaluation.py for final test metrics."})
    return prediction, pd.DataFrame(probabilities, columns=["p_a", "p_b", "p_tie"])


def main():
    root = Path(__file__).resolve().parent
    development, test = final_test_split(load_model_data("LogisticRegression"))
    out = root / "outputs" / "LogisticRegression_training"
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
        prediction.to_csv(staging / "LogisticRegression_prediction.csv", index=False)
        probabilities.to_csv(staging / "LogisticRegression_probabilities.csv", index=False)
        predictions.mkdir(exist_ok=True)
        # Publish only completed artifacts and replace only this model's files.
        if out.exists():
            shutil.rmtree(out)
        report.replace(out)
        for name in ["LogisticRegression_probabilities.csv", "LogisticRegression_prediction.csv"]:
            (staging / name).replace(predictions / name)
    print(f"Validation analysis and fitted model: {out}")
    print("Final test predictions: predictions/LogisticRegression_prediction.csv; no test metrics computed here.")


if __name__ == "__main__":
    main()
