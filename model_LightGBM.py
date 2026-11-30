"""Train LightGBM with four temporal CV folds; run directly without arguments."""
from __future__ import annotations

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score, log_loss,
    precision_recall_curve, roc_curve, roc_auc_score, average_precision_score,
)

from preprocessing import (
    CLASS_NAMES, LABELS, dump_json, final_test_split, load_model_data,
    prepare_classical_training, subgroup_indices, temporal_validation_folds,
    training_priors, validation_audit,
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



def new_classifier(leaves, weight, rounds):
    return lgb.LGBMClassifier(
        objective="multiclass", num_class=3, num_leaves=int(leaves),
        learning_rate=0.05, n_estimators=int(rounds),
        class_weight=None if weight == "none" else "balanced",
        min_child_samples=40, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=670, n_jobs=-1, verbosity=-1,
        deterministic=True, force_col_wise=True, importance_type="gain",
    )


def train_and_report(development, test, out):
    settings = [(leaves, weight) for leaves in [15, 31, 63] for weight in ["none", "balanced"]]
    records, histories, audits, baselines = [], [], [], []
    cached_probabilities = {setting: [] for setting in settings}
    for fold, training, validation, purged_n in temporal_validation_folds(development):
        print(f"CV {fold}: training={len(training):,}, validation={len(validation):,}")
        features, X_train, y_train = prepare_classical_training(training, "LightGBM")
        X_valid = features.transform(validation)
        y_valid = validation.label.to_numpy(dtype=int)
        audits.append(validation_audit(training, validation, fold))
        baselines.append(np.tile(training_priors(training), (len(validation), 1)))
        for leaves, weight in settings:
            classifier = new_classifier(leaves, weight, rounds=600)
            history = {}
            classifier.fit(
                X_train, y_train, eval_set=[(X_train, y_train), (X_valid, y_valid)],
                eval_names=["training", "validation"], eval_metric="multi_logloss",
                callbacks=[lgb.early_stopping(40, first_metric_only=True, verbose=False),
                           lgb.record_evaluation(history)],
            )
            if not np.array_equal(classifier.classes_, LABELS):
                raise ValueError("LightGBM probability columns must be A/B/tie")
            probabilities = classifier.predict_proba(X_valid)
            cached_probabilities[(leaves, weight)].append(probabilities.astype(np.float32))
            records.append({
                "fold_id": fold, "num_leaves": leaves, "class_weight": weight,
                "best_iteration": int(classifier.best_iteration_),
                "n_training_original": len(training), "n_training_augmented": len(y_train),
                "n_validation": len(validation), "training_rows_purged": purged_n,
                **score_probabilities(y_valid, probabilities),
            })
            for split, metrics in history.items():
                for iteration, loss in enumerate(metrics["multi_logloss"], start=1):
                    histories.append({"fold_id": fold, "num_leaves": leaves, "class_weight": weight,
                                      "split": split, "iteration": iteration, "log_loss": loss})
            del classifier
        del X_train, X_valid, y_train, features

    results = pd.DataFrame(records)
    results.to_csv(out / "cv_results.csv", index=False)
    history = pd.DataFrame(histories)
    history.to_csv(out / "learning_history.csv", index=False)
    summary = results.groupby(["num_leaves", "class_weight"], as_index=False).agg(
        mean_macro_f1=("macro_f1", "mean"), std_macro_f1=("macro_f1", "std"),
        mean_log_loss=("log_loss", "mean"), std_log_loss=("log_loss", "std"),
    )
    summary.to_csv(out / "cv_summary.csv", index=False)
    for metric in ["macro_f1", "log_loss"]:
        plt.figure(figsize=(8, 5))
        for weight, group in summary.groupby("class_weight"):
            plt.errorbar(group.num_leaves, group[f"mean_{metric}"], yerr=group[f"std_{metric}"],
                         marker="o", capsize=4, label=weight)
        plt.xlabel("Maximum leaves per tree")
        plt.ylabel(f"CV mean {metric} +/- fold SD")
        plt.legend(title="class weight")
        plt.tight_layout()
        plt.savefig(out / f"validation_tuning_{metric}.png", dpi=160)
        plt.close()
    best = summary.sort_values(["mean_macro_f1", "mean_log_loss", "num_leaves"],
                               ascending=[False, True, True]).iloc[0]
    chosen = (int(best.num_leaves), str(best.class_weight))
    selected = results[(results.num_leaves == chosen[0]) & (results.class_weight == chosen[1])]
    rounds = max(1, int(np.ceil(selected.best_iteration.median())))
    selected_history = history[(history.num_leaves == chosen[0]) & (history.class_weight == chosen[1])]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for (fold, part), axis in zip(selected_history.groupby("fold_id"), axes.flat):
        for split, curve in part.groupby("split"):
            axis.plot(curve.iteration, curve.log_loss, label=split)
        axis.axvline(selected.loc[selected.fold_id == fold, "best_iteration"].iloc[0], color="grey", linestyle="--")
        axis.set(title=f"CV fold {fold}", xlabel="Boosting iteration", ylabel="Log loss")
        axis.legend()
    fig.savefig(out / "validation_learning_curves.png", dpi=160)
    plt.close(fig)
    save_validation_analysis(pd.concat(audits, ignore_index=True),
                             np.vstack(cached_probabilities[chosen]), np.vstack(baselines), out / "validation")

    # The final tree count is fixed from CV. The final test is used only for prediction.
    features, X_final, y_final = prepare_classical_training(development, "LightGBM")
    classifier = new_classifier(chosen[0], chosen[1], rounds)
    classifier.fit(X_final, y_final)
    del X_final, y_final
    probabilities = classifier.predict_proba(features.transform(test))
    joblib.dump({"features": features, "classifier": classifier, "class_order": CLASS_NAMES},
                out / "LightGBM.joblib")
    importance = pd.DataFrame({"feature": features.feature_names_, "gain": classifier.feature_importances_})
    importance.sort_values("gain", ascending=False).head(30).to_csv(out / "feature_importance.csv", index=False)
    top = importance.nlargest(20, "gain").sort_values("gain")
    fig, axis = plt.subplots(figsize=(11, 7), layout="constrained")
    axis.barh(top.feature, top.gain)
    axis.set(xlabel="Development-fit split gain", title="LightGBM feature importance")
    fig.savefig(out / "feature_importance.png", dpi=160)
    plt.close(fig)
    dump_json(out / "training_summary.json", {
        "model": "LightGBM", "selected_num_leaves": chosen[0], "selected_class_weight": chosen[1],
        "final_n_estimators": rounds, "learning_rate": 0.05, "max_cv_iterations": 600,
        "early_stopping_patience": 40, "early_stopping_metric": "validation log loss",
        "selection_rule": "mean validation macro-F1, then lower log loss, then fewer leaves",
        "final_iteration_rule": "ceiling of the median best iteration across selected CV folds",
        "test_split": test.attrs["test_split"], "n_development_original": len(development),
        "n_final_test": len(test), "n_input_dimensions": len(features.feature_names_),
        "scope": "Validation analysis here; final test metrics are produced by evaluation.py",
    })
    return (pd.DataFrame({"y_pred": probabilities.argmax(axis=1), "y_test": test.label.to_numpy(dtype=int)}),
            pd.DataFrame(probabilities, columns=["p_a", "p_b", "p_tie"]))


def main():
    root = Path(__file__).resolve().parent
    development, test = final_test_split(load_model_data("LightGBM"))
    out = root / "outputs" / "LightGBM_training"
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
        prediction.to_csv(staging / "LightGBM_prediction.csv", index=False)
        probabilities.to_csv(staging / "LightGBM_probabilities.csv", index=False)
        predictions.mkdir(exist_ok=True)
        # Publish only completed artifacts and replace only this model's files.
        if out.exists():
            shutil.rmtree(out)
        report.replace(out)
        for name in ["LightGBM_probabilities.csv", "LightGBM_prediction.csv"]:
            (staging / name).replace(predictions / name)
    print(f"Validation analysis and fitted model: {out}")
    print("Final test predictions: predictions/LightGBM_prediction.csv; no test metrics computed here.")



if __name__ == "__main__":
    main()
