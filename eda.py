"""Arena-specific descriptive EDA. Does not fit predictive models or alter raw files."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from preprocessing import CLASS_NAMES, NUMERIC_FEATURES, dump_json, eda_categories, load_eda_data, model_appearances


def main():
    out = Path(__file__).resolve().parent / 'outputs' / 'eda'
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    d, catalog, quality = load_eda_data()
    quality.update({
        "scope": "development_only", "development_rows": len(d),
        "repeated_prompt_groups": int(d.prompt_hash.value_counts().gt(1).sum()),
        "repeated_sessions": int(d.session_id.value_counts().gt(1).sum()),
        "models_in_development": len(set(d.model_a) | set(d.model_b)),
        "languages_in_development": int(d.language.nunique()),
        "development_date_min": d.timestamp.min(), "development_date_max": d.timestamp.max(),
    })
    dump_json(out / "quality_summary.json", quality)
    d.isna().mean().rename("missing_fraction").to_csv(out / "canonical_missingness.csv")
    pd.DataFrame({"development_dtype": d.dtypes.astype(str)}).to_csv(out / "development_schema.csv")
    # Remove reports that older versions wrote before the test holdout was applied.
    for name in ["raw_schema_sample.csv", "exclusion_reasons.csv", "user_turns_summary.csv",
                 "user_turns_distribution.png"]:
        (out / name).unlink(missing_ok=True)
    d.evaluation_order.value_counts().sort_index().rename("votes").to_csv(out / "evaluation_order.csv")
    # Profiling original labels preserves both_bad separately before target merging.
    d.winner_raw.value_counts(dropna=False).rename("count").to_csv(out / "original_votes.csv")
    catalog.to_csv(out / "model_attributes.csv", index=False)

    def save(name):
        plt.tight_layout()
        plt.savefig(out / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close()

    def save_correlations(frame, name, figsize):
        # Undefined correlations for constant columns remain blank in the table.
        correlations = frame.corr()
        correlations.to_csv(out / f"{name}.csv")
        variable = frame.columns[frame.nunique() > 1]
        if len(variable) < 2:
            (out / f"{name}.png").unlink(missing_ok=True)
            return
        plt.figure(figsize=figsize)
        sns.heatmap(correlations.loc[variable, variable], cmap="vlag", center=0, vmin=-1, vmax=1)
        save(name)

    def rate_table(frame, column, name, top=None):
        tab = pd.crosstab(frame[column], frame["class"]).reindex(columns=CLASS_NAMES, fill_value=0)
        tab = tab.loc[tab.sum(axis=1).sort_values(ascending=False).index]
        rates = tab.div(tab.sum(axis=1), axis=0)
        pd.concat([tab.add_prefix("count_"), rates.add_prefix("rate_")], axis=1).to_csv(out / f"{name}.csv")
        display = rates.head(top or 25)
        if len(display):
            display.plot.barh(stacked=True, figsize=(10, max(4, len(display) * .28)), xlim=(0, 1))
            plt.xlabel("Class fraction (descriptive; not adjusted for opponent strength)")
            save(name)

    plt.figure(figsize=(8, 4))
    sns.countplot(data=d, x="class", order=CLASS_NAMES)
    save("target_balance")
    rate_table(d, "language", "language_class_rates")
    rate_table(d, "week", "weekly_class_rates", top=200)
    weekly = d.groupby("week").agg(votes=("row_id", "size"), sessions=("session_id", "nunique"),
                                   median_prompt_chars=("prompt_chars", "median"))
    weekly.to_csv(out / "weekly_activity.csv")
    weekly[["votes", "sessions"]].plot(figsize=(11, 4), marker="o")
    save("weekly_activity")
    for feature in ["prompt_chars", "prompt_words", "prompt_lines", "non_ascii_fraction"]:
        d.groupby("class")[feature].describe(percentiles=[.5, .9, .95, .99]).to_csv(out / f"{feature}_summary.csv")
        if d[feature].nunique() < 2:
            (out / f"{feature}_distribution.png").unlink(missing_ok=True)
            continue
        plt.figure(figsize=(9, 4))
        sns.histplot(data=d, x=feature, hue="class", hue_order=CLASS_NAMES, bins=60,
                     element="step", stat="density", common_norm=False,
                     log_scale=feature != "non_ascii_fraction")
        save(f"{feature}_distribution")
    plt.figure(figsize=(9, 4))
    sns.ecdfplot(data=d, x="prompt_chars", hue="class", hue_order=CLASS_NAMES, log_scale=True)
    save("prompt_length_ecdf")
    rate_table(d, "length_bin", "length_class_rates")
    # Multilabel categories are exploded: rows can appear in more than one category.
    flags, category_votes = eda_categories(d)
    if len(flags.columns):
        pd.DataFrame({"true_count": flags.sum(), "missing_fraction": flags.isna().mean()}).to_csv(out / "category_coverage.csv")
        flags.fillna(False).astype(int).T.dot(flags.fillna(False).astype(int)).to_csv(out / "category_cooccurrence.csv")
        save_correlations(flags.astype(float), "category_correlations", (12, 9))
    else:
        for name in ["category_coverage.csv", "category_cooccurrence.csv",
                     "category_correlations.csv", "category_correlations.png"]:
            (out / name).unlink(missing_ok=True)
    rate_table(category_votes, "category", "category_class_rates")
    appearances = model_appearances(d)
    appearance_counts = appearances.model.value_counts()
    appearance_counts.rename("appearances").to_csv(out / "model_exposure.csv")
    appearance_counts.head(25).sort_values().plot.barh(figsize=(10, 8))
    save("model_exposure")
    pd.crosstab(appearances.model, appearances.side).to_csv(out / "model_side_balance.csv")
    outcome_counts = pd.crosstab(appearances.model, appearances.outcome).reindex(columns=["win", "loss", "tie"], fill_value=0)
    totals = outcome_counts.sum(axis=1)
    pd.concat([outcome_counts, outcome_counts.div(totals, axis=0).add_prefix("rate_")], axis=1).to_csv(out / "unadjusted_model_outcomes.csv")
    arrivals = appearances.groupby("model").agg(first_seen=("timestamp", "min"), last_seen=("timestamp", "max"), votes=("row_id", "size"))
    arrivals.sort_values("first_seen").to_csv(out / "model_first_last_seen.csv")
    d.unordered_pair.value_counts().rename("count").to_csv(out / "unordered_pair_exposure.csv")
    top_models = appearance_counts.head(25).index
    pair_counts = pd.crosstab(appearances.model, appearances.opponent).reindex(index=top_models, columns=top_models, fill_value=0)
    plt.figure(figsize=(12, 10))
    sns.heatmap(np.log1p(pair_counts), cmap="Blues")
    plt.title("Pair coverage: log(1 + vote count)")
    save("pair_coverage")
    weekly_models = pd.crosstab(appearances.model, appearances.week).reindex(top_models)
    weekly_models.to_csv(out / "weekly_model_exposure.csv")
    plt.figure(figsize=(12, 9))
    sns.heatmap(np.log1p(weekly_models), cmap="Blues")
    save("model_temporal_coverage")
    # Repeated prompt disagreement is descriptive and reflects different model pairs too.
    repeated = d.groupby("prompt_hash").agg(votes=("row_id", "size"), classes=("label", "nunique"),
                                            sessions=("session_id", "nunique"))
    repeated[repeated.votes > 1].to_csv(out / "repeated_prompt_diagnostics.csv")
    d.groupby("session_id").size().describe(percentiles=[.5, .9, .99]).to_csv(out / "session_size_summary.csv")
    rate_table(d, "same_provider", "same_provider_class_rates")
    rate_table(d, "same_tier", "same_tier_class_rates")
    rate_table(d, "is_code", "code_class_rates")
    for attr in ["provider", "tier", "reasoning", "open_weight"]:
        values = pd.concat([d[f"{attr}_a"], d[f"{attr}_b"]]).value_counts()
        values.rename("appearances").to_csv(out / f"attribute_{attr}_coverage.csv")
        pair_frame = d[["class"]].assign(attribute_pair=d[f"{attr}_a"].astype(str) + " vs " + d[f"{attr}_b"].astype(str))
        rate_table(pair_frame, "attribute_pair", f"{attr}_pair_class_rates")

    # Features are computed independently per row; show their coverage and correlations.
    d[NUMERIC_FEATURES].describe(percentiles=[.5, .9, .95, .99]).T.to_csv(out / "engineered_feature_summary.csv")
    save_correlations(d[NUMERIC_FEATURES], "engineered_feature_correlations", (6, 5))
    d.groupby("leakage_group").size().describe(percentiles=[.5, .9, .99]).to_csv(out / "cv_group_size_summary.csv")
    week_language = pd.crosstab(d.week, d.language, normalize="index")
    week_language.to_csv(out / "weekly_language_distribution.csv")
    week_language[week_language.sum().nlargest(15).index].plot.area(figsize=(12, 5))
    save("weekly_language_distribution")
    notes = ["# Arena development EDA", "",
             f"Descriptive analysis of {len(d):,} eligible development rows, after removing groups shared with final test.", "",
             "See quality_summary.json for sample counts and the shared test cutoff. The final test is reserved for evaluation.",
             "No assistant response, response length, conv_metadata, or full_conversation is used as a predictive feature.",
             "Category rates are multilabel; models have unequal opponents, dates, and languages. Raw win rates are not rankings.",
             "A/B label imbalance alone does not establish causal position bias: model assignment can be imbalanced.",
             "Prompt grouping cannot reliably identify paraphrases. No voter identifier is available for voter-level independence.",
             "Model scripts select hyperparameters using temporal CV and fit transformations inside training folds.",
             "Prompts may contain personal information. This report does not export example prompt text."]
    (out / "report.md").write_text("\n\n".join(notes), encoding="utf-8")
    print(f"EDA artifacts written to {out}")


if __name__ == "__main__":
    main()
