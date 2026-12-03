"""Turn the raw Arena votes into the shared train / val / test files.

    python preprocessing.py

1. read the raw parquet files (downloaded from Hugging Face on the first run)
2. keep first-turn, single-turn, text-only votes with a valid winner
3. attach provider / tier / reasoning / open-weight from model_attributes.csv
4. split by time: train < VAL_START <= val < TEST_START <= test
5. add an A/B-swapped copy of every training vote (never for val or test)
6. build the shared feat_* columns that every model uses as tabular input

Output in data/processed/: train.parquet, val.parquet, test.parquet, split_summary.json
"""
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import ATTRIBUTES, CATEGORIES, CATEGORY_COLUMNS, CLASS_NAMES, DATA_DIR, RAW_DIR, ROOT

DATASET = "lmarena-ai/arena-human-preference-140k"
DATASET_REVISION = "6322995ab34d7c2693e3f47dd13fa5caa0789a74"  # pinned so everyone gets the same rows

# Split by calendar week (UTC). The last full week before the test period is the
# validation week used for tuning and early stopping.
VAL_START = pd.Timestamp("2025-07-07", tz="UTC")
TEST_START = pd.Timestamp("2025-07-14", tz="UTC")

N_LANGUAGES = 10  # most common training languages get their own feature, the rest are "other"

WINNER_TO_LABEL = {"model_a": 0, "model_b": 1, "tie": 2, "both_bad": 2}

RAW_COLUMNS = ["id", "model_a", "model_b", "winner", "evaluation_order",
               "conversation_a", "conversation_b", "category_tag", "language", "is_code", "timestamp"]


def download_raw():
    from huggingface_hub import snapshot_download

    print(f"downloading {DATASET} (about 1.6 GB) ...")
    snapshot_download(DATASET, repo_type="dataset", revision=DATASET_REVISION,
                      local_dir=RAW_DIR, allow_patterns=["data/*.parquet"])


def user_turns(conversation):
    """Text of each user message in a conversation, and whether any of them had an image."""
    texts, has_image = [], False
    for message in conversation:
        if message["role"] != "user":
            continue
        parts = message["content"] or []
        texts.append("\n".join(p["text"] or "" for p in parts if p["type"] == "text"))
        has_image = has_image or any(p["type"] != "text" or p["image"] for p in parts)
    return texts, has_image


def parse_vote(r):
    turns_a, image_a = user_turns(r["conversation_a"])
    turns_b, image_b = user_turns(r["conversation_b"])
    tags = r["category_tag"] or {}
    row = {
        "row_id": r["id"],
        "timestamp": r["timestamp"],
        "evaluation_order": r["evaluation_order"],
        "model_a": r["model_a"],
        "model_b": r["model_b"],
        "winner": r["winner"],
        "prompt": turns_a[0].replace("\r\n", "\n").replace("\r", "\n") if turns_a else "",
        "n_user_turns": max(len(turns_a), len(turns_b)),
        "has_image": image_a or image_b,
        "same_prompt": turns_a == turns_b,
        "language": r["language"] or "unknown",
        "is_code": bool(r["is_code"]),
    }
    for col, (group, key) in CATEGORIES.items():
        row[col] = bool((tags.get(group) or {}).get(key, False))
    return row


def read_raw():
    files = sorted(RAW_DIR.glob("data/*.parquet"))
    if not files:
        download_raw()
        files = sorted(RAW_DIR.glob("data/*.parquet"))
    rows = []
    for path in files:
        # Batches keep memory down: the conversations also hold the full model answers,
        # which we never use.
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=RAW_COLUMNS):
            rows.extend(parse_vote(r) for r in batch.to_pylist())
        print(f"read {path.name}")
    raw = pd.DataFrame(rows)
    # Arena timestamps are UTC but stored without a time zone
    raw["timestamp"] = pd.to_datetime(raw["timestamp"]).dt.tz_localize("UTC")
    return raw


def clean(raw):
    """Apply the inclusion rules in order and count how many votes each one removes."""
    rules = [
        # Follow-up turns only store the newest message; the context they depend on is
        # in earlier turns, so the "prompt" we would see is incomplete.
        ("follow-up turn in a session (evaluation_order > 1)", raw["evaluation_order"] != 1),
        ("more than one user turn", raw["n_user_turns"] != 1),
        ("prompt includes an image", raw["has_image"]),
        ("the two sides saw different prompts", ~raw["same_prompt"]),
        ("empty prompt", raw["prompt"].str.strip() == ""),
        ("unrecognized winner", ~raw["winner"].isin(WINNER_TO_LABEL)),
        ("same model on both sides", raw["model_a"] == raw["model_b"]),
        ("duplicate vote id", raw["row_id"].duplicated()),
    ]
    keep = pd.Series(True, index=raw.index)
    removed = {}
    for reason, drop in rules:
        removed[reason] = int((keep & drop).sum())
        keep &= ~drop
    votes = raw[keep].drop(columns=["evaluation_order", "n_user_turns", "has_image", "same_prompt"])
    votes = votes.reset_index(drop=True)
    votes["label"] = votes["winner"].map(WINNER_TO_LABEL)
    votes["prompt_chars"] = votes["prompt"].str.len()
    return votes, removed


def add_attributes(votes):
    catalog = pd.read_csv(ROOT / "model_attributes.csv", dtype=str, keep_default_na=False)
    catalog = catalog.set_index("model")
    missing = sorted((set(votes["model_a"]) | set(votes["model_b"])) - set(catalog.index))
    if missing:
        raise ValueError(f"add these models to model_attributes.csv first: {missing}")
    for side in ["a", "b"]:
        for attr in ATTRIBUTES:
            votes[f"{attr}_{side}"] = votes[f"model_{side}"].map(catalog[attr])
    # Feature levels come from the catalog, not from the data, so they are fixed in advance.
    levels = {attr: sorted(catalog[attr].unique()) for attr in ATTRIBUTES}
    return votes, levels


def swap_sides(df):
    """Mirror each vote: every *_a column trades places with its *_b twin and A/B labels flip.

    Which model is shown on the left is random in the Arena, so a vote for A over B
    is just as much a vote for B over A in the mirrored layout. Training on both
    stops a model from learning a fake left/right preference.
    """
    swapped = df.copy()
    for col in df.columns:
        if col.endswith("_a"):
            twin = col[:-2] + "_b"
            swapped[col] = df[twin].to_numpy()
            swapped[twin] = df[col].to_numpy()
    swapped["label"] = df["label"].map({0: 1, 1: 0, 2: 2})
    swapped["winner"] = df["winner"].replace({"model_a": "model_b", "model_b": "model_a"})
    swapped["swapped"] = True
    return swapped


def build_features(df, levels, languages, length_mean, length_std):
    """Numeric model inputs. Everything here is known before either model answers."""
    feats = {}
    for side in ["a", "b"]:
        for attr in ATTRIBUTES:
            for value in levels[attr]:
                feats[f"feat_{attr}_{value}_{side}"] = df[f"{attr}_{side}"] == value
    feats["feat_same_provider"] = df["provider_a"] == df["provider_b"]
    feats["feat_same_tier"] = (df["tier_a"] == df["tier_b"]) & (df["tier_a"] != "unknown")
    for col in CATEGORY_COLUMNS:
        feats[f"feat_{col}"] = df[col]
    feats["feat_is_code"] = df["is_code"]
    for lang in languages + ["other"]:
        feats[f"feat_lang_{lang}"] = df["language_group"] == lang
    # standardized with the training mean / sd only
    feats["feat_log_prompt_chars"] = (np.log1p(df["prompt_chars"]) - length_mean) / length_std
    return pd.DataFrame(feats, index=df.index).astype("float32")


def prompt_key(prompts):
    """Lower-cased prompt with whitespace collapsed, for spotting repeated prompts."""
    return prompts.str.split().str.join(" ").str.lower()


def main():
    raw = read_raw()
    votes, removed = clean(raw)
    del raw
    votes, levels = add_attributes(votes)
    votes = votes.sort_values(["timestamp", "row_id"]).reset_index(drop=True)
    votes["swapped"] = False

    train = votes[votes["timestamp"] < VAL_START].copy()
    val = votes[(votes["timestamp"] >= VAL_START) & (votes["timestamp"] < TEST_START)].copy()
    test = votes[votes["timestamp"] >= TEST_START].copy()

    # Everything that is "fit" (language list, length scaling) uses training votes only.
    languages = train["language"].value_counts().index[:N_LANGUAGES].tolist()
    log_chars = np.log1p(train["prompt_chars"])
    length_mean, length_std = float(log_chars.mean()), float(log_chars.std())

    # Flags for the evaluation breakdowns: votes involving a model never seen in
    # training, and prompts that already appeared in training.
    seen_models = set(train["model_a"]) | set(train["model_b"])
    seen_prompts = set(prompt_key(train["prompt"]))
    for df in (val, test):
        df["new_model"] = ~df["model_a"].isin(seen_models) | ~df["model_b"].isin(seen_models)
        df["prompt_in_train"] = prompt_key(df["prompt"]).isin(seen_prompts)

    train = pd.concat([train, swap_sides(train)], ignore_index=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset": DATASET, "dataset_revision": DATASET_REVISION,
        "raw_votes": int(sum(removed.values()) + len(votes)),
        "removed": removed, "kept_votes": len(votes),
        "val_start_utc": str(VAL_START), "test_start_utc": str(TEST_START),
        "language_groups": languages + ["other"],
        "log_prompt_chars_mean": length_mean, "log_prompt_chars_sd": length_std,
        "splits": {},
    }
    for name, df in [("train", train), ("val", val), ("test", test)]:
        df["language_group"] = df["language"].where(df["language"].isin(languages), "other")
        features = build_features(df, levels, languages, length_mean, length_std)
        df = pd.concat([df, features], axis=1)
        df.to_parquet(DATA_DIR / f"{name}.parquet", index=False)

        original = df[~df["swapped"]]
        info = {
            "votes": len(original), "rows": len(df),
            "first_vote": str(original["timestamp"].min()), "last_vote": str(original["timestamp"].max()),
            "class_share": dict(zip(CLASS_NAMES, np.bincount(original["label"], minlength=3) / len(original))),
        }
        if name != "train":
            info["votes_with_new_model"] = int(df["new_model"].sum())
            info["votes_with_prompt_seen_in_train"] = int(df["prompt_in_train"].sum())
        summary["splits"][name] = info
        print(f"{name}: {info['votes']:,} votes ({len(df):,} rows) "
              f"{info['first_vote'][:10]} to {info['last_vote'][:10]}")
    summary["feature_columns"] = features.columns.tolist()

    with open(DATA_DIR / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"raw votes: {summary['raw_votes']:,}, kept: {len(votes):,}")
    for reason, n in removed.items():
        print(f"  removed {n:>6,}  {reason}")
    print(f"{len(summary['feature_columns'])} feature columns; files in {DATA_DIR}")


if __name__ == "__main__":
    main()
