"""Build six unsplit model CSVs and supply the data routines used during training.

Run directly without arguments to export the datasets. Fold-dependent transforms
are invoked by the training scripts after the training rows have been selected.
"""
from __future__ import annotations

import ast
from bisect import bisect_left, bisect_right
import csv
from functools import cache
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import tokenize
import unicodedata

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


def model_catalog():
    """Fixed alias attributes; tiers are project conventions, not observed win rates."""
    FAMILIES = {
        "amazon": "https://docs.aws.amazon.com/nova/latest/userguide/what-is-nova.html",
        "openai": "https://platform.openai.com/docs/models",
        "anthropic": "https://www.anthropic.com/news/claude-4",
        "cohere": "https://huggingface.co/CohereLabs/c4ai-command-a-03-2025",
        "deepseek": "https://huggingface.co/deepseek-ai",
        "google": "https://ai.google.dev/gemini-api/docs/thinking",
        "gemma": "https://ai.google.dev/gemma/docs",
        "xai": "https://docs.x.ai/docs/models",
        "tencent": "https://cloud.tencent.com/document/product/1729/104753",
        "moonshot": "https://huggingface.co/moonshotai/Kimi-K2-Instruct",
        "meta": "https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct",
        "mistral": "https://mistral.ai/news/magistral/",
        "minimax": "https://huggingface.co/collections/MiniMaxAI/minimax-m1",
        "alibaba": "https://huggingface.co/Qwen/Qwen3-235B-A22B",
    }
    ROWS = """
    amazon-nova-experimental-chat-05-14|amazon|unknown|unknown|unknown
    amazon.nova-pro-v1:0|amazon|standard|0|0
    chatgpt-4o-latest-20250326|openai|flagship|0|0
    claude-3-5-haiku-20241022|anthropic|budget|0|0
    claude-3-5-sonnet-20241022|anthropic|standard|0|0
    claude-3-7-sonnet-20250219|anthropic|standard|0|0
    claude-3-7-sonnet-20250219-thinking-32k|anthropic|standard|1|0
    claude-opus-4-20250514|anthropic|flagship|0|0
    claude-opus-4-20250514-thinking-16k|anthropic|flagship|1|0
    claude-sonnet-4-20250514|anthropic|standard|0|0
    claude-sonnet-4-20250514-thinking-32k|anthropic|standard|1|0
    command-a-03-2025|cohere|flagship|0|1
    deepseek-r1-0528|deepseek|flagship|1|1
    deepseek-v3-0324|deepseek|flagship|0|1
    gemini-2.0-flash-001|google|standard|0|0
    gemini-2.0-flash-thinking-exp-01-21|google|standard|1|0
    gemini-2.5-flash|google|standard|unknown|0
    gemini-2.5-flash-lite-preview-06-17-thinking|google|budget|1|0
    gemini-2.5-flash-preview-04-17|google|standard|unknown|0
    gemini-2.5-pro|google|flagship|1|0
    gemini-2.5-pro-preview-03-25|google|flagship|1|0
    gemini-2.5-pro-preview-05-06|google|flagship|1|0
    gemma-3-27b-it|gemma|standard|0|1
    gemma-3n-e4b-it|gemma|budget|0|1
    gpt-4.1-2025-04-14|openai|flagship|0|0
    gpt-4.1-mini-2025-04-14|openai|budget|0|0
    gpt-4o-2024-11-20|openai|flagship|0|0
    gpt-4o-mini-2024-07-18|openai|budget|0|0
    grok-3-mini-beta|xai|budget|1|0
    grok-3-mini-high|xai|budget|1|0
    grok-3-preview-02-24|xai|flagship|0|0
    grok-4-0709|xai|flagship|1|0
    hunyuan-turbos-20250416|tencent|standard|0|0
    kimi-k2-0711-preview|moonshot|flagship|0|1
    llama-3.3-70b-instruct|meta|standard|0|1
    llama-4-maverick-03-26-experimental|meta|flagship|0|unknown
    llama-4-maverick-17b-128e-instruct|meta|flagship|0|1
    llama-4-scout-17b-16e-instruct|meta|standard|0|1
    magistral-medium-2506|mistral|standard|1|0
    minimax-m1|minimax|flagship|1|1
    mistral-medium-2505|mistral|standard|0|0
    mistral-small-2506|mistral|budget|0|1
    mistral-small-3.1-24b-instruct-2503|mistral|budget|0|1
    o3-2025-04-16|openai|flagship|1|0
    o3-mini|openai|budget|1|0
    o4-mini-2025-04-16|openai|budget|1|0
    qwen-max-2025-01-25|alibaba|flagship|0|0
    qwen3-235b-a22b|alibaba|flagship|unknown|1
    qwen3-235b-a22b-instruct-2507|alibaba|flagship|0|1
    qwen3-235b-a22b-no-thinking|alibaba|flagship|0|1
    qwen3-30b-a3b|alibaba|standard|unknown|1
    qwen3-coder-480b-a35b-instruct|alibaba|flagship|0|1
    qwq-32b|alibaba|standard|1|1
    """
    TIER_RULE = ("Project family convention, frozen to 2025 aliases: Opus/Pro/full GPT/o3/Grok/full large MoE/"
                 "Command-A=flagship; Sonnet/Flash/Nova-Pro/70B/medium/30-32B=standard; "
                 "Haiku/mini/Flash-Lite/small/Gemma-3n=budget; unverifiable experimental tier=unknown. "
                 "Not a cross-provider quality ranking or monetary cost estimate.")
    records = []
    for line in ROWS.strip().splitlines():
        name, source_key, tier, reasoning, weights = line.strip().split("|")
        provider = "google" if source_key == "gemma" else source_key
        records.append({"model": name, "provider": provider, "tier": tier,
                        "reasoning": reasoning, "open_weight": weights,
                        "source": FAMILIES[source_key], "tier_rule": TIER_RULE,
                        "notes": "Unknown means alias configuration/private weights cannot be verified; no inference from responses."})
    return pd.DataFrame(records)

LABELS = [0, 1, 2]

CLASS_NAMES = ["A", "B", "tie"]

WINNERS = {"model_a": 0, "a": 0, "a preferred": 0, "model_b": 1,
           "b": 1, "b preferred": 1, "tie": 2, "both_bad": 2,
           "tie (bothbad)": 2, "both bad": 2, "tie (both bad)": 2}

ATTRIBUTES = ["provider", "tier", "reasoning", "open_weight"]
MODEL_NAMES = ("LogisticRegression", "LightGBM", "BiGRU", "Transformer", "DistilBERT", "DeBERTaV3")

def dump_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

def decode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, str) and value.strip().startswith(("[", "{")):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            try:
                node = ast.parse(value.strip(), mode="eval").body
            except SyntaxError:
                # datasets.Dataset.to_csv serializes ndarray as `array(..., dtype=object)`;
                # NumPy's outer object array may omit commas between consecutive dicts.
                # Repair TOKENS, never raw text (prompts may contain arbitrary code).
                tokens = list(tokenize.generate_tokens(io.StringIO(value).readline))
                repaired, previous = [], None
                for token in tokens:
                    if token.type in {tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT}:
                        continue
                    if previous in {"}", "]", ")"} and token.string in {"{", "["}:
                        repaired.append((tokenize.OP, ","))
                    repaired.append((token.type, token.string))
                    if token.type not in {tokenize.ENDMARKER, tokenize.COMMENT}:
                        previous = token.string
                node = ast.parse(tokenize.untokenize(repaired), mode="eval").body
            return read_literal(node)
    return value


def read_literal(node):
    """Read exported literals and NumPy object arrays without executing code."""
    if isinstance(node, ast.Constant):
        if node.value is Ellipsis:
            raise ValueError("NumPy abbreviated this export. Re-export without abbreviation or use JSON.")
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [read_literal(item) for item in node.elts]
    if isinstance(node, ast.Dict):
        return {read_literal(key): read_literal(value) for key, value in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = read_literal(node.operand)
        if isinstance(value, (int, float)):
            return -value if isinstance(node.op, ast.USub) else value
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and
            node.func.id == "array" and len(node.args) == 1 and
            all(keyword.arg == "dtype" and (
                (isinstance(keyword.value, ast.Name) and keyword.value.id == "object") or
                (isinstance(keyword.value, ast.Constant) and keyword.value.value == "object")
            ) for keyword in node.keywords)):
        return read_literal(node.args[0])
    raise ValueError("Unsupported serialized structure in the raw CSV")


def text_content(content):
    if isinstance(content, str):
        return content, False
    content = decode(content)
    if isinstance(content, (list, tuple)):
        text, media = [], False
        for part in content:
            if not isinstance(part, dict):
                continue
            kind = part.get("type", "text")
            if kind == "text":
                text.append(str(part.get("text") or ""))
            else:
                media = True
        return "\n".join(text), media
    return "", False

def first_user(conversation):
    conversation = decode(conversation)
    if not isinstance(conversation, (list, tuple)):
        return "", 0, False
    users = [m for m in conversation if isinstance(m, dict) and m.get("role") == "user"]
    if not users:
        return "", 0, False
    text, media = text_content(users[0].get("content"))
    return text, len(users), media

def category_flags(value, prefix=""):
    """Only boolean annotations; exclude category score strings and response statistics."""
    result = {}
    value = decode(value)
    if isinstance(value, dict):
        for k, v in value.items():
            key = f"{prefix}/{k}" if prefix else str(k)
            if isinstance(v, (bool, np.bool_)):
                result[key] = bool(v)
            elif isinstance(v, dict):
                result.update(category_flags(v, key))
    return result

def canonicalize(raw, offset=0):
    required = {"model_a", "model_b", "winner", "timestamp"}
    if missing := required - set(raw):
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if not ({"conversation_a", "prompt"} & set(raw)):
        raise ValueError("Expected conversation_a or an exported prompt column")
    rows = []
    # Do not duplicate the full multi-GB conversation dataset into a list of dicts.
    columns = raw.columns.tolist()
    for i, values in enumerate(raw.itertuples(index=False, name=None), start=offset):
        r = dict(zip(columns, values))
        parse_error = False
        if "conversation_a" in raw:
            try:
                prompt, turns, media = first_user(r.get("conversation_a"))
                other, other_turns, other_media = first_user(r.get("conversation_b"))
            except (ValueError, SyntaxError, TypeError, tokenize.TokenError, RecursionError):
                prompt, other, turns, other_turns, media, other_media = "", "", 0, 0, False, False
                parse_error = True
            mismatch = bool("conversation_b" in raw and normalize_newlines(prompt) != normalize_newlines(other))
            turns, media = max(turns, other_turns), media or other_media
        else:
            p = r.get("prompt")
            prompt = "" if p is None or pd.isna(p) else str(p)
            turns = 1
            media, mismatch = False, False
        prompt = normalize_newlines(prompt)
        # Canonicalize whitespace only for duplicate detection. Keep the model text intact.
        match_text = " ".join(unicodedata.normalize("NFC", prompt).split())
        original_category = decode(r.get("category_tag"))
        flags = category_flags(original_category)
        code = {"true": "yes", "false": "no", "1": "yes", "0": "no"}.get(str(r.get("is_code")).strip().lower(), "unknown")
        language = r.get("language")
        language = (str(language).strip() or "unknown") if pd.notna(language) else "unknown"
        true_flags = sorted(k for k, v in flags.items() if v)
        vote = str(r.get("winner", "")).strip().lower()
        original_id = r.get("id")
        if original_id is None or pd.isna(original_id) or not str(original_id).strip():
            original_id = f"source_{i:08d}"
        session = r.get("evaluation_session_id")
        if session is None or pd.isna(session) or not str(session).strip():
            session = f"row:{original_id}"
        rows.append({
            "row_id": str(original_id), "source_position": i,
            "session_id": str(session), "timestamp": r["timestamp"],
            "model_a": str(r["model_a"]).strip() if pd.notna(r["model_a"]) else None,
            "model_b": str(r["model_b"]).strip() if pd.notna(r["model_b"]) else None,
            "prompt": prompt, "prompt_hash": hashlib.sha256(match_text.encode()).hexdigest(),
            "winner_raw": vote, "label": WINNERS.get(vote, -1),
            "language": language,
            "category": " | ".join(true_flags) or "unannotated",
            "category_flags": json.dumps(flags, sort_keys=True),
            "category_tag": json.dumps(original_category if isinstance(original_category, dict) else {}, ensure_ascii=False),
            "is_code": code,
            "user_turns": turns, "has_media": media, "prompt_mismatch": mismatch,
            "parse_error": parse_error, "evaluation_order": r.get("evaluation_order", 1),
        })
    d = pd.DataFrame(rows)
    if d.empty:
        raise ValueError("Raw dataset is empty")
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True, errors="coerce", format="mixed")
    d["evaluation_order"] = pd.to_numeric(d.evaluation_order, errors="coerce")
    d["prompt_chars"] = d.prompt.str.len()
    d["prompt_words"] = d.prompt.str.split().str.len()
    d["prompt_lines"] = d.prompt.str.count("\n") + 1
    d["non_ascii_fraction"] = d.prompt.map(lambda s: sum(ord(c) > 127 for c in s) / max(len(s), 1))
    return d

def normalize_newlines(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def clean_rows(d):
    """Quarantine invalid rows, conflicting IDs, and duplicate vote records; keep real repeated votes."""
    d = d.copy()
    reason = pd.Series("", index=d.index)
    checks = [
        (d.parse_error, "conversation_parse_error"),
        (d.timestamp.isna(), "invalid_timestamp"),
        (d.label.lt(0), "unknown_winner"),
        (d.prompt.str.strip().eq(""), "empty_prompt"),
        (d[["model_a", "model_b"]].isna().any(axis=1) |
         d[["model_a", "model_b"]].astype(str).apply(lambda s: s.str.strip().eq("")).any(axis=1), "missing_model"),
        (d.model_a.eq(d.model_b), "identical_opponents"),
        (d.prompt_mismatch, "sides_have_different_prompts"),
        (d.has_media, "non_text_prompt"),
        (d.user_turns.ne(1), "not_single_turn"),
        (d.evaluation_order.ne(1), "not_first_evaluation"),
    ]
    signature = ["session_id", "timestamp", "model_a", "model_b", "prompt", "winner_raw"]
    # Same id with different essential content is invalid, never arbitrarily choose a label.
    unique = d.drop_duplicates(["row_id"] + signature)
    conflict_ids = unique.loc[unique.row_id.duplicated(False), "row_id"]
    checks.append((d.row_id.isin(conflict_ids), "conflicting_id"))
    for mask, message in checks:
        reason.loc[mask & reason.eq("")] = message
    eligible = d.loc[reason.eq("")].sort_values(["timestamp", "row_id"], kind="stable")
    reason.loc[eligible.index[eligible.duplicated("row_id")]] = "duplicate_id"
    eligible = eligible.loc[reason.loc[eligible.index].eq("")]
    reason.loc[eligible.index[eligible.duplicated(signature)]] = "duplicate_vote_record"
    rejected = d.loc[reason.ne("")].copy()
    rejected["reason"] = reason[reason.ne("")]
    return d.loc[reason.eq("")].copy().reset_index(drop=True), rejected

def add_attributes(d, mapping_path=None):
    if mapping_path is None:
        mapping = model_catalog()
    else:
        mapping = pd.read_csv(mapping_path, dtype=str).fillna("")
    required = {"model", *ATTRIBUTES, "source", "tier_rule"}
    if required - set(mapping):
        raise ValueError(f"Mapping requires columns: {sorted(required)}")
    if mapping.model.duplicated().any():
        raise ValueError("Mapping has duplicate model names")
    models = set(d.model_a) | set(d.model_b)
    indexed = mapping.set_index("model")
    missing = models - set(indexed.index)
    if missing:
        import warnings
        warnings.warn(f"New aliases use explicit unknown attributes: {sorted(missing)}")
        mapping = pd.concat([mapping, pd.DataFrame([
            {"model": m, **{a: "unknown" for a in ATTRIBUTES}, "source": "unverified_new_alias",
             "tier_rule": "unknown; no inference from vote outcomes"} for m in sorted(missing)])], ignore_index=True)
        indexed = mapping.set_index("model")
    if indexed.loc[sorted(models), list(required - {"model"})].apply(lambda s: s.str.strip().eq("")).any().any():
        raise ValueError("Mapping contains blank attributes/source/tier_rule. Use explicit 'unknown' if unverifiable.")
    allowed_binary = {"0", "1", "unknown"}
    for c in ["reasoning", "open_weight"]:
        if not set(indexed[c]) <= allowed_binary:
            raise ValueError(f"{c} must be 0, 1, or unknown")
    for side in ["a", "b"]:
        for attr in ATTRIBUTES:
            d[f"{attr}_{side}"] = d[f"model_{side}"].map(indexed[attr])
    return d, mapping

def normalized_labels(series):
    mapping = {**WINNERS, "0": 0, "1": 1, "2": 2, "0.0": 0, "1.0": 1, "2.0": 2}
    values = series.astype(str).str.strip().str.lower().map(mapping)
    if values.isna().any():
        raise ValueError(f"Unknown labels: {series[values.isna()].unique().tolist()}")
    return values.astype(int).to_numpy()

def read_canonical():
    """Stream the 4.4-GB CSV; skip full_conversation and response-derived aggregates."""
    wanted = {"id", "model_a", "model_b", "winner", "timestamp", "evaluation_session_id",
              "evaluation_order", "conversation_a", "conversation_b", "prompt", "category_tag", "language", "is_code"}
    frames, offset = [], 0
    for raw in pd.read_csv(Path(__file__).resolve().parent / "data.csv", usecols=lambda c: c in wanted,
                           dtype={"id": str, "evaluation_session_id": str, "prompt": str},
                           keep_default_na=False, chunksize=2000):
        frame = canonicalize(raw, offset)
        offset += len(raw)
        frames.append(frame)
    if not frames:
        raise ValueError(f"Empty dataset: {(Path(__file__).resolve().parent / 'data.csv')}")
    d = pd.concat(frames, ignore_index=True)
    if d.parse_error.any():
        examples = d.loc[d.parse_error, "row_id"].head(5).tolist()
        raise ValueError(f"{int(d.parse_error.sum())} rows contain invalid or abbreviated conversations: {examples}. "
                         "Check the raw export before preprocessing.")
    return d


def download_raw_data():
    """Optional first-time export used by test.py when the local CSV is absent."""
    path = Path(__file__).resolve().with_name("data.csv")
    if path.exists():
        raise FileExistsError(f"Existing dataset kept: {path}")
    from datasets import load_dataset

    data = load_dataset("lmarena-ai/arena-human-preference-140k", split="train")
    with TemporaryDirectory(dir=path.parent) as staging, np.printoptions(threshold=sys.maxsize):
        exported = Path(staging) / path.name
        data.to_csv(str(exported), index=False)
        path.hardlink_to(exported)

def add_leakage_groups(d):
    """Group sessions and normalized prompts for disjoint temporal splits."""
    d = d.reset_index(drop=True).copy()
    parent = list(range(len(d)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for column in ["session_id", "prompt_hash"]:
        seen = {}
        for i, value in enumerate(d[column]):
            if value in seen:
                parent[find(i)] = find(seen[value])
            else:
                seen[value] = i
    d["leakage_group"] = [f"group_{find(i):08d}" for i in range(len(d))]
    return d

# These lists define the input schema, not user-adjustable settings.
CATEGORICAL_FEATURES = [f"{a}_{side}" for side in ["a", "b"] for a in ATTRIBUTES] + ["same_provider", "same_tier"]
NUMERIC_FEATURES = ["log_prompt_chars", "reasoning_difference"]


@cache
def _indicator_schema():
    """Map each allowed attribute value to a CSV column using only the public catalog."""
    catalog = model_catalog()
    schema = {}
    for side in ["a", "b"]:
        for attr in ATTRIBUTES:
            values = sorted(set(catalog[attr]) | {"unknown"})
            schema[f"{attr}_{side}"] = {value: f"{attr}_{value}_{side}" for value in values}
    for field in ["same_provider", "same_tier"]:
        schema[field] = {value: f"{field}_{value}" for value in ["no", "yes", "unknown"]}
    return schema


def fixed_indicator_names():
    """Return the ordered 0/1 feature names shared by all six model datasets."""
    return [name for levels in _indicator_schema().values() for name in levels.values()]


def add_fixed_indicators(frame):
    """Encode each row independently. Unlisted and missing values use the unknown column."""
    indicators = {}
    for field, levels in _indicator_schema().items():
        values = frame[field].astype(str)
        values = values.where(values.isin(levels), "unknown")
        for value, name in levels.items():
            indicators[name] = values.eq(value).to_numpy(dtype=np.uint8)
    existing = frame.columns.intersection(list(indicators))
    original = frame.drop(columns=existing) if len(existing) else frame
    return pd.concat([original, pd.DataFrame(indicators, index=frame.index)], axis=1)


def engineer_features(d):
    """Only four interpretable additions: length, same provider/tier, reasoning direction.

    language, is_code and all original boolean category annotations are preserved,
    not replaced with keyword heuristics. No answer-derived statistics are features.
    """
    d = d.copy()
    d["log_prompt_chars"] = np.log1p(d.prompt.str.len())
    return pair_features(d)


def pair_features(d):
    d = d.copy()
    for attr in ["provider", "tier"]:
        a, b = d[f"{attr}_a"], d[f"{attr}_b"]
        d[f"same_{attr}"] = np.where(a.eq("unknown") | b.eq("unknown"), "unknown", np.where(a.eq(b), "yes", "no"))
    a = pd.to_numeric(d.reasoning_a, errors="coerce")
    b = pd.to_numeric(d.reasoning_b, errors="coerce")
    # Zero for equal/unknown modes; the side-specific unknown categories remain available.
    d["reasoning_difference"] = (a - b).fillna(0)
    return d


def swap_sides(train):
    """Augment only a CV training fold or the final development set, never validation/test."""
    if train.row_id.astype(str).str.startswith("swap:").any():
        raise ValueError("Already augmented: do not swap a second time")
    swapped = train.copy()
    for column in train:
        if column.endswith("_a") and column[:-2] + "_b" in train:
            other = column[:-2] + "_b"
            swapped[column], swapped[other] = train[other].to_numpy(), train[column].to_numpy()
    swapped["row_id"] = "swap:" + train.row_id.astype(str)
    swapped["label"] = train.label.map({0: 1, 1: 0, 2: 2})
    if "winner_raw" in train:
        swapped["winner_raw"] = train.winner_raw.replace({
            "model_a": "model_b", "model_b": "model_a", "a": "b", "b": "a",
            "a preferred": "b preferred", "b preferred": "a preferred",
        })
    return pd.concat([train, pair_features(swapped)], ignore_index=True)


class FoldTabularPreprocessor:
    """Use the CSV's fixed indicators and optionally scale numeric features on training rows."""
    def __init__(self, scale=True):
        self.scale = scale

    def fit(self, train):
        self.indicator_names_ = fixed_indicator_names()
        self.scaler = StandardScaler().fit(train[NUMERIC_FEATURES]) if self.scale else None
        self.feature_names_ = NUMERIC_FEATURES + self.indicator_names_
        return self

    def transform(self, frame):
        numeric = frame[NUMERIC_FEATURES]
        if self.scaler is not None:
            numeric = self.scaler.transform(numeric)
        if not hasattr(self, "indicator_names_"):
            # Existing joblib models must keep the feature order of their original encoder.
            categories = self.encoder.transform(frame[CATEGORICAL_FEATURES].astype(str))
        else:
            categories_frame = frame
            if not set(self.indicator_names_).issubset(frame.columns):
                categories_frame = add_fixed_indicators(frame[CATEGORICAL_FEATURES])
            categories = sparse.csr_matrix(categories_frame[self.indicator_names_].to_numpy(dtype=np.uint8))
        return sparse.hstack([sparse.csr_matrix(numeric), categories], format="csr", dtype=np.float32)


class FoldClassicalPreprocessor:
    """Fit within each training fold. Original prompts determine TF-IDF, never held-out rows."""
    def __init__(self, model="logistic_regression"):
        if model not in {"logistic_regression", "lightgbm"}:
            raise ValueError("model must be logistic_regression or lightgbm")
        self.model = model

    def fit(self, train):
        self.tabular = FoldTabularPreprocessor(scale=self.model == "logistic_regression").fit(train)
        self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000,
                                   min_df=2, sublinear_tf=True, lowercase=False, dtype=np.float32)
        self.tfidf.fit(train.prompt)
        text_names = self.tfidf.get_feature_names_out().tolist()
        self.feature_names_ = self.tabular.feature_names_ + [f"text:{s}" for s in text_names]
        if self.model == "logistic_regression":
            # A shared prompt alone has no A/B direction. This single interpretable
            # interaction asks: does this text favor the explicitly reasoning-enabled side?
            self.feature_names_ += [f"reasoning_difference*text:{s}" for s in text_names]
        return self

    def transform(self, frame):
        # Augmentation repeats identical text. Vectorize each distinct prompt once.
        positions, prompts = pd.factorize(frame.prompt)
        if (positions < 0).any():
            raise ValueError("Missing prompt in the model input")
        text = self.tfidf.transform(prompts)
        if len(prompts) != len(frame):
            text = text[positions]
        blocks = [self.tabular.transform(frame), text]
        if self.model == "logistic_regression":
            interaction = text.multiply(frame.reasoning_difference.to_numpy(dtype=np.float32)[:, None]).tocsr()
            interaction.eliminate_zeros()
            blocks.append(interaction)
        return sparse.hstack(blocks, format="csr", dtype=np.float32)


def scratch_transformer_chunks(text, encoded):
    """Yield consecutive UTF-8 byte slices, keeping complete characters in each chunk."""
    if len(encoded) <= 510:
        yield encoded
        return
    # Map character boundaries and sentence endings to positions in the byte sequence.
    offsets = [0]
    for char in text:
        offsets.append(offsets[-1] + len(char.encode("utf-8")))
    endings = [offsets[m.end()] for m in re.finditer(r"\n+|[。！？]|[.!?](?=\s|$)", text)]
    start = 0
    while start < len(encoded):
        end = offsets[bisect_right(offsets, start + 510) - 1]
        if end < len(encoded):
            last = bisect_right(endings, end) - 1
            if last >= 0 and endings[last] >= end - 64:
                end = endings[last]
        yield encoded[start:end]
        start = end


def encode_scratch_prompts(texts, model):
    """Fixed vocabulary of 259 IDs: PAD=0, BOS=1, EOS=2, UTF-8 byte value + 3."""
    if model not in {"BiGRU", "Transformer"}:
        raise ValueError("Scratch byte inputs are available for BiGRU and Transformer")
    result = {"input_ids": []}
    if model == "Transformer":
        result["chunk_token_counts"] = []
    for text in texts:
        encoded = text.encode("utf-8")
        if model == "BiGRU":
            ids = [1, *[byte + 3 for byte in encoded], 2]
        else:
            ids, counts = [], []
            for chunk in scratch_transformer_chunks(text, encoded):
                ids.append([1, *[byte + 3 for byte in chunk], 2])
                counts.append(len(chunk))
            if sum(counts) != len(encoded):
                raise ValueError("Scratch Transformer chunking changed the prompt byte count")
            result["chunk_token_counts"].append(json.dumps(counts, separators=(",", ":")))
        result["input_ids"].append(json.dumps(ids, separators=(",", ":")))
    return result


def preferred_chunk_boundaries(text, offsets):
    """Find token boundaries at line breaks or likely sentence ends."""
    text_boundaries = [match.end() for match in re.finditer(r"\n+|[。！？]|[.!?](?=\s|$)", text)]
    boundaries = []
    for cut in range(1, len(offsets)):
        previous_end = offsets[cut - 1][1]
        next_start = offsets[cut][0]
        boundary = bisect_left(text_boundaries, previous_end)
        if boundary < len(text_boundaries) and text_boundaries[boundary] <= next_start:
            boundaries.append(cut)
    return boundaries


def tokenize_complete_prompts(texts, tokenizer):
    """Encode whole prompts, then partition ALL tokens into model-safe chunks.

    For our single-sequence DistilBERT/DeBERTa checkpoints, each chunk is
    [CLS] + at most 510 content tokens + [SEP]. JSON input_ids/attention_mask
    contain a LIST OF CHUNKS per original row. Split near line/sentence ends
    when available, while keeping the full tokenization and original row intact.
    Neural training must aggregate every chunk to one original-row prediction.
    """
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError("The selected checkpoints require CLS/SEP token IDs")
    texts = list(texts)
    encoded = tokenizer(texts, add_special_tokens=False, truncation=False,
                        padding=False, return_attention_mask=False, return_token_type_ids=False,
                        return_offsets_mapping=tokenizer.is_fast)
    if len(encoded["input_ids"]) != len(texts):
        raise ValueError("Tokenization changed the number of prompts")
    result = {"input_ids": [], "attention_mask": [], "chunk_token_counts": []}
    offsets = encoded.get("offset_mapping", [None] * len(texts))
    for text, full_ids, token_offsets in zip(texts, encoded["input_ids"], offsets, strict=True):
        chunks, masks, counts, restored = [], [], [], []
        boundaries = preferred_chunk_boundaries(text, token_offsets) if len(full_ids) > 510 and token_offsets else []
        start = 0
        while start < len(full_ids) or not chunks:
            end = min(start + 510, len(full_ids))
            if end < len(full_ids):
                candidate = bisect_right(boundaries, end) - 1
                # Keep chunks nearly full to avoid needless extra forward passes.
                if candidate >= 0 and boundaries[candidate] >= end - 64:
                    end = boundaries[candidate]
            content = full_ids[start:end]
            chunk = [tokenizer.cls_token_id, *content, tokenizer.sep_token_id]
            chunks.append(chunk)
            masks.append([1] * len(chunk))
            counts.append(len(content))
            restored.extend(chunk[1:-1])
            start = end
        if restored != full_ids or sum(counts) != len(full_ids):
            raise ValueError("Token chunking lost, duplicated or reordered content")
        if any(len(chunk) > 512 for chunk in chunks):
            raise ValueError("A pretrained chunk exceeds the checkpoint position limit")
        result["input_ids"].append(json.dumps(chunks, separators=(",", ":")))
        result["attention_mask"].append(json.dumps(masks, separators=(",", ":")))
        result["chunk_token_counts"].append(json.dumps(counts, separators=(",", ":")))
    return result


def final_test_split(frame):
    """Shared chronological holdout used by EDA, model and evaluation scripts.

    N = eligible original rows, BEFORE augmentation or group exclusion.
    k = ceil(0.20 * N). Sort ascending by (timestamp, row_id); take the timestamp
    of row N-k (zero-based) as cutoff. ALL rows at/after that instant are test.
    Boundary ties may increase test above k, but a timestamp is never split.
    Remove overlapping session/prompt groups from earlier development only.
    Does not inspect targets. All six models must use this exact rule.
    """
    d = frame.copy()
    d["timestamp"] = pd.to_datetime(d.timestamp, utc=True, format="mixed", errors="raise")
    d = d.sort_values(["timestamp", "row_id"], kind="stable").reset_index(drop=True)
    if d.row_id.isna().any() or d.row_id.eq("").any() or d.row_id.duplicated().any():
        raise ValueError("Original row_id must be unique and nonmissing")
    if d.leakage_group.isna().any() or d.leakage_group.eq("").any():
        raise ValueError("Every row must have a session/prompt group")
    if len(d) < 2 or d.timestamp.isna().any():
        raise ValueError("Need >=2 rows with valid timestamps for a temporal holdout")
    target_test_rows = (len(d) + 4) // 5  # exactly ceil(N / 5), without floating-point rounding
    cutoff = d.iloc[len(d) - target_test_rows]["timestamp"]
    test = d[d.timestamp.ge(cutoff)].copy()
    earlier = d[d.timestamp.lt(cutoff)].copy()
    development = earlier[~earlier.leakage_group.isin(test.leakage_group)].copy()
    if development.empty or test.empty:
        raise ValueError("Empty development/test after group exclusion")
    development, test = development.reset_index(drop=True), test.reset_index(drop=True)
    details = {"definition": "cutoff timestamp of the final ceil(20% * N) chronological samples; include boundary ties",
               "eligible_original_rows": len(d), "target_test_rows": target_test_rows,
               "cutoff_timestamp_utc": str(cutoff), "actual_test_rows": len(test),
               "actual_test_fraction": len(test) / len(d),
               "extra_test_rows_due_to_boundary_ties": len(test) - target_test_rows,
               "earlier_rows_excluded_for_test_group_overlap": len(earlier) - len(development)}
    development.attrs["test_split"] = details
    test.attrs["test_split"] = details
    return development, test


def prepare_original_rows():
    """One definition of the eligible votes, prompt groups and per-row features."""
    d = read_canonical()
    source_rows = len(d)
    d, rejected = clean_rows(d)
    if d.empty:
        raise ValueError("No eligible first-evaluation single-turn text rows")
    quality = {"source_rows": source_rows, "eligible_rows_before_split": len(d),
               "total_rejected_rows": len(rejected)}
    del rejected
    d, catalog = add_attributes(d)
    d = engineer_features(add_leakage_groups(d))
    return d.sort_values(["timestamp", "row_id"], kind="stable").reset_index(drop=True), catalog, quality


def load_eda_data():
    rows, catalog, quality = prepare_original_rows()
    development, _ = final_test_split(rows)
    quality["test_split"] = development.attrs["test_split"]
    development["class"] = development.label.map(dict(enumerate(CLASS_NAMES)))
    development["week"] = utc_week_start(development.timestamp).dt.tz_localize(None)
    development["length_bin"] = pd.cut(development.prompt_chars, [0, 100, 300, 1000, 3000, 10000, np.inf])
    development["unordered_pair"] = [" || ".join(sorted(pair)) for pair in zip(development.model_a, development.model_b)]
    observed = set(development.model_a) | set(development.model_b)
    return development, catalog[catalog.model.isin(observed)], quality


def eda_categories(development):
    annotations = development.category_flags.map(json.loads)
    flags = pd.DataFrame(annotations.tolist(), index=development.index).astype("boolean")
    categories = development.category.str.split(" | ", regex=False)
    votes = development[["class"]].assign(category=categories).explode("category")
    return flags, votes


def model_appearances(development):
    """One row per candidate appearance, with outcome relative to its side."""
    base = development[["row_id", "timestamp", "week"]]
    a = base.assign(model=development.model_a, opponent=development.model_b, side="A",
                    outcome=development.label.map({0: "win", 1: "loss", 2: "tie"}))
    b = base.assign(model=development.model_b, opponent=development.model_a, side="B",
                    outcome=development.label.map({0: "loss", 1: "win", 2: "tie"}))
    return pd.concat([a, b], ignore_index=True)


def token_columns(model):
    if model in ("LogisticRegression", "LightGBM"):
        return []
    if model == "BiGRU":
        return ["input_ids"]
    if model == "Transformer":
        return ["input_ids", "chunk_token_counts"]
    if model in ("DistilBERT", "DeBERTaV3"):
        return ["input_ids", "attention_mask", "chunk_token_counts"]
    raise ValueError(f"Unknown model {model!r}. Expected one of {MODEL_NAMES}")


def shared_csv_columns():
    # Names, IDs and annotations support splits and reports. Only the explicit
    # predictor columns in the classical and neural input helpers go into X.
    return ["row_id", "label", "prompt", "timestamp", "session_id", "prompt_hash", "leakage_group",
            "model_a", "model_b", "language", "is_code", "category", "category_flags", "prompt_chars",
            *NUMERIC_FEATURES, *CATEGORICAL_FEATURES, *fixed_indicator_names()]


def read_processed_table(path, columns):
    if not path.is_file():
        raise FileNotFoundError(f"Run preprocessing.py to create {path.name}")
    # Preserve exact IDs, whitespace and numeric-looking prompts across the CSV round trip.
    strings = {"row_id", "prompt", "timestamp", "session_id", "prompt_hash", "leakage_group",
               "model_a", "model_b", "language", "is_code", "category", "category_flags",
               "input_ids", "attention_mask", "chunk_token_counts", *CATEGORICAL_FEATURES}
    dtypes = {name: str for name in columns if name in strings}
    dtypes.update({name: np.uint8 for name in fixed_indicator_names() if name in columns})
    selected = set(columns)
    options = {"usecols": lambda col: col in selected, "dtype": dtypes, "keep_default_na": False}
    d = pd.read_csv(path, **options)
    if missing := selected.difference(d.columns):
        raise ValueError(f"Rebuild {path.name} with preprocessing.py. Missing columns: {sorted(missing)}")
    if "prompt" in d and not d.prompt.str.len().eq(d.prompt_chars).all():
        # The fast CSV reader can stop at an embedded NUL in code/text prompts.
        # Retry with the literal-preserving reader before declaring the file invalid.
        previous_limit = csv.field_size_limit(sys.maxsize)
        try:
            d = pd.read_csv(path, engine="python", **options)
        finally:
            csv.field_size_limit(previous_limit)
        if not d.prompt.str.len().eq(d.prompt_chars).all():
            raise ValueError(f"Prompt lengths in {path.name} differ from the exported counts")
    d["label"] = normalized_labels(d.label)
    d["timestamp"] = pd.to_datetime(d.timestamp, utc=True, format="mixed", errors="raise")
    return d


def load_model_data(model):
    """Read one complete model CSV. Leave neural sequences serialized until batching."""
    columns = shared_csv_columns() + token_columns(model)
    path = Path(__file__).resolve().parent / "data" / "processed" / f"{model}_data.csv"
    return read_processed_table(path, columns)


def neural_batch_inputs(batch, model):
    """Pad only this batch. chunk_row maps each sequence back to its vote/tabular row."""
    token_fields = token_columns(model)
    if not token_fields or batch.empty:
        raise ValueError("Expected a nonempty batch from one of the four neural datasets")
    sequences, row_positions, counts = [], [], []
    for row, values in enumerate(batch[token_fields].itertuples(index=False, name=None)):
        fields = {name: json.loads(value) for name, value in zip(token_fields, values)}
        if model == "BiGRU":
            chunks = [fields["input_ids"]]
            sizes = [len(chunks[0]) - 2]
        else:
            chunks, sizes = fields["input_ids"], fields["chunk_token_counts"]
        if not chunks or len(chunks) != len(sizes):
            raise ValueError("A vote must have one token count per chunk")
        if "attention_mask" in fields:
            masks = fields["attention_mask"]
            if len(masks) != len(chunks) or any(len(m) != len(c) or not all(x == 1 for x in m)
                                                for m, c in zip(masks, chunks)):
                raise ValueError("Stored masks must cover all unpadded tokens")
        for chunk, size in zip(chunks, sizes):
            if size < 0 or len(chunk) != size + 2:
                raise ValueError("Chunk length must include its start and end tokens")
            sequences.append(chunk)
            row_positions.append(row)
            counts.append(size)
    lengths = np.asarray([len(sequence) for sequence in sequences])
    # All four encodings use PAD=0. Real token positions come from lengths.
    ids = np.zeros((len(sequences), int(lengths.max())), dtype=np.int64)
    for i, sequence in enumerate(sequences):
        ids[i, :lengths[i]] = sequence
    return {"input_ids": ids, "attention_mask": np.arange(ids.shape[1]) < lengths[:, None],
            "lengths": lengths, "chunk_row": np.asarray(row_positions), "chunk_token_counts": np.asarray(counts),
            "tabular": batch[[*NUMERIC_FEATURES, *fixed_indicator_names()]].to_numpy(dtype=np.float32)}


def utc_week_start(timestamps):
    return timestamps.dt.tz_localize(None).dt.to_period("W-SUN").dt.start_time.dt.tz_localize("UTC")


class GRUData:
    """Read the BiGRU CSV's complete byte IDs and make memory-sized training batches.

    Repeated prompts share their encoded arrays. Chunk boundaries keep UTF-8
    characters intact. Each original vote retains one target and one tabular row.
    """
    def __init__(self, frame, features):
        self.targets = frame.label.to_numpy(dtype=np.int64)
        self.tabular = features.transform(frame).toarray().astype(np.float32)
        self.positions, encoded = pd.factorize(frame.input_ids)
        prompts = frame.prompt.iloc[np.flatnonzero(~frame.input_ids.duplicated())].tolist()
        self.chunks = []
        for serialized, prompt in zip(encoded, prompts, strict=True):
            ids = json.loads(serialized)
            if (len(ids) < 2 or ids[0] != 1 or ids[-1] != 2 or
                    any(type(token) is not int or not 3 <= token <= 258 for token in ids[1:-1])):
                raise ValueError("Rebuild BiGRU_data.csv with the fixed UTF-8 encoding")
            content = np.asarray(ids[1:-1], dtype=np.uint16)
            if bytes(int(token) - 3 for token in content) != prompt.encode("utf-8"):
                raise ValueError("BiGRU input_ids do not reconstruct the complete prompt")
            chunks, start = [], 0
            while start < len(content):
                end = min(start + 510, len(content))
                while end < len(content) and 128 <= int(content[end]) - 3 <= 191:
                    end -= 1
                chunks.append(np.concatenate(([1], content[start:end], [2])).astype(np.uint16))
                start = end
            self.chunks.append(chunks or [np.asarray([1, 2], dtype=np.uint16)])
        chunk_counts = np.asarray([len(chunks) for chunks in self.chunks])
        self.batch_cost = chunk_counts[self.positions] * 512

    def batches(self, shuffle=False, seed=670):
        """Keep at most 32 votes and roughly 8192 padded token positions per batch."""
        order = np.arange(len(self.targets))
        if shuffle:
            np.random.default_rng(seed).shuffle(order)
        batch, cost = [], 0
        for position in order:
            if batch and (cost + self.batch_cost[position] > 8192 or len(batch) == 32):
                yield np.asarray(batch)
                batch, cost = [], 0
            batch.append(position)
            cost += self.batch_cost[position]
        if batch:
            yield np.asarray(batch)

    def chunk_batches(self, positions):
        """Yield at most 16 complete chunks at once, including all parts of long votes."""
        chunks, rows = [], []
        for row, position in enumerate(positions):
            for chunk in self.chunks[self.positions[position]]:
                chunks.append(chunk)
                rows.append(row)
                if len(chunks) == 16:
                    yield self.pad_chunks(chunks, rows)
                    chunks, rows = [], []
        if chunks:
            yield self.pad_chunks(chunks, rows)

    @staticmethod
    def pad_chunks(chunks, rows):
        lengths = np.asarray([len(chunk) for chunk in chunks], dtype=np.int64)
        ids = np.zeros((len(chunks), int(lengths.max())), dtype=np.int64)
        for i, chunk in enumerate(chunks):
            ids[i, :len(chunk)] = chunk
        return ids, lengths, np.asarray(rows), np.maximum(lengths - 2, 1).astype(np.float32)


def prepare_gru_training(training):
    """Estimate scales on original fold training, then augment its candidate sides."""
    features = FoldTabularPreprocessor(scale=True).fit(training)
    columns = ["row_id", "label", "prompt", "input_ids", *NUMERIC_FEATURES,
               *CATEGORICAL_FEATURES, *fixed_indicator_names()]
    augmented = swap_sides(training[columns])
    return features, GRUData(augmented, features)


def balanced_class_weights(targets):
    counts = np.bincount(targets, minlength=len(LABELS))
    if (counts == 0).any():
        raise ValueError("Training data must contain all three classes")
    return (len(targets) / (len(LABELS) * counts)).astype(np.float32)


def temporal_validation_folds(development):
    """Yield four expanding weekly folds, dropping training groups seen in validation."""
    week = utc_week_start(development.timestamp)
    weeks = week.drop_duplicates().sort_values().tolist()
    if len(weeks) < 5:
        raise ValueError("Development needs at least five observed UTC weeks for four CV folds")
    for fold, block in enumerate(np.array_split(np.asarray(weeks, dtype=object), 5)[1:], start=1):
        validation = development.loc[week.isin(block)]
        earlier = development.loc[development.timestamp.lt(block[0])]
        training = earlier.loc[~earlier.leakage_group.isin(validation.leakage_group)]
        if validation.empty or set(training.label) != set(LABELS):
            raise ValueError(f"CV fold {fold} is empty or training lacks a target class")
        yield fold, training, validation, len(earlier) - len(training)


def prepare_classical_training(training, model):
    """Fit using original training rows; augment only their training matrix/targets."""
    names = {"LogisticRegression": "logistic_regression", "LightGBM": "lightgbm"}
    if model not in names:
        raise ValueError(f"{model} is not a classical model")
    features = FoldClassicalPreprocessor(model=names[model]).fit(training)
    columns = ["row_id", "label", "prompt", *NUMERIC_FEATURES, *CATEGORICAL_FEATURES, *fixed_indicator_names()]
    augmented = swap_sides(training[columns])
    return features, features.transform(augmented), augmented.label.to_numpy(dtype=int)


def training_priors(training):
    """Laplace-smoothed baseline from the original training votes."""
    counts = np.bincount(training.label.to_numpy(dtype=int), minlength=len(LABELS))
    return (counts + 1) / (counts.sum() + len(LABELS))


def any_unseen_model(training, held_out):
    seen = set(training.model_a) | set(training.model_b)
    return ~held_out.model_a.isin(seen) | ~held_out.model_b.isin(seen)


def validation_audit(training, validation, fold):
    audit = validation[["label", "category", "language", "is_code", "same_provider", "same_tier", "prompt_chars"]].copy()
    audit["fold_id"] = fold
    audit["any_unseen_train"] = any_unseen_model(training, validation)
    return audit


def subgroup_indices(frame, dimensions):
    """Return positional indices aligned to the predictions, including overlapping tags."""
    for dimension in dimensions:
        if dimension == "prompt_length_chars":
            values = pd.cut(frame.prompt_chars, [0, 100, 300, 1000, 3000, np.inf])
        else:
            values = frame[dimension]
        groups = pd.DataFrame({"group": values.to_numpy(), "position": np.arange(len(frame))})
        if dimension == "category":
            groups["group"] = groups.group.str.split(" | ", regex=False)
            groups = groups.explode("group")
        for group, rows in groups.groupby("group", observed=True, dropna=False):
            yield dimension, str(group), rows.position.to_numpy()


def load_evaluation_data():
    """Read only the reporting fields, and identify models new to the final test."""
    directory = Path(__file__).resolve().parent / "data" / "processed"
    columns = ["row_id", "label", "timestamp", "leakage_group", "model_a", "model_b",
               "language", "category", "prompt_chars", "same_provider"]
    for model in MODEL_NAMES:
        path = directory / f"{model}_data.csv"
        if path.is_file():
            development, test = final_test_split(read_processed_table(path, columns))
            test["any_unseen_train"] = any_unseen_model(development, test)
            return development, test, path
    raise FileNotFoundError("Run preprocessing.py to create the model datasets")


def main():
    out = Path(__file__).resolve().parent / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    d, _, quality = prepare_original_rows()
    shared = add_fixed_indicators(d)[shared_csv_columns()]
    del d
    with TemporaryDirectory(dir=out) as staging:
        staging = Path(staging)
        checkpoints = {"DistilBERT": "distilbert-base-multilingual-cased", "DeBERTaV3": "microsoft/deberta-v3-base"}
        for model in MODEL_NAMES:
            path = staging / f"{model}_data.csv"
            if not token_columns(model):
                shared.to_csv(path, index=False)
                continue
            if model in checkpoints:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(checkpoints[model], use_fast=True)
                if tokenizer.pad_token_id != 0:
                    raise ValueError(f"{checkpoints[model]} must use the expected padding ID of 0")
            with path.open("w", encoding="utf-8", newline="") as stream:
                for start in range(0, len(shared), 128):
                    batch = shared.iloc[start:start + 128].copy()
                    if model in checkpoints:
                        tokens = tokenize_complete_prompts(batch.prompt, tokenizer)
                    else:
                        tokens = encode_scratch_prompts(batch.prompt, model)
                    for key, values in tokens.items():
                        batch[key] = values
                    batch.to_csv(stream, index=False, header=start == 0)
        for path in sorted(staging.glob("*_data.csv")):
            path.replace(out / path.name)
            print(f"{path.name}: {len(shared):,} unsplit original rows")
    print(f"Raw={quality['source_rows']:,}; excluded={quality['total_rejected_rows']:,}; "
          f"retained={len(shared):,}. Only six dataset CSVs written to {out}")


if __name__ == "__main__":
    main()
