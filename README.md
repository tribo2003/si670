# SI 670 Final Project: predicting Arena preferences before the answer

Team $120k Cash Cows (Jesse, Bonnie). Given a prompt and the attributes of two models
(provider, tier, reasoning, open weights), predict whether a human will prefer model A,
model B, or call it a tie, before either model answers. Data: Chatbot Arena votes from
[lmarena-ai/arena-human-preference-140k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k).

Every model reads the same data files, writes predictions in the same format, and is
scored by the same functions in `evaluation.py`, so the comparison is like for like.

## Files

| File | What it does | Owner |
|---|---|---|
| `preprocessing.py` | raw votes -> `data/processed/{train,val,test}.parquet` | shared (Jesse) |
| `model_attributes.csv` | provider / tier / reasoning / open-weight for all 53 models | shared (Bonnie checks) |
| `embeddings.py` | sentence embeddings of every prompt, for the classical models | shared (Jesse) |
| `common.py` | paths, label order, selection rule, prediction format | shared |
| `neural_common.py` | batching, fusion head, training loop, tuning for all neural models | shared (Jesse) |
| `evaluation.py` | the shared evaluation library, imported by every model notebook | shared |
| `eda.ipynb` | exploratory analysis with motivation, results and insights per section | shared |
| `model_LogisticRegression.ipynb` | logistic regression with TF-IDF or sentence embeddings, feature ablation | Jesse |
| `model_Transformer.ipynb` | small Transformer trained from scratch | Jesse |
| `model_DistilBERT.ipynb` | fine-tuned multilingual DistilBERT (the proposal's yardstick) | Jesse |
| `model_mDeBERTaV3.ipynb` | fine-tuned multilingual mDeBERTa-v3-base (replaces DeBERTa-v3-base) | Jesse |
| `model_LightGBM.ipynb`, `model_BiGRU.ipynb` | not written yet | Bonnie |
| `model_comparison.ipynb` | every model side by side, success criterion, error analysis | shared |
| `GUIDE_FOR_BONNIE.md` | brief for Bonnie and her AI assistant: folder map, module reference, rules and tested code for the LightGBM and BiGRU notebooks (in Chinese) | |
| `WORKLOG.md` | log of what was asked, what was changed and why (in Chinese) | |

Generated folders: `data/` (raw download, processed splits, embeddings), `predictions/`
(one CSV per model and split; commit these so the other person can run the comparison),
`outputs/<Model>/` (each model's `tuning.csv` and `best.json`, the record of its hyperparameter
search that `model_comparison.ipynb` audits). Figures and result tables are not saved as
files; they live in the executed notebooks. Trained weights are not kept either: rerun a
model notebook to get them back.

## Setup

Python 3.10 or newer. Anaconda already has almost everything; a fresh environment works too:

```bash
conda create -n si670 python=3.11
conda activate si670
# GPU: install the CUDA build of PyTorch first, see https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

The notebooks pick a GPU automatically (CUDA, then Apple MPS, then CPU). Logistic regression
runs on a laptop CPU; the fine-tuned models need a GPU (local or Colab).

Pretrained checkpoints are downloaded once into `.si670-hf-cache/` (only the files each
notebook lists), pinned to a fixed revision. On Windows, `huggingface_hub` may print a
warning that symlinks are not supported; it is harmless (it copies files instead).

## How to run

From the project folder:

```bash
python preprocessing.py   # downloads 1.6 GB on the first run, then ~30 s
python embeddings.py      # ~30 s on a GPU
```

Then open and run the notebooks in this order (Jupyter, VS Code, or Colab with the project
folder as the working directory):

| Notebook | Time on an RTX 5090 |
|---|---|
| `eda.ipynb` | ~20 s |
| `model_LogisticRegression.ipynb` | ~25 min (CPU only) |
| `model_Transformer.ipynb` | 50 min |
| `model_DistilBERT.ipynb` | 44 min |
| `model_mDeBERTaV3.ipynb` | 2 h 36 min |
| `model_comparison.ipynb` | ~30 s |

To run a notebook from the command line and keep its outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 model_DistilBERT.ipynb
```

## Data pipeline (`preprocessing.py`)

**Cleaning.** 135,634 raw votes -> 92,568 kept.

| Rule | Removed | Why |
|---|---:|---|
| follow-up turn in a session (`evaluation_order > 1`) | 27,319 | these rows only store the newest message; the context they depend on is in earlier turns |
| more than one user turn | 15,740 | the vote judges the whole conversation, not one prompt |
| same model on both sides | 7 | no comparison |
| image prompt, different prompts per side, empty prompt, unknown winner, duplicate id | 0 | checked anyway |

**Label.** 0 = A preferred, 1 = B preferred, 2 = tie. "Both bad" is merged into tie.

**Split by calendar week (UTC).** Train: April 17 - July 6 (69,458 votes). Validation:
July 7 - 13 (9,780). Test: July 14 - 24 (13,330). Models released late (grok-4, kimi-k2,
qwen3-2507, ...) never appear in training, so 27% of test votes involve a model that is
only known through its attributes.

**Swap augmentation (train only).** Each training vote is added a second time with A and
B swapped and the label flipped (ties stay ties); `swapped = True` marks the copies. The
side a model appears on is random in the Arena (the EDA finds only a 0.6-point preference
for the right side), so this is a nearly free, label-preserving copy that also stops a
model from learning a left/right preference. Validation and test are never augmented.
`row_id` is the original vote id, so a vote and its mirror share it.

**Shared features (`feat_*` columns, 69 in total).** One-hot provider / tier / reasoning /
open-weight for each side, same provider, same tier, the ten Arena task tags, `is_code`,
a language group (10 most common training languages + other) and the standardized log
prompt length. Anything learned from data (the language list, the length mean and sd)
uses the training votes only. Model names are deliberately not a feature: the attributes
are what lets us score a model we have never seen.

**Columns kept for analysis.** `new_model` (val/test: a side not seen in training),
`prompt_in_train` (the same prompt appeared in training), `language`, `cat_*`, `is_code`,
`prompt_chars`. `split_summary.json` records every count above.

## Rules every model notebook follows

This is what makes the comparison fair. Bonnie's LightGBM and BiGRU notebooks should
follow the same rules.

1. Write the tuning record to `common.output_dir(MODEL_NAME)`, i.e. `outputs/<MODEL_NAME>/`:
   `tuning.csv` (one row per setting tried) and `best.json` (the chosen setting). Neural models
   get this from `neural_common.save_run`.
2. Read data only through `common.load_split("train" | "val" | "test")`. Tabular inputs are
   `common.feature_columns(df)`; the text is `df["prompt"]`; the target is `df["label"]`.
3. Fit only on train (it already contains the swapped copies). Use val only for tuning
   and early stopping. Predict test once, after the model is fixed.
4. Tune with the shared protocol below and pick the setting with `common.is_better`
   (higher val macro-F1, ties broken by lower val log loss).
5. Save every val and test row with `common.save_predictions(MODEL_NAME, split, df, probs)`,
   where `probs` is an `n x 3` array for A, B, tie. The file `predictions/<MODEL_NAME>_<split>.csv`
   has `row_id, p_a, p_b, p_tie`; evaluation matches rows by `row_id`, so a shuffled or
   incomplete file is an error.
6. Evaluate with the shared library: `ev.report(MODEL_NAME, "val")`,
   `ev.report(MODEL_NAME, "test")` and `ev.compare("test")`.

`GUIDE_FOR_BONNIE.md` is the brief for writing the LightGBM and BiGRU notebooks (written so
that an AI assistant can follow it): which files to read first, a reference of everything
that can be imported from `common`, `neural_common` and `evaluation`, the hard rules, tested
code for both notebooks and a checklist. `model_comparison.ipynb` audits every model's tuning from its
`tuning.csv` (first column = the main knob) and `best.json`.

## Tuning protocol (the same for every model)

A gap between two models should come from the models, not from one of them being tuned
harder or seeing different features. Every model therefore follows the same rules, and
`model_comparison.ipynb` audits them from each model's saved `tuning.csv`.

| Step | Rule |
|---|---|
| One search, fixed in advance | Each model has a search space (hyperparameter -> candidate values in the usual range for that model family, always including class weight none / balanced), written down before training |
| Grid or random sample | Small space: try every combination. Large space: try a fixed number drawn at random without replacement with a fixed seed (`common.sample_settings`, sklearn's `ParameterGrid` / `ParameterSampler`), so every rerun and both of us get the same settings |
| Iterations | Early stopping on the validation week (neural nets per epoch, LightGBM per boosting round); logistic regression is convex and runs to convergence |
| Selection | `common.is_better` (val macro-F1, ties broken by val log loss), for settings and for epochs |
| Same for every model | Training rows (train incl. swapped copies), the 69 `feat_*` features plus the raw prompt, the validation week, the random seed (670) |
| Same for every neural model, not searched | Weight decay 0.01, 6% warmup then linear decay, gradient clipping 1.0, the fusion head, at most 512 tokens |

| Model | Search space | Settings tried | Fixed | Iterations |
|---|---|---|---|---|
| Logistic regression (TF-IDF, embeddings) | C: 0.01, 0.03, 0.1; class weight | 6 (grid) | lbfgs | to convergence |
| Transformer (from scratch) | learning rate: 3e-4, 1e-3, 3e-3; class weight; layers: 2, 4, 6; width: 128, 256, 384; dropout: 0.1, 0.2 | 20 of 108 (random) | batch 128 | up to 15 epochs, patience 3 |
| DistilBERT, mDeBERTa-v3 | encoder learning rate: 5e-6, 1e-5, 2e-5, 5e-5; class weight | 8 (grid) | batch 32, head learning rate 1e-3 | up to 3 epochs, patience 1 |
| LightGBM (Bonnie) | e.g. num_leaves: 15, 31, 63; min_child_samples: 20, 100; class weight | 12 (grid) | learning rate 0.05 | up to 2,000 rounds, stop after 100 without val improvement |
| BiGRU (Bonnie) | like the Transformer: learning rate, class weight, layers, hidden size, dropout | about 20 (random) | batch 128 | up to 15 epochs, patience 3 |
| Bradley-Terry baseline | C: 0.1, 1, 10; class weight | 6 (grid) | | to convergence |

Why the spaces differ: the architecture of a pretrained model was settled by its authors
with far more compute than we have, so only fine-tuning settings are searched. A model
trained from scratch has no such starting point; its depth, width and dropout are our own
choices and are part of its search, which is why the Transformer (and the BiGRU) try more
settings. The audit table makes that extra budget visible, so it can be taken into account
when comparing them with the pretrained models. Random search is used where the space is
too large for a grid: for a fixed budget it usually finds better settings than a grid,
because every hyperparameter gets to try more distinct values (Bergstra & Bengio, 2012).

Where the ranges come from: each family's usual range, adjusted once by earlier runs on the
validation week (never the test weeks). The logistic regression's best C was at the bottom
of 0.03-1, so its grid sits one step lower; the Transformer's best learning rate was above
1e-3, so its range sits one step higher; the pretrained models overfit after one epoch, so
5e-6 was added, and batch 16 was no better than 32, so batch size is fixed. The
Transformer's batch is 128 rather than 32 because the model is so small that each step is
limited by Python overhead rather than the GPU: 128 makes an epoch about 4x faster (measured
1.2 -> 0.3 min) and scored as well. Other differences are the ones the model family
requires: models trained from scratch get more epochs than fine-tuned ones, and LightGBM's
built-in early stopping watches val log loss per round (settings are still chosen with
`is_better`).

Measured run time on an RTX 5090: Transformer 50 minutes, DistilBERT 44 minutes,
mDeBERTa-v3 2 hours 36 minutes.

**Features.** Every model gets the same information: the 69 shared features and the raw
prompt. Model-specific code only changes the *form* of that information: each text model
uses its own tokenizer, logistic regression reads the prompt through TF-IDF or sentence
embeddings, and its interaction columns are fixed products of the shared features (a linear
model cannot form interactions on its own; the neural models' MLP head can). No model gets
extra information and no model does its own feature selection. One inherent difference is
how much of a long prompt is used: TF-IDF sees all of it, the sentence embeddings the first
256 tokens, the neural models the first 512 tokens (only about 4-6% of prompts are longer).

**Seeds.** Logistic regression is deterministic. Each neural setting is trained once with
the same seed; seed-to-seed variation was not measured, so small gaps between neural models
should be read together with the bootstrap intervals.

## Evaluation (`evaluation.py`)

Every model is scored by the same two functions, called from the notebooks: `ev.report` for
one model and `ev.compare` for all of them. They show tables and figures in the notebook and
write nothing to disk.

- **macro-F1** (headline metric) and **accuracy** from the argmax of the probabilities,
  **log loss**, and **ECE** (expected calibration error of the top class)
- **A-vs-B accuracy without ties** (`ab_accuracy`): on the votes that had a winner, how often
  the side with the larger of `p_a`, `p_b` won. Chance is 50%. This is the number to compare
  with binary benchmarks; the three-class accuracy is not (see Results)
- **95% bootstrap intervals** (1,000 resamples of the votes; the same resamples for every
  model, so differences are paired)
- **paired differences against DistilBERT**, the yardstick in the proposal's success criterion
- **temperature scaling** (test only): one scalar fitted on the model's own val predictions;
  it never changes the argmax, so macro-F1 is untouched, and `log_loss_calibrated` shows how
  much of a model's log loss is miscalibration (class weights cause a lot of it)
- **per-class** precision / recall / F1, **confusion matrices**, **reliability diagrams**
- **subgroups**: same provider, model never seen in training, prompt seen in training,
  is_code, task tag, language and prompt length
- **two baselines** fitted on train and tuned on val: the majority class, and a
  Bradley-Terry style model that only knows model names (one strength per name plus a tie
  intercept; the idea behind the Arena leaderboard, i.e. the proposal's "existing work")

## Design decisions and why

| Choice | Why |
|---|---|
| Read the original parquet from Hugging Face, pinned to a commit | The old `data.csv` was a CSV export in which nested conversations had become NumPy repr strings that needed ~100 lines of repair code to parse. The parquet keeps the real list/struct types, is 1.6 GB instead of 4.4 GB, and the pinned revision gives both of us exactly the same rows. |
| One set of parquet files for all models | Every model sees the same rows, labels and features by construction. Parquet keeps types (timestamps, booleans, text with any characters) that CSV loses. |
| Fixed calendar-week split instead of cross-validation | The proposal says "train on the earlier weeks, test on the latest, tune on a validation period before the test weeks". A single validation week is also the only affordable option for fine-tuning. |
| No refit on train + val | The neural models need val for early stopping, so they can't refit on it. To keep all models on identical training data, nobody refits. |
| No removal of repeated prompts | The split is by time, so a prompt seen before July 14 is something a real router would have seen too. Removing training rows because their prompt shows up in test would use the test set to edit the training set. Only 1.9% of test votes repeat a training prompt; they are reported separately. |
| Swap augmentation | From the proposal. Label-preserving, doubles the training data, removes position bias (which the EDA measures at only 0.6 points). |
| Model attributes in a CSV | Tier is a judgment call. A CSV is easy for both of us to review, and preprocessing stops if a model is missing. |
| Macro-F1 for model selection, log loss as tie-break | Macro-F1 is the headline metric and the one that rewards getting ties right. One rule for every model keeps the selection fair. |
| Class weights in every grid | The proposal plans to try them for the tie class. They raise macro-F1 and hurt log loss; temperature scaling in the evaluation shows how much of that loss is recoverable. |
| Notebooks for the models, shared code in `.py` modules | Each notebook tells the story of one model (motivation, tuning curves, analysis), while anything that must be identical (data, training loop, evaluation) lives in modules that every notebook imports. |
| **mDeBERTa-v3-base instead of DeBERTa-v3-base** (change from the proposal) | DeBERTa-v3-base was pretrained on English only, but almost half of our prompts are not English (109 language labels). mDeBERTa-v3-base has the same architecture, was pretrained on CC100 in 100 languages, and is among the strongest base-size multilingual encoders. |
| Bradley-Terry baseline (addition to the proposal) | The proposal positions the project against Arena-style rankings. A name-only model fitted on our training weeks makes that comparison concrete: how much do attributes and the prompt add beyond knowing which model is which? |
| Temperature scaling and ECE in the evaluation (addition) | Log loss mixes "ranking the classes right" with "being confident by the right amount". Calibrating every model the same way, on its own val predictions, separates the two without changing any prediction. |
| Feature ablation in the LR notebook (addition) | Adding one feature block at a time, each re-tuned on val, shows where the score comes from (attributes, prompt descriptors, interactions, text). |
| Character n-gram TF-IDF | Works for all languages, including ones written without spaces, without a tokenizer per language. |
| Interaction terms in logistic regression | In a linear model the shared prompt can't favor one side. (A - B attribute differences) x (prompt descriptors) lets the prompt matter, and the coefficients are readable ("only A reasons" x "math"). |
| Sentence embeddings (paraphrase-multilingual-MiniLM-L12-v2) | The proposal compares classical (TF-IDF) and learned text features. A small, standard multilingual sentence encoder, computed once and shared by LR and LightGBM. |
| Fusion head (pooled text + tabular -> MLP) for all neural models | All neural models get exactly the same tabular input as the classical ones; the MLP is where the prompt interacts with the attributes. Mean pooling works for every encoder, including ones trained from scratch. |
| Larger head learning rate for the pretrained models | The head starts from random weights and is the only place the model attributes enter; at 2e-5 it would learn them very slowly. |
| Truncate at 512 tokens | The median prompt is about 25 tokens and only about 4% exceed 512. |
| Length-grouped batches | Most prompts are short; grouping similar lengths removes most padding and makes epochs several times faster, while batches stay random. |
| bf16 autocast on CUDA | About twice as fast with half the memory on recent GPUs, and unlike fp16 it needs no loss scaling. |
| Byte-level BPE tokenizer for the scratch Transformer, trained on train prompts | A model trained from scratch needs its own vocabulary; byte-level BPE covers every script and emoji with no unknown tokens, and fitting it on training prompts only avoids leakage. |
| Pre-LN Transformer with a searched architecture (2-6 layers, width 128-384, 64-dim heads, FFN 4x width) | The proposal says to keep it small; pre-LayerNorm is the layout that trains reliably from scratch. Since it isn't pretrained, depth, width and dropout are part of its search instead of fixed by hand. |
| One search per model: full grid when small, seeded random search when large | One step that is easy to explain and audit. Random search covers many hyperparameters for a fixed budget, where a full grid over every combination would multiply the cost. |
| Slow (sentencepiece) tokenizer for mDeBERTa | The checkpoint only ships `spm.model`; the fast tokenizer would need a protobuf version that conflicts with Anaconda's. |
| `snapshot_download` + loading from the local folder | Downloads exactly the listed files and stops transformers from fetching extra copies of the weights in the background. |

## Model attributes and the tier rule

`model_attributes.csv` has one row per model alias. Tier is a within-provider family
convention, not a quality ranking across providers:

- **flagship**: Opus, Gemini Pro, full GPT-4o / GPT-4.1 / o3, full Grok, the largest Qwen /
  DeepSeek / Llama-4 Maverick / Kimi / MiniMax, Command A, Qwen-Max
- **standard**: Sonnet, Gemini Flash, Nova Pro, 70B and ~30B open models, Mistral / Magistral Medium, Gemma 3 27B, Hunyuan TurboS
- **budget**: Haiku, mini models, Flash-Lite, Mistral Small, Gemma 3n
- **unknown**: experimental aliases whose tier isn't published

`reasoning` is yes when the alias runs with extended thinking by default. The `note` column
explains the judgment calls. Five values that used to be "unknown" are filled in because
the vendors document them (Gemini 2.5 Flash thinks by default; the Qwen3 aliases without
`no-thinking` run in thinking mode; the two experimental models' weights were never
released). Bonnie, please double-check those rows. The EDA also finds that "standard vs
budget" carries no signal (49.7% win rate), which may be worth a second look at the rule.

## Results

Full run of 2026-11-30 (test weeks July 14-24, 13,330 votes). Everything below, plus
per-class scores, confusion matrices, reliability diagrams and every subgroup, is in
`model_comparison.ipynb`. Intervals are 95% paired bootstrap.

| Model | Chosen setting | Test macro-F1 | Log loss (after temperature) | Accuracy (3 classes) | A-vs-B accuracy, ties excluded |
|---|---|---|---|---|---|
| LogisticRegression_Embedding | C 0.03, balanced | 0.433 (0.424-0.441) | 1.061 (1.060) | 0.442 | 0.632 (0.621-0.641) |
| Transformer | 6 layers x 384, dropout 0.2, lr 1e-3, balanced | 0.433 (0.424-0.441) | 1.060 (1.060) | 0.438 | 0.636 (0.626-0.645) |
| LogisticRegression_TFIDF | C 0.03, balanced | 0.432 (0.423-0.439) | 1.058 (1.058) | 0.445 | 0.632 (0.621-0.641) |
| DistilBERT | lr 2e-5, balanced | 0.428 (0.420-0.436) | 1.064 (1.061) | 0.438 | 0.628 (0.617-0.637) |
| mDeBERTaV3 | lr 5e-5, balanced | 0.423 (0.415-0.431) | 1.064 (1.062) | 0.435 | 0.624 (0.614-0.633) |
| Baseline_BradleyTerry (model names only) | | 0.409 (0.401-0.417) | 1.061 (1.061) | 0.446 | 0.625 (0.615-0.635) |
| Baseline_majority | | 0.177 | 1.092 (1.091) | 0.362 | 0.501 |

**Reading the accuracy.** The three-class accuracy looks low because 27% of votes are ties,
the hardest class; always predicting the most common class gives 36%. On the 9,638 test votes
that had a winner, the models pick the right side 62-64% of the time against 50% by chance.
For reference, the WSDM Cup 2025 "Multilingual Chatbot Arena" task is binary (its data has
no ties) and lets models read both answers; its winners, built on 70B-class LLMs, reached
about 72% (third-party leaderboard snapshot; different votes and models, so only a rough
yardstick). Our models never see an answer.

What it shows:

- **Every model is far above the majority baseline, and the self-built models match the
  fine-tuned DistilBERT** (the proposal's success criterion). No macro-F1 difference between
  the five real models is significant; logistic regression with TF-IDF even has a
  significantly lower log loss than DistilBERT (-0.006, interval -0.009 to -0.002).
- **The ceiling is low.** From a linear model to a 278M-parameter mDeBERTa, macro-F1 stays
  at 0.42-0.43, consistent with the EDA: repeated votes on the same prompt and model pair
  agree only ~62% of the time, and the prompt carries little signal on its own.
- **Knowing which models play does most of the work.** The name-only Bradley-Terry baseline
  is 0.015-0.024 behind in macro-F1 but just as good in log loss and accuracy; attributes and
  the prompt mainly help to recognise ties.
- **Attributes generalise to new models.** On test votes with a model never seen in
  training, Bradley-Terry drops from 0.420 to 0.378, while logistic regression stays at
  0.432-0.434 and DistilBERT at 0.426-0.429 (the Transformer and mDeBERTa drop to 0.412).
- **Multilingual pretraining did not pay off here.** mDeBERTa tokenises Chinese and
  Japanese much more efficiently than DistilBERT but is not better per language overall
  (-0.005, not significant), at 3.5x the compute.
- **Without ties, the Transformer is the only model significantly ahead of DistilBERT** in
  A-vs-B accuracy (+0.8 points, interval +0.1 to +1.4); the name-only baseline is level with it.
- **Hard cases:** same-provider matchups, prompts over 1,000 characters and prompts without
  any task tag (all with more ties).
- **Averaging** the five models gives the best scores on every metric (macro-F1 0.436, log
  loss 1.055) but only +0.003 over the best single model: they mostly find the same signal.

`LogisticRegression_*` predictions come from the run of 2026-11-29 (same code and settings);
the notebook itself was not re-executed and has no stored outputs.

## Known limitations

- The validation week is one week; selection noise of about +-0.005 macro-F1 is normal.
- Attribute values are our labels; a wrong tier or reasoning flag becomes a wrong feature.
- Human preference is noisy: in the few cases where the same prompt and the same model pair
  were voted on twice, the two votes agreed only ~62% of the time.
