# Phase 3: Model Training and Explainability

## Training and evaluation

`src/train.py` splits the Phase 1 dataset into stratified training and
validation sets before computing transaction-type amount medians. Those
reference statistics are learned from training rows only and reused unchanged
for both feature matrices. XGBoost uses `scale_pos_weight` based on the
training class counts and the ordered `FEATURE_COLUMNS` contract from Phase 2.

Accuracy is misleading when fraud is rare. At a hypothetical 0.13% fraud
prevalence, a model that approves every transaction is 99.87% accurate while
catching no fraud. ROC-AUC measures ranking over both classes and remains a
useful complementary metric, but its false-positive rate can look small
against the very large legitimate class while still producing many
unacceptable alerts.

PR-AUC (average precision) focuses on the precision/recall trade-off for the
positive fraud class; its baseline depends on fraud prevalence. F2 weights
recall more than precision (beta 2), which is useful when missed fraud is
costly. Phase 3 sweeps validation probabilities for the best F2 operating
threshold and reports precision and recall at that threshold. Neither metric
is a substitute for costs, calibration, or representative validation.

`scale_pos_weight = num_legit / num_fraud` increases the loss contribution of
fraud examples during tree fitting without changing the feature values or
their engineering formulas. It can help the learner attend to rare positives;
it does not guarantee calibrated probabilities and can change the learned
decision boundary. Tune and assess it on held-out, production-like data.

The three-tier router uses an independent 0–1000 risk score:

- **Auto-Approve:** score below `STEP_UP_THRESHOLD`.
- **Step-Up Auth:** score at or above `STEP_UP_THRESHOLD` but below
  `AUTO_BLOCK_THRESHOLD`.
- **Auto-Block:** score at or above `AUTO_BLOCK_THRESHOLD`.

The probability threshold optimized for F2 is a classification metric
threshold; it does not replace these independently configurable routing
thresholds.

## SHAP and reason codes

`shap.TreeExplainer` calculates per-feature contributions for the fitted tree
model. For XGBoost's default binary raw output, contributions are in log-odds
units: positive values push the prediction toward fraud and negative values
push it away, relative to the expected model output. A contribution is not a
causal explanation or proof of wrongdoing.

`REASON_CODE_LABELS` maps the exact model-input features to concise,
plain-English banking labels. A support or analyst view can rank a
transaction's signed SHAP contributions and display the largest relevant
labels alongside approved, contextual messaging. Do not equate this mapping
with formal RBI approval: a bank's compliance, model-risk, and customer
communication teams must review the deployed wording and explanation policy.

The pipeline serializes the fitted model, TreeExplainer, training-only
reference medians, validation metrics, and a validation prediction Parquet
file. Version the model and its reference statistics together for live
inference.

## Interview framing: risk analytics and product

- “I report PR-AUC and recall-oriented F2 because accuracy can hide a model
  that misses every rare fraud transaction. ROC-AUC is still useful as a
  complementary ranking metric.”
- “I stratify the split and calculate amount baselines only on training data,
  so validation rows cannot influence those features.”
- “Class weighting helps training learn from scarce fraud examples, but I
  separately validate calibration and the customer impact of thresholds.”
- “I would quantify false negatives, OTP friction, false declines, and
  operational review capacity with business owners before choosing routing
  thresholds.”
- “SHAP makes model contributions inspectable, while reason-code wording and
  decisions remain subject to human, compliance, and model-risk governance.”
