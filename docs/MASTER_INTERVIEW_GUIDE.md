# Master Interview Guide

## Real-Time UPI Fraud & Risk Scoring Engine

**Audience:** IIT campus placements for ICICI Bank Manager I / Management
Trainee roles across Product Management, Tech-PM, Risk Analytics, and
Software Engineering.

> **Interview integrity:** This is a portfolio prototype built on PaySim and
> a synthetic fallback, not real bank/UPI production data. The current
> synthetic labels do not model realistic account-drain behavior; the
> midnight-drain preset may receive a low score. Present the architecture
> and validation honestly, and describe representative data/calibration as
> necessary next steps.

## A. 60-second executive elevator pitch

“I built an end-to-end fraud and risk-scoring prototype for digital
transactions. It turns transaction and balance behavior into a consistent
feature vector, trains an XGBoost model for rare fraud events, and routes the
result into approve, step-up authentication, or block tiers rather than
treating every decision as a binary rule. I split the data before calculating
reference medians to avoid train/validation leakage, evaluate with
precision-recall and F2 because missing fraud is costly, and use SHAP
contributions to show which model inputs moved a score. A Streamlit dashboard
lets an interviewer or product manager test a transaction and explore how
thresholds affect fraud savings, OTP friction, and false-block cost. The
current data is synthetic/PaySim, so I treat all scores and costs as
demonstration outputs; production would require representative UPI data,
calibration, point-in-time velocity features, load testing, and compliance
approval.”

## B. System architecture and three-tier decision logic

```text
Transaction ingestion
    -> schema checks and stratified historical data preparation
    -> point-in-time reference statistics and feature engineering
    -> XGBoost fraud probability
    -> risk_score = round(fraud_probability * 1000)
    -> decision router
         0-349: Auto-Approve
       350-749: Step-Up Auth
       750-1000: Auto-Block
    -> SHAP contributions and human-readable reason-code candidates
    -> analyst/support workflows, monitoring, and threshold ROI dashboard
```

The configured thresholds are `STEP_UP_THRESHOLD = 350` and
`AUTO_BLOCK_THRESHOLD = 750`; they are changeable simulation defaults, not
approved policy.

Three tiers can balance risk and customer friction better than a binary
classifier output: low-risk transactions proceed, uncertain transactions can
receive an additional check, and only the highest-risk band is blocked.
However, a model score is not itself a policy. Fraud-loss estimates, OTP
capacity, false declines, appeal processes, customer impact, and regulatory
requirements should guide threshold selection.

## C. Feature engineering and modeling cheat sheet

The 15 model inputs are emitted in the exact order defined by
`src/config.py:FEATURE_COLUMNS`; all feature values are `float32`.

| Feature | Formula | Fraud intuition |
| --- | --- | --- |
| `amount_to_balance_ratio` | `amount / (oldbalanceOrg + 1)` | Large fraction of sender funds may signal rapid drain. |
| `orig_balance_discrepancy` | `(oldbalanceOrg - amount) - newbalanceOrig` | Sender ledger mismatch or unexpected balance sweep. |
| `dest_balance_discrepancy` | `(oldbalanceDest + amount) - newbalanceDest` | Destination balance movement inconsistent with transfer; possible pass-through. |
| `is_zero_balance_after` | `1` iff `newbalanceOrig == 0` and `amount > 0`, else `0` | Complete account sweep. |
| `hour_of_day` | `step % 24` | Hour pattern from PaySim's hourly step. |
| `is_night_transaction` | `1` iff hour is 0-5, else `0` | Unusual late-night activity; customer behavior matters. |
| `is_high_risk_tx_type` | `1` iff type is `TRANSFER` or `CASH_OUT`, else `0` | Channel-level signal for money movement/withdrawal. |
| `tx_type_CASH_IN` | `1` iff type is `CASH_IN`, else `0` | One-hot channel. |
| `tx_type_CASH_OUT` | `1` iff type is `CASH_OUT`, else `0` | One-hot channel. |
| `tx_type_DEBIT` | `1` iff type is `DEBIT`, else `0` | One-hot channel. |
| `tx_type_PAYMENT` | `1` iff type is `PAYMENT`, else `0` | One-hot channel. |
| `tx_type_TRANSFER` | `1` iff type is `TRANSFER`, else `0` | One-hot channel. |
| `amount_vs_type_median_ratio` | `amount / (training_type_median + 1)` | Ticket size unusual for its transaction type. |
| `tx_velocity_1h_proxy` | `log1p(count)`; batch: same sender and PaySim step; live: `tx_count_1h` | Burst behavior; PaySim hour buckets are not true event-time windows. |
| `amount_vs_user_avg_ratio` | `amount / (user_avg_amount_30d + 1)`; missing baseline falls back to type median | Deviation from the customer's normal ticket size. |

### Leakage, imbalance, and metrics

- Split training and validation rows first. Compute reference medians from
  training rows only; reuse those same statistics for held-out rows and live
  inference.
- `scale_pos_weight = num_legit / max(num_fraud, 1)` weights fraud errors
  during XGBoost fitting. It does not change raw features and does not ensure
  calibrated probabilities.
- At hypothetical 0.13% fraud prevalence, predicting every transaction as
  legitimate gives 99.87% accuracy while finding no fraud. Accuracy alone is
  therefore not a useful operating metric.
- PR-AUC / average precision focuses on the positive fraud class; its
  baseline depends on prevalence. ROC-AUC is a useful complementary ranking
  metric, but can look favorable while alert volume is operationally high.
- F2 weights recall more heavily than precision. It helps select a
  recall-oriented operating threshold when missed fraud is costly, but
  thresholds must still be calibrated against real business costs and
  representative validation data.

Current synthetic/sampled validation snapshot: PR-AUC **0.0069**, ROC-AUC
**0.7952**, F2 **0.0491**, precision **0.0156**, recall **0.1067** at the
selected probability threshold. This is a weak synthetic baseline, not a
production result; describe it candidly.

### SHAP and reason codes

`TreeExplainer` attributes model output to input features. For XGBoost's
default binary raw output, SHAP contributions are log-odds deltas: positive
values push toward the fraud class and negative values away from it.
`REASON_CODE_LABELS` turns feature identifiers into plain-English candidate
labels, and the inference response includes the underlying feature value.

SHAP does **not** make a reason code RBI-approved, causal, or proof of fraud.
Compliance, model-risk, and customer communication teams must approve
wording, governance, and disclosure in a real institution.

## D. 30-second live dashboard demo

1. Click **Normal Chai Payment**: show the amount, customer baseline, score,
   risk tier, settlement action, and latency.
2. Click **Suspicious High-Value Transfer**: compare the amount to the
   customer's 30-day average; point to positive and negative SHAP drivers.
3. Click **Midnight Account Drain**: inspect night, balance-sweep, and
   velocity features. Explain that the current synthetic-trained baseline
   may still auto-approve it; this is a data-quality/calibration limitation,
   not a reason to override the model silently.
4. Open **Portfolio & Threshold ROI Simulator** and move step-up/block
   thresholds. Show fraud saved, OTP friction, false-block churn, and net
   estimated impact changing together without retraining.

## E. Eight high-probability interview questions and model answers

### 1. How would you reduce false positives and customer churn?

“I would evaluate precision, recall, and false-positive rates by customer
segment and channel, then tune the approve/step-up/block thresholds against
fraud loss, OTP friction, false-block churn, and operations capacity. I would
use a step-up band for uncertain cases, provide a recovery/appeal path, and
monitor complaints and abandonment alongside fraud outcomes. I would not
optimize one global score without segment and fairness review.”

### 2. What about cold-start or new-to-bank users with no 30-day history?

“The prototype falls back to a transaction-type median, so the feature vector
remains complete. In production I would use a documented hierarchy of
population and channel baselines, then add reliable device, session, and
network signals with privacy controls. I would track a cold-start indicator,
validate that cohort separately, and avoid treating missing history as proof
of fraud.”

### 3. How would you meet an end-to-end latency target below 150 ms?

“The local warmed scoring path, including SHAP, measured about 36-39 ms in
smoke checks, but that is not a production SLA. I load model assets once,
keep features local/low-latency, and bound explanation work. I would measure
P50/P95/P99 across feature retrieval, model scoring, routing, and network
integration under realistic concurrency, then use timeouts and a governed
fallback policy.”

### 4. How would you detect adversarial concept drift?

“I would monitor feature distributions and prediction/action rates over time,
use PSI as one drift indicator with agreed alert bands, and combine it with
delayed fraud labels, chargebacks, analyst feedback, and segment-level
performance. For suspicious shifts I would investigate, compare shadow
models, retrain on reviewed data, and promote with canary/rollback controls.
PSI alone does not establish a model failure.”

### 5. How does this meet RBI explainability expectations?

“SHAP helps analysts inspect which inputs moved a prediction, and a mapping
provides readable reason-code candidates. That does not certify RBI
compliance. A bank must govern model validation, audit trails, data privacy,
customer disclosures, retention, access, human review, and approved wording
under its own regulatory and policy obligations.”

### 6. Why PR-AUC and F2 instead of accuracy?

“With rare fraud, a model can achieve very high accuracy by predicting no
fraud. PR-AUC focuses on precision/recall for the positive class, and F2
weights recall more heavily when missed fraud is especially costly. I would
still report ROC-AUC, calibration, confusion counts, business costs, and
representative out-of-time results.”

### 7. How would you move from synthetic fallback to real PaySim?

“I would replace `data/raw/paysim_raw.csv` with the Kaggle PaySim CSV, run the
data-prep and training commands, verify schema and class counts, and review
the new validation metrics. PaySim is simulated mobile-money data rather
than UPI production traffic; I would treat it as a stronger development
benchmark, not a substitute for institution-approved UPI labels.”

### 8. Why three tiers, and how do you choose their thresholds?

“Three tiers give product and risk teams a controlled middle option instead
of turning every uncertain case into either a pass or a decline. I would
select thresholds using calibrated, out-of-time data and compare prevented
fraud against OTP burden, false-block churn, and operations capacity. The
portfolio dashboard is a scenario tool; its assumed savings are not causal
proof.”

## Closing interview reminder

Be explicit about what is implemented, what was measured, and what remains a
production requirement. The strongest product answer connects model quality
to customer outcomes while being candid that synthetic data, simulation
costs, SHAP, and local latency checks are not bank approval or production
validation.
