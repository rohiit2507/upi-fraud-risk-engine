# Real-Time UPI Fraud & Risk Scoring Engine

An end-to-end FinTech portfolio project demonstrating transaction feature
engineering, imbalanced fraud classification, risk-based routing, SHAP
explanations, and a Streamlit product-operations dashboard.

> **Scope and data note:** PaySim is a simulated mobile-money dataset, not
> real UPI traffic. The built-in synthetic fallback is for engineering demos,
> not model-quality claims. Its fraud labels are not tied to realistic
> account-drain behavior, and the current midnight-drain demo can be
> auto-approved by the model. Replace the demo data, recalibrate, and complete
> model-risk/compliance review before any real-world decision use. This
> project is not an ICICI Bank, NPCI, or RBI product.

## Business problem

UPI risk controls must detect account takeover, unusual transfers, and
account-draining behavior without adding unnecessary checkout friction.
Binary approve/decline rules do not express the different costs of a missed
fraud, an OTP challenge, and a false block. This project demonstrates a
three-tier decision workflow and a portfolio simulator that makes those
trade-offs visible.

## Architecture

```text
PaySim / transaction event
    -> input validation and stratified data preparation
    -> point-in-time reference statistics and shared features
    -> XGBoost fraud probability
    -> 0-1000 risk score and 3-tier decision router
    -> SHAP feature contributions and readable reason-code labels
    -> Streamlit live scoring and product ROI dashboard
```

| Risk score | Tier | Illustrative action |
| --- | --- | --- |
| 0-349 | Auto-Approve | Instant NPCI settlement |
| 350-749 | Step-Up Auth | Dynamic OTP and cooling-off prompt |
| 750-1000 | Auto-Block | Decline and temporary VPA lock |

Thresholds are configurable defaults, not approved bank policy. The action
copy is illustrative and does not imply an actual NPCI integration.

## Engineering highlights

- **Leakage-aware features:** training/validation split precedes computation
  of per-transaction-type reference medians; the model uses a fixed ordered
  feature contract for training and live scoring.
- **Imbalanced modeling:** XGBoost class weighting, average precision
  (PR-AUC), ROC-AUC, and a validation F2 threshold sweep.
- **Explainability:** cached `TreeExplainer` scoring with plain-English
  feature labels. Local warm smoke calls measured about 36-39 ms end-to-end;
  that is not a production SLA guarantee.
- **Product tooling:** live transaction simulator plus interactive
  validation-portfolio threshold and ROI simulation.
- **Reproducible demo:** missing app artifacts trigger one-time synthetic
  data preparation and training. Model `.joblib` and metrics `.json` files
  are not ignored; raw CSV and processed Parquet files remain ignored.

The current synthetic validation snapshot was PR-AUC **0.0069**, ROC-AUC
**0.7952**, and F2 **0.0491** at the selected threshold. These are engineering
smoke-test metrics on synthetic/sampled data, not evidence of production
fraud performance.

## Quickstart

Requires Python 3.13 or a compatible environment and Kaggle credentials only
when choosing the Kaggle download route.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Choose **one** data source:

```powershell
# Reproducible local demo data:
python -m src.data_prep --synthetic-fallback
```

Or download PaySim from Kaggle (requires Kaggle access). If a synthetic raw
CSV already exists, remove it first because data prep reuses an existing
`data/raw/paysim_raw.csv`:

```powershell
Remove-Item -LiteralPath .\data\raw\paysim_raw.csv `
    -ErrorAction SilentlyContinue
python -m src.data_prep --download
```

Then train, launch, and run integration checks:

```powershell
python -m src.train
streamlit run app.py
python -m tests.test_pipeline
```

On a fresh clone, the dashboard checks for required model and validation
artifacts. If missing, it bootstraps from an existing raw CSV or generates
synthetic demo data, then trains once with a visible spinner.

### Replace the synthetic CSV with real Kaggle PaySim later

Download the Kaggle PaySim CSV, then replace the ignored raw input and rebuild
the processed sample and model:

```powershell
Copy-Item -Force .\PS_20174392719_1491204439457_log.csv `
    .\data\raw\paysim_raw.csv
python -m src.data_prep
python -m src.train
```

The source CSV must have the PaySim schema expected by the pipeline and at
least 150,000 legitimate rows. Review class prevalence, temporal split
strategy, calibration, threshold costs, and validation performance before
using refreshed artifacts.

## Repository map

```text
src/
  config.py       Shared paths, thresholds, feature schema, reason labels
  data_prep.py    PaySim download/synthetic fallback and stratified sample
  features.py     Batch and single-transaction feature engineering
  train.py        Leakage-aware XGBoost training, metrics, and SHAP artifacts
  inference.py    Cached-asset single-transaction risk scoring
app.py            Streamlit live simulator and portfolio ROI dashboard
tests/
  test_pipeline.py  Fast end-to-end component checks
docs/
  MASTER_INTERVIEW_GUIDE.md  Consolidated campus-placement reference
  01_data_and_architecture.md
  02_feature_engineering.md
  03_modeling_and_explainability.md
  04_backend_and_dashboard.md
```

Start with the [Master Interview Guide](docs/MASTER_INTERVIEW_GUIDE.md), then
review the [data architecture](docs/01_data_and_architecture.md),
[feature engineering](docs/02_feature_engineering.md),
[modeling and explainability](docs/03_modeling_and_explainability.md), and
[backend/dashboard notes](docs/04_backend_and_dashboard.md).

## Disclaimer

All thresholds, cost assumptions, risk actions, and reason-code labels are
demonstration defaults. SHAP is a model-attribution method, not causal proof
or regulatory approval. Production use requires representative data,
point-in-time feature infrastructure, security/privacy controls, independent
validation, monitoring, human governance, and institution-specific
compliance review.
