# Phase 1: Data and Architecture

## What Phase 1 delivers

Phase 1 creates a reproducible project foundation and a compact, stratified
PaySim dataset for the later modeling phases.

- `requirements.txt` pins the core data, modeling, explainability, dashboard,
  serialization, Parquet, and Kaggle download dependencies.
- `.gitignore` excludes local environments, secrets, generated raw CSVs and
  processed Parquet files, notebook checkpoints, and macOS metadata.
- `src/__init__.py` makes `src` importable as a Python package.
- `src/config.py` centralizes project paths, sampling/modeling parameters,
  routing thresholds, business-simulation costs, and the expected PaySim schema.
- `src/data_prep.py` downloads or synthesizes source data, retains every fraud
  row, samples legitimate transactions, reduces numeric memory use, and saves
  the result as Parquet.
- `data/raw/.gitkeep`, `data/processed/.gitkeep`, and `models/.gitkeep`
  preserve empty project directories in Git.
- This document records the data choices and the intended system design.

Run the local end-to-end path with:

```powershell
python -m src.data_prep --synthetic-fallback
```

For the original dataset, provide Kaggle access as required by KaggleHub and
run `python -m src.data_prep --download`. When the raw CSV already exists, the
pipeline reuses it and does not replace it.

## End-to-end engine architecture

1. **Ingestion** receives a UPI transaction and validates the expected fields.
2. **Feature Store** resolves transaction, device, account, and velocity
   features in a low-latency, point-in-time-correct form.
3. **XGBoost Scoring** estimates fraud risk from the feature vector.
4. **3-Tier Decision Router** maps a 0–1000 risk score to an allow, step-up
   verification, or auto-block decision. Phase 1 configures thresholds of 350
   and 750; production behavior must be calibrated and governed.
5. **SHAP Explainability** provides feature-level reasons for analyst review,
   monitoring, and appropriate customer-support workflows.

Online serving should keep feature retrieval, scoring, and routing within the
transaction latency budget. Offline training, model/version management,
monitoring, audit logs, and a safe fallback policy are necessary complements
before production deployment.

## Why stratified sampling

Fraud is a rare class. A simple random sample can omit fraud cases or retain
too few examples for model learning and evaluation. This pipeline keeps 100%
of rows labeled `isFraud == 1` and takes a reproducible, seeded sample of
150,000 rows labeled `isFraud == 0`. Keeping all positives protects the scarce
fraud signal, while reducing the much larger legitimate class makes local
iteration faster and less memory-intensive than training on all 6.3 million
PaySim rows.

The trade-off is that this sampled set has an artificially increased fraud
prevalence. Its raw predicted probabilities and precision/alert volume do not
represent production prevalence without calibration. Later phases should split
with stratification, preserve a representative validation/test population (or
correct for sampling), evaluate business costs and recall at operational
thresholds, and calibrate on production-like data. Retain a baseline on the
full or representative population where practical.

### Interview framing

“I kept every rare fraud observation so the model can learn the positive
patterns, then sampled 150,000 legitimate transactions with a fixed seed to
make development efficient. This is a training/iteration compromise, not a
claim that the resulting fraud rate matches UPI production. I would validate
on a representative population, recalibrate probabilities and decision
thresholds, and balance fraud loss against OTP friction and false-block churn
before launch.”

For a product or management interview, connect the technical trade-off to
customer impact: missed fraud has a financial cost, step-up checks create
friction, and false blocks can drive churn. The configured INR values and
routing thresholds are simulation defaults, not approved bank policy.
