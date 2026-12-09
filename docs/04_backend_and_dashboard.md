# Phase 4: Real-Time Inference and Executive Dashboard

## Backend scoring flow

`FraudScoringEngine` loads the trained model, `TreeExplainer`, and training
reference medians once when initialized. The Streamlit app wraps it with
`st.cache_resource`, so widget reruns reuse these in-memory objects. A score
request builds the single-row feature vector in the saved `FEATURE_COLUMNS`
order, runs `predict_proba`, maps the 0–1000 score to the configured decision
tier, computes SHAP contributions, and returns the measured end-to-end
latency.

The SHAP adapter accepts the common binary output shapes `(1, n_features)`
and `(1, n_features, 2)` (and list output from older versions), selecting the
fraud-class contribution when output is class-specific. Contributions are
sorted by absolute impact; positive log-odds drivers become the first three
plain-English reason-code strings, enriched with their feature values.

This design supports a low-latency target, but does not guarantee a
sub-50-ms SLA. The first call can include warm-up costs; actual latency depends
on hardware, concurrency, model size, and SHAP work. The module measures
end-to-end time, logs target breaches, and should be load-tested in the
deployment environment before any SLA claim. Initialization warms the model
and explainer once; the two local smoke transactions scored in approximately
36–39 ms after warm-up.

Reason-code labels are human-readable candidates for analyst and customer
support workflows, not formal RBI approval. Compliance, model-risk, and
customer communication teams should approve wording and disclosures.

## Dashboard product workflows

- **Live Transaction Risk Simulator:** Three presets make a normal payment,
  large transfer, and night-time balance drain quick to demonstrate. Editable
  transaction fields update the risk gauge, tier/action banner, inference
  latency, reason codes, and signed SHAP contribution chart.
- **Portfolio & Threshold ROI Simulator:** Product managers adjust step-up
  and block thresholds without retraining. The validation prediction file is
  cached and re-routed interactively. The table and chart compare transaction
  volume, estimated fraud saved, OTP friction, false-block churn, and net
  financial impact.

The portfolio model assumes that every fraud transaction assigned to
Step-Up Auth or Auto-Block is prevented. It uses configured average fraud
ticket, OTP, and false-block churn costs; these are illustrative business
assumptions, not approved policy or measured causal savings. The false-block
rate is legitimate transactions auto-blocked divided by all legitimate
validation transactions.

The current demo model was trained on the Phase 1 synthetic fallback, whose
fraud labels are not generated from realistic account-drain behavior. Its
midnight-drain smoke transaction can therefore receive a low score. Replace
synthetic data with representative labeled transactions, then recalibrate
and validate the model before interpreting demo decisions as fraud policy.

The dashboard caches the scoring engine as a resource and caches validation
predictions/metrics as data. File modification times participate in the cache
keys so regenerated Phase 3 artifacts refresh the view.

## 30-second interview demo

1. Open **Live Transaction Risk Simulator** and click **Normal Chai Payment**.
   Point out the low-value ticket, customer baseline, resulting score, and
   instant settlement decision.
2. Click **Suspicious High-Value Transfer**. Show how a transfer that is large
   relative to the customer's history can move into step-up review; highlight
   the highest positive SHAP reason codes.
3. Click **Midnight Account Drain**. Call out the sweep, night-time, and
   velocity signals alongside the chosen operational action.
4. Open **Portfolio & Threshold ROI Simulator** and move the two thresholds.
   Explain how fraud capture, OTP traffic, false-block churn, and estimated
   net impact change together, without retraining.

Close by noting that validation thresholds, costs, and reason-code wording
must be calibrated, operationally tested, and approved before live UPI use.
