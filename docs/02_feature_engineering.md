# Phase 2: Domain-Specific Feature Engineering

## Feature contract

`src/features.py` provides one deterministic, ordered feature contract for
batch training and single-transaction scoring. `FEATURE_COLUMNS` in
`src/config.py` is the authoritative model-input order, and every returned
feature uses `float32`.

| Feature | Formula | Banking / UPI intuition |
| --- | --- | --- |
| `amount_to_balance_ratio` | `amount / (oldbalanceOrg + 1)` | A high fraction of available sender funds may indicate a rapid drain or account takeover. |
| `orig_balance_discrepancy` | `(oldbalanceOrg - amount) - newbalanceOrig` | Highlights sender ledger inconsistencies, including unexpected zeroing after a debit. |
| `dest_balance_discrepancy` | `(oldbalanceDest + amount) - newbalanceDest` | Flags destination-side balance movement inconsistent with the incoming transfer; may help identify pass-through or mule behavior. |
| `is_zero_balance_after` | `1` when `newbalanceOrig == 0` and `amount > 0`, otherwise `0` | Captures a complete sender-account sweep. |
| `hour_of_day` | `step % 24` | Represents the hour-of-day pattern available in PaySim's hourly step field. |
| `is_night_transaction` | `1` when `hour_of_day` is in `(0, 1, 2, 3, 4, 5)`, else `0` | A late-night timing signal; interpret with customer-specific behavior, not as proof of fraud. |
| `is_high_risk_tx_type` | `1` when `type` is `TRANSFER` or `CASH_OUT`, else `0` | Marks transaction types often used to move or withdraw stolen funds. |
| `tx_type_CASH_IN` | `1` when `type == CASH_IN`, else `0` | One-hot transaction-type input. |
| `tx_type_CASH_OUT` | `1` when `type == CASH_OUT`, else `0` | One-hot transaction-type input. |
| `tx_type_DEBIT` | `1` when `type == DEBIT`, else `0` | One-hot transaction-type input. |
| `tx_type_PAYMENT` | `1` when `type == PAYMENT`, else `0` | One-hot transaction-type input. |
| `tx_type_TRANSFER` | `1` when `type == TRANSFER`, else `0` | One-hot transaction-type input. |
| `amount_vs_type_median_ratio` | `amount / (type_median_amount + 1)` | Measures unusual transaction size relative to the transaction's type. |
| `tx_velocity_1h_proxy` | `log1p(count)`; batch count is same-origin transactions in the same `step`, live count is `tx_count_1h` | A burst-frequency signal. PaySim's `step` is an hourly bucket, so this is a proxy, not a precise rolling window. |
| `amount_vs_user_avg_ratio` | `amount / (user_avg_amount_30d + 1)`; falls back to type median when no user average is supplied | Detects deviations from a customer's normal ticket size when a point-in-time 30-day baseline is available. |

Unknown transaction types receive all-zero one-hot and high-risk indicators;
their median baseline falls back to the global reference median.

## Leakage and serving consistency

`compute_reference_stats(df)` returns a dictionary with one median amount per
known transaction type and a global fallback under the `__global__` key. In
model training, split the data first and call this function on the training
split only. Pass that same dictionary to feature engineering for training,
validation, and test rows; never recompute medians from held-out labels or
future transactions. The CLI creates a featured artifact from the available
processed dataset for Phase 2 verification; Phase 3 must recompute reference
statistics from its training partition.

Use `engineer_features` for batch data and
`build_single_transaction_features` for live transactions. They share the
same formulas, median fallback, column order, and output dtypes. For live
scoring, pass the saved training reference statistics, plus a point-in-time
`tx_count_1h` and `user_avg_amount_30d` when available. Defaults are one
transaction and the type median, respectively. Persist/version those
reference statistics alongside the model in the training/inference phase.

The PaySim `step` field only resolves an hour bucket; its batch velocity
feature cannot reproduce a true rolling event-time window. Production
serving should source a point-in-time sender velocity from a shared feature
store and train with a comparable event-time definition to avoid skew.

## Interview talking points

- “I created balance-flow features because fraud often shows up as a drain,
  sweep, or inconsistent movement through a mule account.”
- “I normalized ticket size against transaction-type and customer baselines
  so a large payment is judged in context.”
- “I retained every fraud case in Phase 1, but I would compute all baselines
  from the training split and validate on a representative population.”
- “A night-time or high-risk transaction type is a risk signal, not a block
  rule. I would combine model scores with customer impact, step-up friction,
  false-decline churn, and operational review.”
- “Training and inference use the exact same ordered feature columns. I
  would version the model and its baseline statistics together and monitor
  feature drift and decision outcomes.”
