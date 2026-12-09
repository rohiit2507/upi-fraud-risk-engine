"""Executive dashboard for live fraud scoring and portfolio risk simulation."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.config import (
    AUTO_BLOCK_THRESHOLD,
    AVG_FRAUD_TICKET_INR,
    EXPLAINER_PATH,
    FALSE_BLOCK_CHURN_COST_INR,
    METRICS_PATH,
    MODEL_PATH,
    OTP_FRICTION_COST_INR,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    REF_STATS_PATH,
    STEP_UP_THRESHOLD,
    TRANSACTION_TYPES,
    VALIDATION_PREDICTIONS_PATH,
)
from src.inference import FraudScoringEngine

PRESETS: dict[str, dict[str, Any]] = {
    "Normal Chai Payment": {
        "tx_type": "PAYMENT",
        "amount": 120.0,
        "oldbalanceOrg": 15_000.0,
        "newbalanceOrg": 14_880.0,
        "oldbalanceDest": 2_000.0,
        "newbalanceDest": 2_120.0,
        "hour_of_day": 14,
        "tx_count_1h": 1,
        "user_avg_amount_30d": 250.0,
        "nameOrig": "chai_user@upi",
    },
    "Suspicious High-Value Transfer": {
        "tx_type": "TRANSFER",
        "amount": 42_000.0,
        "oldbalanceOrg": 55_000.0,
        "newbalanceOrg": 13_000.0,
        "oldbalanceDest": 10_000.0,
        "newbalanceDest": 52_000.0,
        "hour_of_day": 16,
        "tx_count_1h": 4,
        "user_avg_amount_30d": 3_500.0,
        "nameOrig": "transfer_user@upi",
    },
    "Midnight Account Drain": {
        "tx_type": "CASH_OUT",
        "amount": 94_500.0,
        "oldbalanceOrg": 95_000.0,
        "newbalanceOrg": 0.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 94_500.0,
        "hour_of_day": 2,
        "tx_count_1h": 7,
        "user_avg_amount_30d": 2_000.0,
        "nameOrig": "drained_user@upi",
    },
}

INPUT_DEFAULTS: dict[str, Any] = {
    "tx_type": "PAYMENT",
    "amount": 120.0,
    "oldbalanceOrg": 15_000.0,
    "newbalanceOrg": 14_880.0,
    "oldbalanceDest": 2_000.0,
    "newbalanceDest": 2_120.0,
    "hour_of_day": 14,
    "tx_count_1h": 1,
    "user_avg_amount_30d": 250.0,
    "nameOrig": "demo_user@upi",
    "auto_calculate_balance": True,
}


@st.cache_resource(show_spinner="Loading fraud scoring assets...")
def load_scoring_engine() -> FraudScoringEngine:
    """Cache one initialized scoring engine per Streamlit process."""
    return FraudScoringEngine()


@st.cache_data(show_spinner=False)
def load_validation_predictions(
    path: str,
    modified_ns: int,
) -> pd.DataFrame:
    """Cache validation predictions and refresh when their file changes."""
    del modified_ns
    predictions = pd.read_parquet(path)
    required = {"isFraud", "risk_score", "amount", "type"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(
            f"Validation predictions are missing columns: {missing}"
        )
    return predictions


@st.cache_data(show_spinner=False)
def load_validation_metrics(path: str, modified_ns: int) -> dict[str, Any]:
    """Cache saved model metrics and refresh when the JSON file changes."""
    del modified_ns
    with Path(path).open("r", encoding="utf-8") as metrics_file:
        metrics = json.load(metrics_file)
    return metrics


@st.cache_resource(show_spinner=False)
def ensure_required_assets() -> bool:
    """Generate missing demo artifacts once before rendering the dashboard."""
    required_paths = (
        MODEL_PATH,
        EXPLAINER_PATH,
        REF_STATS_PATH,
        VALIDATION_PREDICTIONS_PATH,
        METRICS_PATH,
    )
    if all(path.is_file() for path in required_paths):
        return True

    with st.spinner(
        "Preparing missing demo data and model artifacts. "
        "This can take a few minutes on first launch..."
    ):
        from src.data_prep import main as prepare_data
        from src.train import main as train_model

        if not PROCESSED_DATA_PATH.is_file():
            prep_args = (
                [] if RAW_DATA_PATH.is_file() else ["--synthetic-fallback"]
            )
            prepare_data(prep_args)
        train_model()

    missing = [path for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Bootstrap did not create required artifacts: "
            + ", ".join(str(path) for path in missing)
        )
    return True


def set_preset(name: str) -> None:
    """Write a demo preset to widget state before inputs are rendered."""
    for key, value in PRESETS[name].items():
        st.session_state[key] = value
    st.session_state["auto_calculate_balance"] = False


def _tier_labels(
    risk_scores: np.ndarray,
    step_up_threshold: int,
    auto_block_threshold: int,
) -> np.ndarray:
    """Assign scores to mutually exclusive portfolio decision tiers."""
    return np.select(
        [
            risk_scores >= auto_block_threshold,
            risk_scores >= step_up_threshold,
        ],
        ["Auto-Block", "Step-Up Auth"],
        default="Auto-Approve",
    )


def simulate_portfolio(
    predictions: pd.DataFrame,
    step_up_threshold: int,
    auto_block_threshold: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Estimate fraud savings and customer costs for portfolio thresholds.

    Assumes fraud in either Step-Up or Auto-Block tiers is prevented.
    """
    if not 0 <= step_up_threshold < auto_block_threshold <= 1000:
        raise ValueError(
            "Thresholds must satisfy 0 <= step-up < auto-block <= 1000."
        )

    labels = predictions["isFraud"].to_numpy(dtype="int32")
    risk_scores = predictions["risk_score"].to_numpy(dtype="int32")
    tiers = _tier_labels(risk_scores, step_up_threshold, auto_block_threshold)
    rows = []

    for tier in ("Auto-Approve", "Step-Up Auth", "Auto-Block"):
        mask = tiers == tier
        tier_labels = labels[mask]
        fraud_count = int(np.count_nonzero(tier_labels == 1))
        legit_count = int(np.count_nonzero(tier_labels == 0))
        fraud_saved = (
            fraud_count * AVG_FRAUD_TICKET_INR
            if tier != "Auto-Approve"
            else 0
        )
        otp_cost = (
            int(np.count_nonzero(mask)) * OTP_FRICTION_COST_INR
            if tier == "Step-Up Auth"
            else 0
        )
        churn_cost = (
            legit_count * FALSE_BLOCK_CHURN_COST_INR
            if tier == "Auto-Block"
            else 0
        )
        total_cost = otp_cost + churn_cost
        rows.append(
            {
                "Tier": tier,
                "Transactions": int(np.count_nonzero(mask)),
                "Fraud Saved (₹)": int(fraud_saved),
                "OTP Friction (₹)": int(otp_cost),
                "False-Block Churn (₹)": int(churn_cost),
                "Customer Cost (₹)": int(total_cost),
                "Net Financial Impact (₹)": int(fraud_saved - total_cost),
                "Fraud Cases": fraud_count,
                "Legitimate Cases": legit_count,
            }
        )

    table = pd.DataFrame(rows)
    total_row = {
        column: (
            "Portfolio Total"
            if column == "Tier"
            else int(table[column].sum())
        )
        for column in table.columns
    }
    table = pd.concat((table, pd.DataFrame([total_row])), ignore_index=True)

    total_fraud = int(np.count_nonzero(labels == 1))
    captured_fraud = sum(
        int(row["Fraud Cases"])
        for row in rows
        if row["Tier"] != "Auto-Approve"
    )
    step_up_count = int(
        rows[1]["Transactions"]
    )
    legitimate_count = int(np.count_nonzero(labels == 0))
    blocked_false_positives = int(rows[2]["Legitimate Cases"])
    kpis = {
        "fraud_saved_inr": float(table.iloc[-1]["Fraud Saved (₹)"]),
        "fraud_capture_rate": (
            captured_fraud / total_fraud if total_fraud else 0.0
        ),
        "step_up_traffic": (
            step_up_count / len(predictions) if len(predictions) else 0.0
        ),
        "auto_block_false_positive_rate": (
            blocked_false_positives / legitimate_count
            if legitimate_count
            else 0.0
        ),
    }
    return table, kpis


def _render_gauge(
    risk_score: int,
    step_up_threshold: int,
    auto_block_threshold: int,
) -> None:
    """Render the configured approve, step-up, and block score bands."""
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_score,
            title={"text": "Fraud Risk Score / 1000"},
            gauge={
                "axis": {"range": [0, 1000]},
                "bar": {"color": "#172554"},
                "steps": [
                    {
                        "range": [0, step_up_threshold],
                        "color": "#bbf7d0",
                    },
                    {
                        "range": [step_up_threshold, auto_block_threshold],
                        "color": "#fde68a",
                    },
                    {
                        "range": [auto_block_threshold, 1000],
                        "color": "#fecaca",
                    },
                ],
                "threshold": {
                    "line": {"color": "#111827", "width": 4},
                    "thickness": 0.8,
                    "value": risk_score,
                },
            },
        )
    )
    figure.update_layout(
        height=280,
        margin={"t": 55, "b": 10, "l": 25, "r": 25},
    )
    st.plotly_chart(figure, use_container_width=True)


def _render_shap_contributions(result: dict[str, Any]) -> None:
    """Show positive and negative SHAP contributions for a live score."""
    contributions = result["shap_contributions"]
    labels = [item["label"] for item in contributions]
    impacts = [item["shap_impact"] for item in contributions]
    colors = [
        "#dc2626" if impact > 0 else "#16a34a" for impact in impacts
    ]
    figure = go.Figure(
        go.Bar(
            x=impacts,
            y=labels,
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<br>SHAP impact: %{x:.4f}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Feature contributions (log-odds impact)",
        xaxis_title="SHAP impact",
        yaxis_title="",
        height=470,
        margin={"t": 55, "b": 40, "l": 20, "r": 20},
    )
    figure.update_yaxes(autorange="reversed")
    st.plotly_chart(figure, use_container_width=True)


def _render_live_simulator(engine: FraudScoringEngine) -> None:
    """Render transaction controls and real-time decision explanation."""
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.subheader("Transaction input")
        button_columns = st.columns(3)
        for column, preset_name in zip(button_columns, PRESETS):
            if column.button(preset_name, use_container_width=True):
                set_preset(preset_name)
                st.rerun()

        tx_type = st.selectbox(
            "Transaction type",
            TRANSACTION_TYPES,
            key="tx_type",
        )
        name_orig = st.text_input(
            "Origin account / VPA",
            key="nameOrig",
        )
        amount = st.number_input(
            "Transaction amount (₹)",
            min_value=0.0,
            step=100.0,
            key="amount",
        )
        old_balance_org = st.number_input(
            "Sender balance before (₹)",
            min_value=0.0,
            step=500.0,
            key="oldbalanceOrg",
        )
        auto_calculate = st.checkbox(
            "Auto-calculate sender balance after transaction",
            key="auto_calculate_balance",
        )
        if auto_calculate:
            if tx_type == "CASH_IN":
                new_balance_org = old_balance_org + amount
            else:
                new_balance_org = max(old_balance_org - amount, 0.0)
            st.number_input(
                "Sender balance after (₹)",
                min_value=0.0,
                value=float(new_balance_org),
                disabled=True,
            )
        else:
            new_balance_org = st.number_input(
                "Sender balance after (₹)",
                min_value=0.0,
                step=500.0,
                key="newbalanceOrg",
            )
        old_balance_dest = st.number_input(
            "Destination balance before (₹)",
            min_value=0.0,
            step=500.0,
            key="oldbalanceDest",
        )
        new_balance_dest = st.number_input(
            "Destination balance after (₹)",
            min_value=0.0,
            step=500.0,
            key="newbalanceDest",
        )
        hour = st.slider(
            "Hour of day",
            min_value=0,
            max_value=23,
            key="hour_of_day",
        )
        tx_count = st.slider(
            "Transactions in the last hour",
            min_value=1,
            max_value=20,
            key="tx_count_1h",
        )
        user_average = st.number_input(
            "User average ticket, last 30 days (₹)",
            min_value=0.0,
            step=100.0,
            key="user_avg_amount_30d",
        )

        transaction = {
            "type": tx_type,
            "amount": amount,
            "step": hour,
            "nameOrig": name_orig,
            "oldbalanceOrg": old_balance_org,
            "newbalanceOrig": new_balance_org,
            "oldbalanceDest": old_balance_dest,
            "newbalanceDest": new_balance_dest,
            "tx_count_1h": tx_count,
            "user_avg_amount_30d": user_average,
        }

    step_up_threshold = int(st.session_state["portfolio_step_up"])
    auto_block_threshold = int(st.session_state["portfolio_auto_block"])
    with right:
        st.subheader("Real-time risk decision")
        try:
            result = engine.score_transaction(
                transaction,
                step_up_threshold=step_up_threshold,
                auto_block_threshold=auto_block_threshold,
            )
        except ValueError as error:
            st.error(f"Cannot score transaction: {error}")
            return

        _render_gauge(
            result["risk_score"],
            step_up_threshold,
            auto_block_threshold,
        )
        message = (
            f"**{result['tier']}** — {result['action']}  \n"
            f"Fraud probability: **{result['fraud_prob']:.2%}**  |  "
            f"Inference latency: **{result['latency_ms']:.2f} ms**"
        )
        if result["tier"] == "Auto-Approve":
            st.success(message)
        elif result["tier"] == "Step-Up Auth":
            st.warning(message)
        else:
            st.error(message)

        st.markdown("#### Reason codes for analyst review")
        if result["reason_codes"]:
            for reason in result["reason_codes"]:
                st.markdown(f"- {reason}")
        else:
            st.caption("No positive SHAP reason codes for this transaction.")
        _render_shap_contributions(result)


def _render_portfolio_simulator(
    predictions: pd.DataFrame,
) -> None:
    """Render editable routing thresholds and portfolio financial impact."""
    step_up_threshold = st.slider(
        "Step-Up Auth Threshold",
        min_value=0,
        max_value=999,
        key="portfolio_step_up",
        help="Scores at or above this value require step-up authentication.",
    )
    current_auto_block = int(
        st.session_state.get("portfolio_auto_block", AUTO_BLOCK_THRESHOLD)
    )
    if current_auto_block <= step_up_threshold:
        st.session_state["portfolio_auto_block"] = step_up_threshold + 1
    auto_block_threshold = st.slider(
        "Auto-Block Threshold",
        min_value=step_up_threshold + 1,
        max_value=1000,
        key="portfolio_auto_block",
        help="Scores at or above this value are blocked.",
    )
    table, kpis = simulate_portfolio(
        predictions,
        step_up_threshold,
        auto_block_threshold,
    )

    st.caption(
        "Simulation assumption: every fraud transaction in Step-Up or "
        "Auto-Block is prevented. Thresholds operate on validation risk "
        "scores and do not retrain the model."
    )
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Fraud Saved (₹)": st.column_config.NumberColumn(
                format="₹%,.0f"
            ),
            "OTP Friction (₹)": st.column_config.NumberColumn(
                format="₹%,.0f"
            ),
            "False-Block Churn (₹)": st.column_config.NumberColumn(
                format="₹%,.0f"
            ),
            "Customer Cost (₹)": st.column_config.NumberColumn(
                format="₹%,.0f"
            ),
            "Net Financial Impact (₹)": st.column_config.NumberColumn(
                format="₹%,.0f"
            ),
        },
    )

    figure = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Tier distribution (transactions)",
            "Estimated portfolio impact (₹)",
        ),
        horizontal_spacing=0.12,
    )
    tier_rows = table.iloc[:3]
    figure.add_trace(
        go.Bar(
            x=tier_rows["Tier"],
            y=tier_rows["Transactions"],
            name="Transactions",
            marker_color=["#22c55e", "#f59e0b", "#ef4444"],
        ),
        row=1,
        col=1,
    )
    for column, name, color in (
        ("Fraud Saved (₹)", "Fraud Saved", "#2563eb"),
        ("Customer Cost (₹)", "Customer Cost", "#f97316"),
        ("Net Financial Impact (₹)", "Net Impact", "#16a34a"),
    ):
        figure.add_trace(
            go.Bar(
                x=tier_rows["Tier"],
                y=tier_rows[column],
                name=name,
                marker_color=color,
            ),
            row=1,
            col=2,
        )
    figure.update_layout(
        barmode="group",
        height=430,
        legend={"orientation": "h", "y": -0.22},
        margin={"t": 70, "b": 80, "l": 35, "r": 20},
    )
    figure.update_yaxes(title_text="Transactions", row=1, col=1)
    figure.update_yaxes(
        title_text="INR",
        tickprefix="₹",
        separatethousands=True,
        row=1,
        col=2,
    )
    st.plotly_chart(figure, use_container_width=True)
    st.caption(
        f"Fraud capture: {kpis['fraud_capture_rate']:.2%} | "
        f"Step-up traffic: {kpis['step_up_traffic']:.2%} | "
        "False-block rate: "
        f"{kpis['auto_block_false_positive_rate']:.2%}"
    )


def main() -> None:
    """Render the executive product and fraud-operations dashboard."""
    st.set_page_config(
        page_title="UPI Fraud & Risk Control Room",
        page_icon="🛡️",
        layout="wide",
    )
    for key, value in INPUT_DEFAULTS.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("portfolio_step_up", STEP_UP_THRESHOLD)
    st.session_state.setdefault(
        "portfolio_auto_block", AUTO_BLOCK_THRESHOLD
    )
    if st.session_state["portfolio_auto_block"] <= st.session_state[
        "portfolio_step_up"
    ]:
        st.session_state["portfolio_auto_block"] = min(
            int(st.session_state["portfolio_step_up"]) + 1,
            1000,
        )

    st.title("UPI Fraud & Risk Control Room")
    st.caption(
        "Real-time transaction decisions and portfolio-level risk appetite "
        "simulation"
    )

    try:
        ensure_required_assets()
        predictions = load_validation_predictions(
            str(VALIDATION_PREDICTIONS_PATH),
            VALIDATION_PREDICTIONS_PATH.stat().st_mtime_ns,
        )
        validation_metrics = load_validation_metrics(
            str(METRICS_PATH),
            METRICS_PATH.stat().st_mtime_ns,
        )
        engine = load_scoring_engine()
    except FileNotFoundError as error:
        st.error(f"Scoring artifact unavailable: {error}")
        st.stop()

    current_step_up = int(st.session_state["portfolio_step_up"])
    current_auto_block = int(st.session_state["portfolio_auto_block"])
    _, kpis = simulate_portfolio(
        predictions,
        current_step_up,
        current_auto_block,
    )
    st.subheader("Validation portfolio snapshot")
    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Simulated Fraud Loss Prevented (₹)",
        f"₹{kpis['fraud_saved_inr']:,.0f}",
    )
    metric_columns[1].metric(
        "Fraud Capture Rate (Recall %)",
        f"{kpis['fraud_capture_rate']:.2%}",
    )
    metric_columns[2].metric(
        "Step-Up Auth (OTP) Traffic (%)",
        f"{kpis['step_up_traffic']:.2%}",
    )
    metric_columns[3].metric(
        "Auto-Block False Positive Rate (%)",
        f"{kpis['auto_block_false_positive_rate']:.2%}",
    )
    st.caption(
        f"Validation rows: {len(predictions):,} | "
        f"Model PR-AUC: {validation_metrics['pr_auc']:.4f} | "
        f"ROC-AUC: {validation_metrics['roc_auc']:.4f} | "
        "Assumed savings use average fraud ticket value."
    )

    live_tab, portfolio_tab = st.tabs(
        [
            "Live Transaction Risk Simulator",
            "Portfolio & Threshold ROI Simulator",
        ]
    )
    with live_tab:
        _render_live_simulator(engine)
    with portfolio_tab:
        st.subheader("Product Manager Portfolio & Threshold ROI Simulator")
        _render_portfolio_simulator(predictions)


if __name__ == "__main__":
    main()
