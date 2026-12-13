"""Streamlit dashboard for adaptive auto-insurance fraud detection."""
from __future__ import annotations

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from src.data_prep import prepare_data
from src.model_comparison import run_comparison
from src.pdf_report import build_performance_pdf


CACHE_DIR = Path("models/comparison_cache")
CACHE_VERSION = "adaptive-v11-xgb-pr-auc-tuning"
COMPARISON_RESULT_SCHEMA = "validation-recall-first-f1-v4"
COMPARISON_MODELS = ("Logistic Regression", "XGBoost")


def _is_current_comparison(comparison: object) -> bool:
    """Accept only a result produced by the active two-model evaluation design."""
    try:
        selection = comparison.details["threshold_selection"]
        return (tuple(comparison.metrics["Algorithm"].tolist()) == COMPARISON_MODELS
                and selection["objective"] == "validation_recall_first_f1"
                and all({"selected_threshold", "validation_f1", "validation_recall",
                         "validation_specificity", "validation_flagged_rate"}
                        <= set(selection[name]) for name in COMPARISON_MODELS)
                and {"same_test_split", "test_rows", "logistic_threshold", "xgb_threshold",
                     "binary_predictions_identical", "different_prediction_count", "probabilities_identical",
                     "different_probability_count", "probability_mean_absolute_difference",
                     "logistic_confusion_matrix", "xgb_confusion_matrix"}
                    <= set(comparison.details["prediction_diagnostics"]))
    except (AttributeError, KeyError, TypeError):
        return False


def _is_current_comparison_cache(cached: object) -> bool:
    """Accept only cache payloads produced by this exact two-model comparison."""
    return (isinstance(cached, dict)
            and cached.get("version") == CACHE_VERSION
            and cached.get("result_schema") == COMPARISON_RESULT_SCHEMA
            and tuple(cached.get("models", ())) == COMPARISON_MODELS
            and _is_current_comparison(cached.get("comparison")))


def cached_comparison(content: bytes):
    """Reuse completed results for the exact upload instead of retraining on reruns."""
    fingerprint = sha256(CACHE_VERSION.encode() + content).hexdigest()
    path = CACHE_DIR / f"comparison_{fingerprint}.joblib"
    if path.exists():
        try:
            cached = joblib.load(path)
            if _is_current_comparison_cache(cached):
                return cached["comparison"], True
        except Exception:
            pass
    result = run_comparison(pd.read_csv(BytesIO(content)), search_iterations=30)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    joblib.dump({"version": CACHE_VERSION, "result_schema": COMPARISON_RESULT_SCHEMA,
                 "models": COMPARISON_MODELS, "comparison": result}, temporary)
    temporary.replace(path)
    return result, False


def score_claims(data: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    features, _, _ = prepare_data(data, training=False)
    missing = set(bundle["features"]) - set(features.columns)
    if missing:
        raise ValueError("The scoring dataset is missing model features: " + ", ".join(sorted(missing)))
    scored = data.copy()
    probability = bundle["pipeline"].predict_proba(features[bundle["features"]])[:, 1]
    scored["fraud_probability"] = probability
    scored["risk_score"] = (probability * 100).round(1)
    scored["investigate"] = probability >= bundle["threshold"]
    scored["risk_band"] = pd.cut(probability, [-.01, .25, .50, .75, 1], labels=["Low", "Moderate", "High", "Critical"])
    return scored.sort_values("fraud_probability", ascending=False)


def confusion_chart(matrix: dict, title: str):
    values = pd.DataFrame([
        {"Actual": "Genuine", "Prediction": "Genuine", "Count": matrix["true_negative"]},
        {"Actual": "Genuine", "Prediction": "Fraud", "Count": matrix["false_positive"]},
        {"Actual": "Fraud", "Prediction": "Genuine", "Count": matrix["false_negative"]},
        {"Actual": "Fraud", "Prediction": "Fraud", "Count": matrix["true_positive"]},
    ])
    return alt.Chart(values, title=title).mark_rect().encode(
        x="Prediction:N", y="Actual:N", color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues")),
        tooltip=["Actual", "Prediction", "Count"]
    ).properties(height=220)


st.set_page_config(page_title="FraudShield", page_icon="🛡️", layout="wide")
st.markdown("""<style>
.stApp { background: #f7f9fc; } [data-testid="stSidebar"] { background: #102A43; }
[data-testid="stSidebar"] * { color: #f8fafc !important; }
.stApp [data-testid="stMain"] { color: #102A43 !important; }
.stApp [data-testid="stMain"] p, .stApp [data-testid="stMain"] h1, .stApp [data-testid="stMain"] h2,
.stApp [data-testid="stMain"] h3, .stApp [data-testid="stMain"] label,
.stApp [data-testid="stMain"] [data-testid="stMetricLabel"] *,
.stApp [data-testid="stMain"] [data-testid="stMetricValue"] *,
.stApp [data-testid="stMain"] [data-testid="stMetricDelta"] * { color: #102A43 !important; }
.stApp [data-testid="stMain"] [data-baseweb="tab"] { color: #334E68 !important; }
.stApp [data-testid="stMain"] [aria-selected="true"] { color: #0F5E9C !important; }
.stApp [data-testid="stMain"] [data-testid="stAlert"] * { color: #102A43 !important; }
.stApp [data-testid="stMain"] .stButton > button { color: #FFFFFF !important; background: #0F5E9C; border-color: #0F5E9C; }
.hero { background: linear-gradient(120deg,#102A43,#1E5A87); border-radius:18px; padding:1.7rem 2rem; color:white; margin-bottom:1rem; }
.stApp [data-testid="stMain"] .hero h1 { color: white !important; margin:0; }
.stApp [data-testid="stMain"] .hero p { color:#d9eaf7 !important; margin:.35rem 0 0; }
[data-testid="stMetric"] { background:white; border:1px solid #dce5ef; border-radius:12px; padding:.75rem; }
</style>""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## FraudShield")
    st.caption("Insurance investigation workspace")
    st.divider()
    st.markdown("Upload labelled claims data, run the cached model comparison, then review claim risk and financial exposure.")
    st.caption("Decision-support only. Scores prioritise human review and must not automatically determine claim outcomes.")

st.markdown("<div class='hero'><h1>Auto-Insurance Fraud Detection</h1><p>Prioritise claims for human investigation using historical, anonymised claims data.</p></div>", unsafe_allow_html=True)
uploaded = st.file_uploader("Upload labelled claims data (CSV)", type="csv")
if uploaded is None:
    st.info("Upload a CSV with a recognizable binary fraud target such as `fraud reported` (Y/N) or `is_fraud` (1/0).")
    st.stop()

try:
    content = uploaded.getvalue()
    claims = pd.read_csv(BytesIO(content))
    _, labels, schema = prepare_data(claims, training=True)
except Exception as error:
    st.error(f"Dataset validation failed: {error}")
    st.stop()

upload_fingerprint = sha256(content).hexdigest()
if st.session_state.get("upload_fingerprint") != upload_fingerprint:
    # Do not show a prior upload's model, metrics, or claim scores against new data.
    for key in ("comparison", "model", "scored"):
        st.session_state.pop(key, None)
    st.session_state["upload_fingerprint"] = upload_fingerprint
if st.session_state.get("comparison_version") != CACHE_VERSION:
    # A running Streamlit session can otherwise retain results created by an older app version.
    for key in ("comparison", "model", "scored"):
        st.session_state.pop(key, None)
    st.session_state["comparison_version"] = CACHE_VERSION
if st.session_state.get("comparison_result_schema") != COMPARISON_RESULT_SCHEMA:
    # A version-matched cache can still predate the current result structure.
    for key in ("comparison", "model", "scored"):
        st.session_state.pop(key, None)
    st.session_state["comparison_result_schema"] = COMPARISON_RESULT_SCHEMA
if "comparison" in st.session_state and not _is_current_comparison(st.session_state["comparison"]):
    # Hot reloads can retain an older in-memory result even after a cache-version change.
    for key in ("comparison", "model", "scored"):
        st.session_state.pop(key, None)

st.success(f"Validated {len(labels):,} labelled claims. Target: `{schema['target_column']}` (fraud rate {labels.mean():.1%}).")
fraud_tab, risk_tab, trends_tab, impact_tab, performance_tab, compliance_tab = st.tabs([
    "Fraud Detection", "Claim Risk Analysis", "Fraud Trends", "Financial Impact", "Model Performance", "Regulatory Compliance"
])

with fraud_tab:
    st.subheader("Fraud detection")
    left, middle, right = st.columns(3)
    left.metric("Labelled claims", f"{len(labels):,}")
    middle.metric("Known fraud rate", f"{labels.mean():.2%}")
    right.metric("Usable model features", len(schema["features"]))
    outcome_counts = (labels.map({0: "Genuine", 1: "Fraud"}).value_counts()
                      .rename_axis("Claim outcome").reset_index(name="Claims"))
    st.altair_chart(
        alt.Chart(outcome_counts, title="Known claim outcomes").mark_bar(cornerRadiusTopRight=5).encode(
            x=alt.X("Claim outcome:N", title=None), y=alt.Y("Claims:Q", title="Number of claims"),
            color=alt.Color("Claim outcome:N", scale=alt.Scale(domain=["Genuine", "Fraud"], range=["#4C78A8", "#D9534F"]), legend=None),
            tooltip=["Claim outcome", "Claims"]
        ).properties(height=250), use_container_width=True
    )
    st.caption("Run the comparison to generate claim-level risk scores and model results for review.")
    if st.button("Train and compare models", type="primary"):
        try:
            with st.spinner("Training Logistic Regression and XGBoost on the same stratified split..."):
                comparison, reused = cached_comparison(content)
            st.session_state["comparison"] = comparison
            st.session_state["model"] = comparison.xgb_bundle
            st.session_state["comparison_result_schema"] = COMPARISON_RESULT_SCHEMA
            st.success("Loaded prior results for this exact dataset." if reused else "Model comparison complete.")
        except Exception as error:
            st.error(f"Model comparison failed: {error}")
    if "comparison" not in st.session_state:
        st.info("Run the model comparison to create fraud probabilities and performance results.")
    else:
        overview = st.session_state["comparison"].metrics.melt(
            id_vars="Algorithm", value_vars=["accuracy", "precision", "recall", "specificity", "f1_score", "roc_auc", "pr_auc"],
            var_name="Metric", value_name="Score"
        )
        overview["Metric"] = overview["Metric"].replace({"recall": "Recall", "specificity": "Specificity", "f1_score": "F1-score", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "accuracy": "Accuracy", "precision": "Precision"})
        st.altair_chart(
            alt.Chart(overview, title="Held-out model performance").mark_bar().encode(
                x=alt.X("Metric:N", title=None), y=alt.Y("Score:Q", title="Score", axis=alt.Axis(format="%")),
                color="Algorithm:N", xOffset="Algorithm:N", tooltip=["Algorithm", "Metric", alt.Tooltip("Score", format=".2%")]
            ).properties(height=290), use_container_width=True
        )

comparison = st.session_state.get("comparison")
with risk_tab:
    st.subheader("Claim risk analysis")
    if comparison is None:
        st.info("Train the models first to score individual claims.")
    elif st.button("Score uploaded claims"):
        try:
            st.session_state["scored"] = score_claims(claims, comparison.xgb_bundle)
        except Exception as error:
            st.error(f"Scoring failed: {error}")
    scored = st.session_state.get("scored")
    if scored is not None:
        flagged = int(scored["investigate"].sum())
        first, second, third = st.columns(3)
        first.metric("Claims for review", f"{flagged:,}")
        second.metric("Average risk score", f"{scored['risk_score'].mean():.1f}/100")
        third.metric("Critical-risk claims", int((scored["risk_band"] == "Critical").sum()))
        st.bar_chart(scored["risk_band"].value_counts().reindex(["Low", "Moderate", "High", "Critical"]).fillna(0))
        st.dataframe(scored.head(100), use_container_width=True, hide_index=True)
        st.download_button("Download scored claims", scored.to_csv(index=False).encode(), "insurance_claim_risk_scores.csv", "text/csv")

with trends_tab:
    st.subheader("Fraud trends")
    trend = pd.DataFrame({"Outcome": labels.map({0: "Genuine", 1: "Fraud"})})
    st.bar_chart(trend["Outcome"].value_counts())
    if schema["date_columns"]:
        date_column = schema["date_columns"][0]
        dates = pd.to_datetime(claims.loc[labels.index, date_column], errors="coerce", format="%m/%d/%Y")
        by_month = pd.DataFrame({"month": dates.dt.to_period("M").astype("string"), "fraud": labels}).dropna()
        if not by_month.empty:
            monthly = by_month.groupby("month", as_index=False).agg(fraud_rate=("fraud", "mean"), claims=("fraud", "size"))
            st.caption(f"Fraud rate by month, using `{date_column}`")
            st.altair_chart(alt.Chart(monthly).mark_line(point=True).encode(x="month:O", y=alt.Y("fraud_rate:Q", axis=alt.Axis(format="%")), tooltip=["month", "claims", alt.Tooltip("fraud_rate", format=".2%")]), use_container_width=True)
    else:
        st.info("Add a date-named column to view time-based fraud trends.")

with impact_tab:
    st.subheader("Financial impact")
    if comparison is None:
        st.info("Train the models to calculate hold-out financial exposure.")
    else:
        impact = comparison.details["XGBoost"]["financial_impact_aud"]
        a, b, c = st.columns(3)
        a.metric("Test claim value", f"${impact['test_claim_value']:,.0f}")
        b.metric("Confirmed fraud value", f"${impact['confirmed_fraud_value']:,.0f}")
        c.metric("Fraud value correctly prioritised", f"${impact['potential_fraud_value_prioritised']:,.0f}")
        st.caption(impact["note"])
    st.markdown(Path("docs/financial_recommendations.md").read_text(encoding="utf-8"))

with performance_tab:
    st.subheader("Model performance")
    if comparison is None:
        st.info("Run the model comparison to view held-out test results.")
    else:
        # `comparison.metrics` deliberately remains two independent model rows.
        # Pivot only for display so every metric is an easy side-by-side comparison.
        displayed_metrics = ["accuracy", "precision", "recall", "specificity", "f1_score", "roc_auc", "pr_auc"]
        metric_labels = {
            "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall/Sensitivity",
            "specificity": "Specificity", "f1_score": "F1-score", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
        }
        comparison_table = (comparison.metrics.set_index("Algorithm")[displayed_metrics].T
                            .rename(index=metric_labels).rename_axis("Metric").reset_index())
        st.dataframe(
            comparison_table.style.format({name: "{:.2%}" for name in COMPARISON_MODELS}),
            use_container_width=True,
            hide_index=True,
        )
        detail = comparison.details
        model_names = comparison.metrics["Algorithm"].tolist()
        winner = max(model_names, key=lambda name: detail[name]["roc_auc"])
        st.success(f"Highest held-out ROC-AUC: {winner}. All reported metrics are calculated from the unchanged test set.")
        for column, name in zip(st.columns(len(model_names)), model_names):
            with column:
                st.altair_chart(confusion_chart(detail[name]["confusion_matrix"], f"{name} confusion matrix"), use_container_width=True)
        diagnostics = detail["prediction_diagnostics"]
        threshold_selection = detail["threshold_selection"]
        st.subheader("Independent-model verification")
        verification = pd.DataFrame([
            {"Check": "Same held-out test split", "Result": diagnostics["same_test_split"]},
            {"Check": "Held-out claims", "Result": diagnostics["test_rows"]},
            {"Check": "Logistic Regression threshold", "Result": f"{diagnostics['logistic_threshold']:.2f}"},
            {"Check": "Logistic validation recall", "Result": f"{threshold_selection['Logistic Regression']['validation_recall']:.2%}"},
            {"Check": "Logistic validation F1", "Result": f"{threshold_selection['Logistic Regression']['validation_f1']:.2%}"},
            {"Check": "XGBoost threshold", "Result": f"{diagnostics['xgb_threshold']:.2f}"},
            {"Check": "XGBoost validation recall", "Result": f"{threshold_selection['XGBoost']['validation_recall']:.2%}"},
            {"Check": "XGBoost validation F1", "Result": f"{threshold_selection['XGBoost']['validation_f1']:.2%}"},
            {"Check": "Binary prediction arrays identical", "Result": diagnostics["binary_predictions_identical"]},
            {"Check": "Different binary predictions", "Result": diagnostics["different_prediction_count"]},
            {"Check": "Probability arrays identical", "Result": diagnostics["probabilities_identical"]},
            {"Check": "Different probability predictions", "Result": diagnostics["different_probability_count"]},
            {"Check": "Mean absolute probability difference", "Result": f"{diagnostics['probability_mean_absolute_difference']:.6f}"},
        ])
        st.dataframe(verification, use_container_width=True, hide_index=True)
        st.caption(
            "Matching aggregate metrics can be genuine when distinct claim-level predictions yield the same "
            "true-positive, false-positive, true-negative, and false-negative totals. The checks above verify "
            "that this comparison did not reuse either model's outputs."
        )
        roc = pd.concat([curve["roc"].assign(Model=name) for name, curve in comparison.curves.items()])
        st.altair_chart(alt.Chart(roc).mark_line().encode(x=alt.X("false_positive_rate", title="False positive rate"), y=alt.Y("true_positive_rate", title="True positive rate"), color="Model", tooltip=["Model", "false_positive_rate", "true_positive_rate"]), use_container_width=True)
        st.subheader("Major fraud risk factors (XGBoost)")
        importance = comparison.feature_importance
        st.altair_chart(alt.Chart(importance).mark_bar().encode(x="Importance:Q", y=alt.Y("Feature:N", sort="-x"), tooltip=["Feature", alt.Tooltip("Importance", format=".3f")]), use_container_width=True)
        st.caption("Feature importance identifies predictors associated with model risk estimates; it does not establish causation or prove fraud.")
        report = detail["XGBoost"]
        st.download_button("Download performance PDF", build_performance_pdf(report), "fraudshield_performance_report.pdf", "application/pdf")
        st.download_button("Download raw comparison", json.dumps({"metrics": comparison.metrics.to_dict("records"), "details": detail}, indent=2, default=str), "model_comparison.json", "application/json")

with compliance_tab:
    st.subheader("Australian regulatory compliance")
    st.markdown(Path("docs/australian_compliance.md").read_text(encoding="utf-8"))
    st.caption("This section is separate from the decision-support dashboard and is not legal advice.")

with st.expander("Technical Details"):
    st.write("The app infers numeric and categorical fields, median/mode-imputes missing values, one-hot encodes categories, derives calendar features from date columns, excludes recognized IDs, and uses a stratified 80/20 train/test evaluation. Logistic Regression and XGBoost use the same fitted preprocessing and test data. Their thresholds are selected from training-only validation claims to maximise F1 while avoiding an impractically high false-positive rate.")
    st.json({"target": schema["target_column"], "date_columns": schema["date_columns"], "excluded_identifiers": schema["excluded_identifiers"], "numeric_features": len(schema["numeric"]), "categorical_features": len(schema["categorical"])})
