import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import streamlit as st
import pandas as pd
import plotly.express as px
from risklens.config import DATA_PATH,METRICS_PATH,ANOMALY_PATH
from risklens.analytics import portfolio_summary
from risklens.agent import run_agent_workflow

st.set_page_config(page_title="RiskLens AI",page_icon="📊",layout="wide")
st.title("RiskLens AI")
st.caption("Agentic Capital Risk Analytics & Model Validation — synthetic-data demonstration")
if not DATA_PATH.exists() or not METRICS_PATH.exists():
    st.warning("Run python scripts/run_pipeline.py from the project root first.")
    st.stop()
summary=portfolio_summary(); overall=summary["overall"]
cols=st.columns(4)
cols[0].metric("Loans analyzed",f"{int(overall['loan_count']):,}")
cols[1].metric("Total exposure",f"${overall['total_exposure']:,.0f}")
cols[2].metric("Observed default rate",f"{overall['observed_default_rate_pct']:.2f}%")
cols[3].metric("Average credit score",f"{overall['avg_credit_score']:.0f}")
metrics=json.loads(METRICS_PATH.read_text())
st.subheader("Model validation")
cols=st.columns(4)
for col,label,key in zip(cols,["ROC-AUC","Precision","Recall","F1"],["roc_auc","precision","recall","f1"]):
    col.metric(label,metrics[key])
st.caption(f"Decision threshold: {metrics.get('threshold', 0.5):.3f} · Selected on validation data; metrics below are from the held-out test set.")
with st.expander("Model validation details"):
    st.json({"data_split": metrics.get("split"), "balanced_accuracy": metrics.get("balanced_accuracy"),
             "precision_recall_auc": metrics.get("pr_auc"), "confusion_matrix": metrics.get("confusion_matrix"),
             "threshold_selection": metrics.get("threshold_selection")})
left,right=st.columns(2)
with left: st.plotly_chart(px.bar(pd.DataFrame(summary["by_region"]),x="region",y="exposure",title="Exposure by region"),use_container_width=True)
with right: st.plotly_chart(px.bar(pd.DataFrame(summary["by_purpose"]),x="loan_purpose",y="default_rate_pct",title="Default rate by purpose (%)"),use_container_width=True)

st.subheader("Individual loan risk assessment")
st.caption("Enter a hypothetical applicant profile to estimate default risk using the trained model.")
with st.form("loan_risk_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        loan_amount = st.number_input("Loan amount ($)", min_value=5000, max_value=600000, value=150000, step=5000)
        annual_income = st.number_input("Annual income ($)", min_value=18000, max_value=250000, value=65000, step=1000)
        credit_score = st.slider("Credit score", 420, 850, 690)
        debt_to_income = st.slider("Debt-to-income ratio", 0.02, 0.85, 0.30, 0.01)
    with c2:
        interest_rate = st.slider("Interest rate", 0.025, 0.28, 0.09, 0.005, format="%.3f")
        employment_years = st.slider("Employment (years)", 0.0, 40.0, 5.0, 0.5)
        loan_to_value = st.slider("Loan-to-value ratio", 0.05, 1.40, 0.70, 0.01)
        missed_payments_12m = st.slider("Missed payments (last 12 months)", 0, 8, 0)
    with c3:
        account_age_years = st.slider("Account age (years)", 0.1, 35.0, 5.0, 0.5)
        region = st.selectbox("Region", ["North", "South", "East", "West", "Central"])
        loan_purpose = st.selectbox("Loan purpose", ["home", "auto", "education", "personal", "business"])
    submitted = st.form_submit_button("Assess loan risk", type="primary")

if submitted:
    from risklens.modeling import score_records, explain_record
    applicant = {
        "loan_amount": loan_amount, "annual_income": annual_income,
        "debt_to_income": debt_to_income, "credit_score": credit_score,
        "interest_rate": interest_rate, "employment_years": employment_years,
        "loan_to_value": loan_to_value, "missed_payments_12m": missed_payments_12m,
        "account_age_years": account_age_years, "region": region,
        "loan_purpose": loan_purpose,
    }
    result = score_records([applicant])[0]
    probability = result["risk_probability"] * 100
    st.markdown("#### Assessment result")
    r1, r2, r3 = st.columns(3)
    r1.metric("Estimated default probability", f"{probability:.1f}%")
    r2.metric("Risk band", result["risk_band"])
    r3.metric("Decision threshold", f"{result['decision_threshold']:.3f}")
    if result["risk_band"] == "HIGH":
        st.error("High-risk alert: this profile is above the model's validation-selected threshold.")
    elif result["risk_band"] == "MEDIUM":
        st.warning("Review recommended: this profile is below the high-risk threshold but warrants additional checks.")
    else:
        st.success("Lower model-estimated risk: continue normal verification and policy checks.")
    
    # SHAP Explainable AI
    st.markdown("### Why did the model make this prediction?")

    try:
        explanation = explain_record(applicant, max_features=10)

        st.caption(
            "SHAP explains how each feature contributes to the model's "
            "raw prediction score. Positive values increase the score; "
            "negative values decrease it."
        )

        chart_data = explanation.sort_values(
            "SHAP Contribution",
            ascending=True
        )

        fig = px.bar(
            chart_data,
            x="SHAP Contribution",
            y="Feature",
            color="Impact",
            orientation="h",
            title="Top 10 Factors Influencing This Loan Prediction",
            hover_data={
                "SHAP Contribution": ":.4f",
                "Impact": True
            }
        )

        fig.update_layout(
            xaxis_title="SHAP Contribution (raw model score)",
            yaxis_title="Loan Features",
            height=450,
            showlegend=True
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Feature contribution details")

        st.dataframe(
            explanation[
                ["Feature", "SHAP Contribution", "Impact"]
            ],
            use_container_width=True,
            hide_index=True
        )

    except Exception as exc:
        st.warning(f"SHAP explanation unavailable: {exc}")


if ANOMALY_PATH.exists():
    anomalies=pd.read_csv(ANOMALY_PATH); st.subheader("Anomaly review")
    st.metric("Records flagged",f"{int(anomalies.anomaly_flag.sum()):,}")
    st.dataframe(anomalies[anomalies.anomaly_flag==1].head(25),use_container_width=True)
st.subheader("Agentic analysis")
if st.button("Run evidence-grounded review",type="primary"):
    with st.spinner("Inspecting data, analyzing metrics and checking evidence..."): report=run_agent_workflow()
    st.success(f"Workflow status: {report['status']}")
    for item in report["findings"]:
        st.markdown(f"**{item['finding']}:** {item['value']} {item['unit']}")
        st.caption(f"Evidence: {item['evidence']} — {item['interpretation']}")
    with st.expander("Validation checks and limitations"): st.json({"validation_checks":report["validation_checks"],"limitations":report["limitations"]})
st.divider()
st.caption("Educational prototype only. Synthetic data; not for real credit decisions.")
