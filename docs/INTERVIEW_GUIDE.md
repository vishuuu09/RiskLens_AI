# Interview Guide

## 60-second explanation

"RiskLens AI is an end-to-end capital-risk analytics and model-validation prototype. I generated a reproducible synthetic loan portfolio, built data-quality checks, trained a Gradient Boosting classifier to estimate a synthetic default label, and used Isolation Forest to flag unusual records. I stored the portfolio in SQLite for exposure and segment analysis, exposed scoring and analytics through FastAPI, and built a Streamlit dashboard. The agent workflow coordinates inspection, analysis, validation and report generation. Every finding is tied to a calculated metric and evidence source. Because the data is synthetic, I position this as an engineering and model-governance demonstration, not a production credit model."

## Questions to prepare

**Why Gradient Boosting?** It captures non-linear patterns and interactions in tabular data. I evaluate precision, recall, F1 and ROC-AUC rather than relying only on accuracy.

**Why Isolation Forest?** The classifier predicts a labeled synthetic outcome; Isolation Forest is unsupervised and identifies unusual feature combinations. An anomaly is a review signal, not proof of fraud.

**Why a pipeline?** Preprocessing is fitted with the model on training data and reused consistently at inference.

**Why these metrics?** Precision measures correctness among positive predictions; recall measures how many actual positives are found; F1 balances both; ROC-AUC measures ranking performance across thresholds.

**What does the agent do?** It runs Python workflow nodes, reads quality and model artifacts, queries portfolio aggregates, checks evidence availability and creates a structured report. It does not invent metrics or require an LLM key.

**How would you productionize it?** Add temporal validation, drift monitoring, SHAP reason codes, fairness testing, RBAC, audit logs, CI/CD, containers, model registry and human review.

**Limitations?** Data and labels are synthetic, there is no external validation or fairness assessment, and anomaly flags need investigation. Never use this for real credit decisions.
