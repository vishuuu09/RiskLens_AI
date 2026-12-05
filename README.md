# RiskLens AI — Agentic Capital Risk Analytics & Model Validation Platform

A locally runnable portfolio project using synthetic financial-style data. It includes data-quality checks, Gradient Boosting risk prediction with validation-based threshold selection and held-out test evaluation, Isolation Forest anomaly detection, SQLite analytics, an evidence-grounded agent workflow, FastAPI, Streamlit, and pytest.

**Educational prototype only:** synthetic data and synthetic labels. Not for real credit decisions, investment advice, fraud determinations, or regulatory use.

## Quick start

Python 3.10–3.12 recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_pipeline.py
uvicorn risklens.api:app --reload
```

Open `http://127.0.0.1:8000/docs`. In another terminal run `streamlit run dashboard/app.py`. Run tests with `pytest`.

## Model validation approach

The model uses a stratified 60% training / 20% validation / 20% test split. The decision threshold is selected by maximizing F1 on the validation split, then precision, recall, F1, ROC-AUC, PR-AUC, balanced accuracy, and the confusion matrix are reported on the untouched test split. This makes the precision-recall trade-off visible instead of assuming 0.50 is always the right threshold. Metrics will vary if the synthetic-data generator or random seed changes.

## Generated outputs

`data/generated/loans.csv`, `artifacts/model.joblib`, `artifacts/metrics.json`, `artifacts/data_quality.json`, `artifacts/anomaly_results.csv`, and `artifacts/portfolio.db`.

## Dashboard capabilities

- Portfolio KPIs and regional/purpose breakdowns
- Model validation metrics, threshold and confusion matrix
- Interactive individual loan risk assessment using the trained model
- Isolation Forest anomaly review
- Evidence-grounded deterministic agent workflow

## API endpoints

- `GET /health`
- `GET /portfolio/summary`
- `GET /model/metrics`
- `POST /risk/score`
- `POST /agent/analyze`

## Agent workflow

Inspect → Analyze → Validate → Evidence check → Report. Each finding includes a calculated value and evidence source. This deterministic LangGraph-style workflow requires no paid API or LLM key.

## Interview pitch

"RiskLens AI is an end-to-end capital-risk analytics and model-validation prototype. I generated a reproducible synthetic loan portfolio, implemented data-quality checks, trained a Gradient Boosting classifier, and used Isolation Forest for unsupervised anomaly detection. I stored portfolio data in SQLite, exposed analytics and scoring through FastAPI, and built a Streamlit dashboard. An evidence-grounded agent coordinates inspection, analysis, validation and reporting. I use synthetic data and document limitations, so this demonstrates engineering and model-governance practices rather than claiming production credit-model validity."

Future enhancements: SHAP reason codes, temporal validation, drift monitoring, fairness evaluation, RBAC, audit logs, Docker, CI/CD, model registry, and human review queue.
