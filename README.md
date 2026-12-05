# RiskLens AI — Agentic Capital Risk Analytics & Model Validation Platform

<p align="center">
  <strong>An Explainable AI Platform for Loan Default Risk Assessment, Portfolio Analytics and Model Validation</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" />
  <img src="https://img.shields.io/badge/Scikit--Learn-ML-orange?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/SHAP-Explainable%20AI-purple" />
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit" />
  <img src="https://img.shields.io/badge/FastAPI-REST%20API-green?logo=fastapi" />
</p>

---

## Overview

**RiskLens AI** is an AI-powered capital risk analytics and model validation platform designed to demonstrate how machine learning can support credit risk assessment and portfolio monitoring.

The platform analyzes loan portfolios, estimates individual loan default probabilities, identifies unusual records, and explains model predictions using Explainable AI (XAI).

It combines machine learning, model validation, anomaly detection, SHAP explainability, an evidence-grounded analysis workflow, and interactive financial analytics.

## Key Features

### 1. Credit Default Risk Prediction
- Gradient Boosting Classifier for loan default prediction.
- Individual applicant risk assessment.
- Default probability estimation.
- LOW, MEDIUM and HIGH risk classification.
- Validation-based decision threshold selection.

### 2. Model Validation
- 60% Training / 20% Validation / 20% Testing.
- ROC-AUC score.
- Precision, Recall and F1-score.
- Balanced Accuracy and PR-AUC.
- Confusion Matrix.
- Decision threshold selected using validation data, with the test set kept untouched.

### 3. Explainable AI — SHAP
- Individual loan prediction explanations.
- Identifies influential applicant features.
- Shows positive and negative feature contributions.
- Interactive feature contribution visualization.
- Improves transparency of model predictions.

### 4. Anomaly Detection
- Isolation Forest algorithm.
- Identifies unusual loan records.
- Generates anomaly scores.
- Supports further investigation of potentially unusual portfolio records.

### 5. Portfolio Risk Analytics
- Total loan exposure.
- Observed default rate.
- Average credit score.
- Exposure by geographical region.
- Default rate by loan purpose.

### 6. Agentic Analysis Workflow
A structured, evidence-grounded workflow performs:

1. Data inspection.
2. Portfolio and model analysis.
3. Validation checks.
4. Evidence verification.
5. Automated report generation.

The current implementation uses a deterministic multi-stage workflow rather than an LLM-powered autonomous agent.

### 7. REST API
Built with FastAPI.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | API health check |
| GET | `/portfolio/summary` | Portfolio analytics |
| GET | `/model/metrics` | Model validation metrics |
| POST | `/risk/score` | Individual loan risk prediction |
| POST | `/agent/analyze` | Evidence-grounded analysis |

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Backend API | FastAPI |
| Database | SQLite |
| Model Persistence | Joblib |
| Anomaly Detection | Isolation Forest |
| Version Control | Git, GitHub |

## Project Architecture

```text
                 RiskLens AI
                      |
          +-----------+-----------+
          |                       |
     Streamlit UI             FastAPI
          |                       |
          +-----------+-----------+
                      |
              RiskLens Core
                      |
       +--------------+--------------+
       |              |              |
   Modeling       Analytics       Agent
       |              |              |
  Gradient       Portfolio       Evidence
  Boosting       Analytics       Validation
       |
  +----+---------+
  |              |
 SHAP         Isolation
Explainability  Forest
  |
  +--------------+
         |
   SQLite Database
   Model Artifacts
   Generated Reports
```

## Project Structure

```text
RiskLens_AI/
│
├── artifacts/
│   └── .gitkeep
│
├── dashboard/
│   └── app.py
│
├── data/
│   └── generated/
│       └── loans.csv
│
├── docs/
│   ├── ARCHITECTURE.md
│   ├── INTERVIEW_GUIDE.md
│   └── MODEL_CARD.md
│
├── risklens/
│   ├── agent.py
│   ├── analytics.py
│   ├── api.py
│   ├── config.py
│   ├── data.py
│   ├── modeling.py
│   └── storage.py
│
├── scripts/
│   └── run_pipeline.py
│
├── tests/
│   ├── test_agent.py
│   ├── test_data.py
│   └── test_modeling.py
│
├── .gitignore
├── README.md
├── requirements.txt
└── pytest.ini
```

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- pip

### 1. Clone the repository

```bash
git clone https://github.com/vishuuu09/RiskLens_AI.git
cd RiskLens_AI
```

### 2. Create a virtual environment

**Windows:**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the ML pipeline

From the project root:

```bash
python scripts/run_pipeline.py
```

This initializes the data pipeline, trains the model, evaluates performance, and generates the required artifacts.

### 5. Launch the Streamlit dashboard

```bash
streamlit run dashboard/app.py
```

### 6. Launch the FastAPI server

In another terminal:

```bash
uvicorn risklens.api:app --reload
```

Access the API documentation:

```text
http://127.0.0.1:8000/docs
```

Dashboard:

```text
http://localhost:8501
```

## Machine Learning Methodology

**Algorithm:** Gradient Boosting Classifier

The model uses numerical and categorical loan features, including:

- Loan amount
- Annual income
- Credit score
- Debt-to-income ratio
- Interest rate
- Employment years
- Loan-to-value ratio
- Missed payments
- Account age
- Geographical region
- Loan purpose

### Model Training Process

1. Load and prepare the generated loan dataset.
2. Handle missing numerical and categorical values.
3. Scale numerical features.
4. Encode categorical features using One-Hot Encoding.
5. Train the Gradient Boosting model.
6. Select the decision threshold using validation data.
7. Evaluate the final model on the held-out test dataset.
8. Save the trained model and evaluation metrics.

## Explainability with SHAP

RiskLens uses SHAP (SHapley Additive exPlanations) to explain individual model predictions.

For each assessed applicant, SHAP identifies how transformed input features contribute to the model's raw prediction score.

- Positive contribution: increases the model score.
- Negative contribution: decreases the model score.

This provides additional transparency into individual risk assessments.

## Important Limitations

- The project uses synthetic loan data.
- Model results are intended for educational and demonstration purposes.
- Anomaly detection results are investigation signals, not proof of fraud.
- SHAP explanations describe model behavior, not causal relationships.
- Model metrics do not establish production or regulatory fitness.
- Predictions must not be used as standalone real-world lending decisions.

## Future Enhancements

- LLM-powered autonomous risk analysis.
- Advanced model monitoring and drift detection.
- Additional model validation techniques.
- Role-based access control.
- Cloud deployment and CI/CD integration.
- Enhanced portfolio stress testing.
- Production-grade audit logging.

## Author

**Sai Vishal Mittapalli**

B.Tech — Computer Science and Engineering (AI & ML)

GitHub: [@vishuuu09](https://github.com/vishuuu09)

Project Repository: [RiskLens AI](https://github.com/vishuuu09/RiskLens_AI)

---

<p align="center">
  <strong>RiskLens AI — Making Credit Risk Analytics More Explainable.</strong>
</p>
