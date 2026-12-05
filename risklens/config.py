from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "generated"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_PATH = DATA_DIR / "loans.csv"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
QUALITY_PATH = ARTIFACTS_DIR / "data_quality.json"
ANOMALY_PATH = ARTIFACTS_DIR / "anomaly_results.csv"
DB_PATH = ARTIFACTS_DIR / "portfolio.db"
NUMERIC_FEATURES = ["loan_amount", "annual_income", "debt_to_income", "credit_score", "interest_rate", "employment_years", "loan_to_value", "missed_payments_12m", "account_age_years"]
CATEGORICAL_FEATURES = ["region", "loan_purpose"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
def ensure_directories():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
