import json
import numpy as np
import pandas as pd
from .config import FEATURES, DATA_PATH, QUALITY_PATH, ensure_directories

def generate_synthetic_data(n_rows=5000, random_state=42):
    if n_rows < 200:
        raise ValueError("n_rows must be at least 200.")
    rng = np.random.default_rng(random_state)
    income = np.clip(rng.lognormal(11.0, .55, n_rows), 18000, 250000)
    amount = np.clip(income * rng.uniform(.4, 3.2, n_rows), 5000, 600000)
    dti = np.clip(rng.beta(2.1, 4.2, n_rows) + (amount/income)*.035, .02, .85)
    credit = np.clip(rng.normal(690, 58, n_rows), 420, 850).round().astype(int)
    rate = np.clip(.035 + (740-credit)*.00032 + rng.normal(0, .012, n_rows), .025, .28)
    employment = np.clip(rng.gamma(2.2, 3, n_rows), 0, 40)
    ltv = np.clip(amount/np.maximum(income*rng.uniform(1, 4, n_rows), 1), .05, 1.4)
    missed = np.clip(rng.poisson(.55, n_rows), 0, 8)
    age = np.clip(rng.gamma(2.4, 3, n_rows), .1, 35)
    region = rng.choice(["North","South","East","West","Central"], n_rows)
    purpose = rng.choice(["home","auto","education","personal","business"], n_rows)
    logit = -3.1 + 3*dti + 2.2*(rate-.08) + .012*(660-credit) + .28*missed - .035*employment - .018*age + .75*(ltv>.85) + rng.normal(0,.75,n_rows)
    probability = 1/(1+np.exp(-logit))
    default = rng.binomial(1, probability)
    return pd.DataFrame({
        "loan_id":[f"LN-{i:06d}" for i in range(1,n_rows+1)],
        "loan_amount":amount.round(2), "annual_income":income.round(2),
        "debt_to_income":dti.round(4), "credit_score":credit,
        "interest_rate":rate.round(4), "employment_years":employment.round(1),
        "loan_to_value":ltv.round(4), "missed_payments_12m":missed,
        "account_age_years":age.round(1), "region":region,
        "loan_purpose":purpose, "default_flag":default
    })

def validate_data(df):
    required = ["loan_id"] + FEATURES + ["default_flag"]
    missing_cols = [c for c in required if c not in df.columns]
    missing_cells = int(df[required].isna().sum().sum()) if not missing_cols else None
    report = {
        "row_count":int(len(df)), "duplicate_rows":int(df.duplicated().sum()),
        "missing_columns":missing_cols, "missing_cells":missing_cells,
        "invalid_credit_scores":int((~df.credit_score.between(300,850)).sum()) if "credit_score" in df else None,
        "invalid_dti":int((~df.debt_to_income.between(0,1)).sum()) if "debt_to_income" in df else None,
        "invalid_target_values":int((~df.default_flag.isin([0,1])).sum()) if "default_flag" in df else None
    }
    report["passed"] = bool(not missing_cols and report["duplicate_rows"] == 0 and missing_cells == 0 and report["invalid_credit_scores"] == 0 and report["invalid_dti"] == 0 and report["invalid_target_values"] == 0)
    return report

def create_dataset(n_rows=5000, random_state=42):
    ensure_directories()
    df = generate_synthetic_data(n_rows, random_state)
    report = validate_data(df)
    df.to_csv(DATA_PATH, index=False)
    QUALITY_PATH.write_text(json.dumps(report, indent=2))
    return df, report
