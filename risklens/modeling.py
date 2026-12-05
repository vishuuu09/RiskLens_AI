
"""Model training, validation, threshold selection, inference and explainability."""

import json
import joblib
import numpy as np
import pandas as pd
import shap

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    MODEL_PATH,
    METRICS_PATH,
    ANOMALY_PATH,
    ensure_directories,
)

def build_preprocessor():
    """Build preprocessing pipelines for numeric and categorical features."""

    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])

def _select_f1_threshold(y_true, probabilities):
    """Choose a decision threshold using validation data only."""

    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )

    if len(thresholds) == 0:
        return 0.5

    p, r = precision[:-1], recall[:-1]

    f1 = 2 * p * r / (p + r + 1e-12)

    best_index = int(f1.argmax())

    return float(thresholds[best_index])

def train_and_evaluate(df, random_state=42):
    """Train on 60%, tune threshold on 20%, and evaluate on untouched 20%."""

    ensure_directories()

    X, y = df[FEATURES], df["default_flag"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=random_state,
        stratify=y,
    )

    X_validation, X_test, y_validation, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=random_state,
        stratify=y_temp,
    )

    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", GradientBoostingClassifier(
            n_estimators=140,
            learning_rate=0.05,
            max_depth=2,
            random_state=random_state,
        )),
    ])

    model.fit(X_train, y_train)

    # Select threshold using validation data.
    validation_probabilities = model.predict_proba(X_validation)[:, 1]

    threshold = _select_f1_threshold(
        y_validation,
        validation_probabilities,
    )

    # Evaluate on untouched test data.
    test_probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (test_probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "model": "GradientBoostingClassifier",

        "split": {
            "train_pct": 60,
            "validation_pct": 20,
            "test_pct": 20,
        },

        "train_rows": int(len(y_train)),
        "validation_rows": int(len(y_validation)),
        "test_rows": int(len(y_test)),

        "default_rate_test": round(float(y_test.mean()), 4),

        "accuracy": round(
            float(accuracy_score(y_test, predictions)), 4
        ),

        "balanced_accuracy": round(
            float(balanced_accuracy_score(y_test, predictions)), 4
        ),

        "precision": round(
            float(precision_score(y_test, predictions, zero_division=0)), 4
        ),

        "recall": round(
            float(recall_score(y_test, predictions, zero_division=0)), 4
        ),

        "f1": round(
            float(f1_score(y_test, predictions, zero_division=0)), 4
        ),

        "roc_auc": round(
            float(roc_auc_score(y_test, test_probabilities)), 4
        ),

        "pr_auc": round(
            float(average_precision_score(y_test, test_probabilities)), 4
        ),

        "threshold": round(threshold, 6),

        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },

        "threshold_selection": (
            "Maximum F1 on validation split; "
            "test split remains untouched."
        ),
    }

    joblib.dump(model, MODEL_PATH)

    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2)
    )

    return model, metrics

def detect_anomalies(df, contamination=0.04):
    """Detect unusual loan records using Isolation Forest."""

    ensure_directories()

    transformed = build_preprocessor().fit_transform(df[FEATURES])

    detector = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
    )

    labels = detector.fit_predict(transformed)

    result = df[["loan_id"]].copy()

    result["anomaly_flag"] = (labels == -1).astype(int)

    result["anomaly_score"] = (
        detector.decision_function(transformed).round(5)
    )

    result.to_csv(ANOMALY_PATH, index=False)

    return result

def load_model():
    """Load the previously trained model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run python scripts/run_pipeline.py first."
        )

    return joblib.load(MODEL_PATH)

def score_records(records):
    """Predict default probabilities and assign risk bands."""

    model = load_model()

    frame = pd.DataFrame(records)

    missing = [
        feature for feature in FEATURES
        if feature not in frame.columns
    ]

    if missing:
        raise ValueError(
            "Missing required feature(s): " + ", ".join(missing)
        )

    probabilities = model.predict_proba(
        frame[FEATURES]
    )[:, 1]

    threshold = 0.5

    if METRICS_PATH.exists():
        threshold = float(
            json.loads(METRICS_PATH.read_text()).get(
                "threshold", 0.5
            )
        )

    medium_threshold = threshold * 0.65

    return [
        {
            "risk_probability": round(float(probability), 4),

            "risk_band": (
                "HIGH"
                if probability >= threshold
                else "MEDIUM"
                if probability >= medium_threshold
                else "LOW"
            ),

            "decision_threshold": round(threshold, 6),
        }
        for probability in probabilities
    ]

def explain_record(record, max_features=10):
    """
    Explain an individual loan prediction using SHAP.

    Positive SHAP values increase the model's raw score.
    Negative SHAP values decrease the model's raw score.
    """

    model = load_model()

    frame = pd.DataFrame([record])

    # Validate required features.
    missing = [
        feature for feature in FEATURES
        if feature not in frame.columns
    ]

    if missing:
        raise ValueError(
            "Missing required feature(s): " + ", ".join(missing)
        )

    # Extract fitted preprocessing pipeline and classifier.
    preprocessor = model.named_steps["preprocessor"]

    classifier = model.named_steps["classifier"]

    # Transform input using the same fitted preprocessing.
    transformed = preprocessor.transform(frame[FEATURES])

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    # Generate SHAP values.
    explainer = shap.TreeExplainer(classifier)

    shap_values = explainer.shap_values(transformed)

    # Support different SHAP output formats.
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    elif hasattr(shap_values, "values"):
        shap_values = shap_values.values

    shap_values = np.asarray(shap_values)

    # Handle binary classification output dimensions.
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    contributions = shap_values[0]

    # Retrieve names after one-hot encoding.
    feature_names = preprocessor.get_feature_names_out()

    if len(feature_names) != len(contributions):
        raise ValueError(
            "SHAP feature count does not match transformed input."
        )

    explanation = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Contribution": contributions,
    })

    # Describe direction of model-score influence.
    explanation["Impact"] = explanation[
        "SHAP Contribution"
    ].apply(
        lambda value: (
            "Increases model score"
            if value > 0
            else "Decreases model score"
            if value < 0
            else "No impact"
        )
    )

    explanation["Absolute Impact"] = explanation[
        "SHAP Contribution"
    ].abs()

    # Return the most influential features.
    explanation = explanation.sort_values(
        "Absolute Impact",
        ascending=False,
    ).head(max_features)

    return explanation.reset_index(drop=True)