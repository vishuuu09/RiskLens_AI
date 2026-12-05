from risklens.data import generate_synthetic_data
import risklens.modeling as modeling


def test_model_training_metrics(tmp_path, monkeypatch):
    # Keep tests isolated so a small test dataset cannot overwrite project artifacts.
    monkeypatch.setattr(modeling, "MODEL_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(modeling, "METRICS_PATH", tmp_path / "metrics.json")
    monkeypatch.setattr(modeling, "ANOMALY_PATH", tmp_path / "anomalies.csv")
    df = generate_synthetic_data(600, 11)
    _, metrics = modeling.train_and_evaluate(df)
    assert 0 <= metrics["roc_auc"] <= 1
    assert 0 <= metrics["precision"] <= 1
    assert 0 <= metrics["recall"] <= 1
    assert metrics["test_rows"] > 0
    assert metrics["split"] == {"train_pct": 60, "validation_pct": 20, "test_pct": 20}
    assert 0 < metrics["threshold"] < 1
    assert set(metrics["confusion_matrix"]) == {
        "true_negative", "false_positive", "false_negative", "true_positive"
    }
