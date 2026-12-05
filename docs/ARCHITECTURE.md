# Architecture

```text
Synthetic Data Generator
        |
        v
Data Quality Validation ---> quality report
        |
        v
Pandas / NumPy feature data
        |
        +------------------------+
        |                        |
        v                        v
Gradient Boosting          Isolation Forest
Classifier                 Anomaly Detector
        |                        |
        v                        v
model + metrics             anomaly results
        |                        |
        +-----------+------------+
                    v
              SQLite portfolio DB
                    |
          +---------+----------+
          |                    |
          v                    v
       FastAPI             Streamlit
          |
          v
Agent: inspect -> analyze -> validate -> evidence check -> report
```

Preprocessing is fitted inside the model pipeline to reduce train/test leakage. Classification and anomaly detection are separate signals. SQLite enables local SQL analytics without cloud infrastructure.
