# Model Card — Synthetic Default-Risk Classifier

**Intended use:** Educational demonstration of classification, evaluation and evidence-based reporting.

**Out of scope:** Real credit underwriting, customer eligibility, pricing, collections, fraud determinations or regulatory reporting.

**Data:** Fictional loan records. The target is sampled from a transparent synthetic log-odds process with random noise; it is not observed banking data.

**Model:** Scikit-learn GradientBoostingClassifier in a preprocessing pipeline. Numeric fields use median imputation and scaling; categorical fields use most-frequent imputation and one-hot encoding.

**Evaluation:** Stratified hold-out test set; accuracy, precision, recall, F1 and ROC-AUC.

**Limitations:** No external validation, fairness assessment, temporal validation, drift analysis or production calibration. Predicted probabilities are not guarantees or causal explanations. Isolation Forest flags are not proof of fraud.

**Responsible next steps:** Use approved representative data, define intended use, assess fairness and stability, calibrate thresholds, document independent validation and require human oversight.
