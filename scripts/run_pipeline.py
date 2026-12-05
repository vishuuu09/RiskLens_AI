import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from risklens.data import create_dataset
from risklens.modeling import train_and_evaluate,detect_anomalies
from risklens.storage import initialize_database

def main():
    print("[1/4] Generating synthetic portfolio...")
    df,quality=create_dataset(5000,42)
    print("      Data quality passed:",quality["passed"])
    print("[2/4] Training Gradient Boosting...")
    _,metrics=train_and_evaluate(df)
    print(f"      ROC-AUC: {metrics['roc_auc']} | F1: {metrics['f1']}")
    print("[3/4] Running Isolation Forest...")
    anomalies=detect_anomalies(df)
    print("      Anomalies flagged:",int(anomalies.anomaly_flag.sum()))
    print("[4/4] Creating SQLite database...")
    initialize_database(df)
    print("Pipeline complete. Start the API and dashboard using README.md.")

if __name__=="__main__": main()
