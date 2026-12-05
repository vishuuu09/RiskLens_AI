import json
import pandas as pd
from .config import METRICS_PATH, QUALITY_PATH, ANOMALY_PATH
from .analytics import portfolio_summary

def inspect_node(state):
    state["quality"] = json.loads(QUALITY_PATH.read_text()) if QUALITY_PATH.exists() else {"passed":False}
    state["steps"].append("inspect")
    return state

def analyze_node(state):
    state["portfolio"] = portfolio_summary()
    state["metrics"] = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    if ANOMALY_PATH.exists():
        data = pd.read_csv(ANOMALY_PATH)
        state["anomaly_count"] = int(data.anomaly_flag.sum())
        state["anomaly_rate_pct"] = round(float(data.anomaly_flag.mean()*100),2)
    else:
        state["anomaly_count"],state["anomaly_rate_pct"] = None,None
    state["steps"].append("analyze")
    return state

def validate_node(state):
    m = state.get("metrics",{})
    state["validation"] = {"quality_passed":bool(state.get("quality",{}).get("passed",False)),
        "has_roc_auc":isinstance(m.get("roc_auc"),(int,float)),
        "has_precision_recall":all(k in m for k in ("precision","recall")),
        "sufficient_records":state.get("portfolio",{}).get("overall",{}).get("loan_count",0)>=200}
    state["steps"].append("validate")
    return state

def evidence_node(state):
    findings=[]; overall=state.get("portfolio",{}).get("overall",{}); metrics=state.get("metrics",{})
    if "observed_default_rate_pct" in overall:
        findings.append({"finding":"Observed synthetic default rate","value":overall["observed_default_rate_pct"],"unit":"%","evidence":"SQLite aggregation over generated default_flag","interpretation":"Descriptive sample rate, not a forecast."})
    if "roc_auc" in metrics:
        findings.append({"finding":"Held-out ROC-AUC","value":metrics["roc_auc"],"unit":"score","evidence":"Gradient Boosting evaluation on stratified test split","interpretation":"Ranking metric on synthetic test data."})
    if state.get("anomaly_rate_pct") is not None:
        findings.append({"finding":"Records flagged as anomalous","value":state["anomaly_rate_pct"],"unit":"%","evidence":"Isolation Forest over generated records","interpretation":"Review signal only; not proof of fraud."})
    state["findings"]=findings; state["steps"].append("evidence_check")
    return state

def report_node(state):
    checks=state.get("validation",{})
    state["report"]={"title":"RiskLens AI — Portfolio Risk Review","status":"READY" if checks and all(checks.values()) and state.get("findings") else "REVIEW_REQUIRED",
        "workflow":state["steps"]+["report"],"validation_checks":checks,"findings":state.get("findings",[]),
        "limitations":["All records and outcomes are synthetic.","Anomaly flags are investigation signals, not proof of misconduct.","Metrics do not establish production or regulatory model fitness."]}
    return state

def run_agent_workflow():
    state={"steps":[]}
    for node in (inspect_node,analyze_node,validate_node,evidence_node,report_node):
        state=node(state)
    return state["report"]
