import json
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from .analytics import portfolio_summary
from .agent import run_agent_workflow
from .config import METRICS_PATH
from .modeling import score_records

app=FastAPI(title="RiskLens AI API",version="1.0.0",description="Synthetic capital-risk analytics demonstration.")
class ScoreRequest(BaseModel):
    records:list[dict]=Field(min_length=1,max_length=500)

@app.get("/health")
def health():
    return {"status":"ok","service":"RiskLens AI"}

@app.get("/portfolio/summary")
def get_portfolio_summary():
    try: return portfolio_summary()
    except Exception as exc: raise HTTPException(status_code=503,detail=f"Pipeline not initialized: {exc}")

@app.get("/model/metrics")
def get_model_metrics():
    if not METRICS_PATH.exists(): raise HTTPException(status_code=404,detail="Run the pipeline first.")
    return json.loads(METRICS_PATH.read_text())

@app.post("/risk/score")
def score(request:ScoreRequest):
    try: return {"results":score_records(request.records)}
    except (ValueError,FileNotFoundError) as exc: raise HTTPException(status_code=400,detail=str(exc))

@app.post("/agent/analyze")
def agent_analyze():
    try: return run_agent_workflow()
    except Exception as exc: raise HTTPException(status_code=503,detail=f"Workflow unavailable: {exc}")
