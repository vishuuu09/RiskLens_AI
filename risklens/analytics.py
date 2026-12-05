from .storage import query_df

def portfolio_summary():
    overall = query_df("SELECT COUNT(*) loan_count, ROUND(SUM(loan_amount),2) total_exposure, ROUND(AVG(loan_amount),2) avg_loan_amount, ROUND(AVG(default_flag)*100,2) observed_default_rate_pct, ROUND(AVG(credit_score),1) avg_credit_score FROM loans").iloc[0].to_dict()
    by_region = query_df("SELECT region, COUNT(*) loans, ROUND(SUM(loan_amount),2) exposure, ROUND(AVG(default_flag)*100,2) default_rate_pct FROM loans GROUP BY region ORDER BY exposure DESC").to_dict(orient="records")
    by_purpose = query_df("SELECT loan_purpose, COUNT(*) loans, ROUND(AVG(default_flag)*100,2) default_rate_pct FROM loans GROUP BY loan_purpose ORDER BY loans DESC").to_dict(orient="records")
    return {"overall":overall,"by_region":by_region,"by_purpose":by_purpose}
