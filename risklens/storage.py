import sqlite3
import pandas as pd
from .config import DB_PATH, ensure_directories

def initialize_database(df):
    ensure_directories()
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("loans",conn,if_exists="replace",index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_loans_region ON loans(region)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_loans_purpose ON loans(loan_purpose)")

def query_df(sql,params=()):
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(sql,conn,params=params)
