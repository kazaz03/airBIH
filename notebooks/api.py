import pandas as pd
from fastapi import FastAPI
from airbih_model import forecast, best_time

app = FastAPI()

@app.get("/forecast")
def get_forecast():
    df = pd.read_parquet("data/processed/airbih_hourly_2021_2025.parquet")
    result = forecast("models/airbih.joblib", df)
    best = best_time(result)
    result["lokalno_vrijeme"] = result["lokalno_vrijeme"].astype(str)
    return {"hours": result.to_dict(orient="records"), "best_time": best}