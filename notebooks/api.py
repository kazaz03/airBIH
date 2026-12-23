"""airBIH web: uvicorn api:app (pokrenuti iz foldera notebooks)."""
import io
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from airbih_model import ADVICE, NAMES, TZ, band, best_time, forecast, prepare_inputs
from fhmz import fetch_fhmz

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "models" / "airbih.joblib"
HOURS_TO_UTC = 2   # pretpostavka: FHMZ označava kraj sata u UTC+1
CACHE_SECONDS, MIN_REFRESH_SECONDS = 900, 60

app = FastAPI()
lock = threading.Lock()
cache = {"time": 0.0, "data": None}


def fetch_metar(start, end):
    params = [("station", "LQSA"), ("data", "all"),
              ("year1", start.year), ("month1", start.month), ("day1", start.day),
              ("year2", end.year), ("month2", end.month), ("day2", end.day),
              ("tz", "Etc/UTC"), ("format", "onlycomma"), ("missing", "M"),
              ("report_type", 3), ("report_type", 4)]
    url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=120) as response:
        metar = pd.read_csv(io.BytesIO(response.read()), na_values=["M"], low_memory=False)
    metar["valid"] = pd.to_datetime(metar.valid)
    return metar


def build_forecast():
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    start = (now - pd.Timedelta(days=35)).floor("D")
    pm25 = fetch_fhmz(start, now + pd.Timedelta(days=1))
    pm25.index -= pd.Timedelta(hours=HOURS_TO_UTC)
    pm25 = pm25[:pm25.last_valid_index()]
    metar = fetch_metar(start, now + pd.Timedelta(days=1))

    df = prepare_inputs(pm25, metar, joblib.load(BUNDLE)["thresholds"])
    result = forecast(BUNDLE, df)
    result = result[result.lokalno_vrijeme > pd.Timestamp.now(tz=TZ)]
    if len(result) < 3:
        raise ValueError("Zadnja mjerenja su prestara za prognozu.")

    hours = [{"time": row.lokalno_vrijeme.isoformat(), "pm25": float(row.pm25),
              "high": float(row.pm25_oprezno), "level": int(band(row.pm25)),
              "category": row.kategorija, "worst": row.moguce_i,
              "advice": ADVICE[band(row.pm25_oprezno)]} for row in result.itertuples()]
    try:
        best = best_time(result)
        best = {"from": best["od"].isoformat(), "to": best["do"].isoformat(),
                "pm25": best["pm25"], "category": best["kategorija"]}
    except ValueError:   # nema cijelog dnevnog termina
        best = None
    measured = (pm25.index[-1] + pd.Timedelta(hours=1)).tz_localize("UTC").tz_convert(TZ)
    return {"hours": hours, "best": best, "categories": NAMES,
            "measured": {"time": measured.isoformat(), "pm25": float(pm25.iloc[-1])}}


@app.get("/api/forecast")
def get_forecast(refresh: bool = False):
    with lock:
        age = time.time() - cache["time"]
        if cache["data"] is None or age > CACHE_SECONDS or (refresh and age > MIN_REFRESH_SECONDS):
            try:
                cache["data"], cache["time"] = build_forecast(), time.time()
            except (Exception, SystemExit) as error:   # fetch_fhmz koristi SystemExit
                print("Greška:", error)
                raise HTTPException(503, "Prognoza trenutno nije dostupna. Pokušajte ponovo za nekoliko minuta.")
        return cache["data"]


app.mount("/", StaticFiles(directory=HERE.parent / "web", html=True), name="web")
