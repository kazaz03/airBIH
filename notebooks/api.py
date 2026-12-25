"""airBIH web: uvicorn api:app (pokrenuti iz foldera notebooks)."""
import io
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from fhmz import fetch_fhmz
from gru import prognoza
from zajednicko import ADVICE, NAMES, TZ, band, best_time

HERE = Path(__file__).resolve().parent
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
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                raw = response.read()
            break
        except urllib.error.HTTPError as error:   # 429: servis traži pauzu između zahtjeva
            if error.code != 429 or attempt == 3:
                raise
            time.sleep(4)
    metar = pd.read_csv(io.BytesIO(raw), na_values=["M"], low_memory=False)
    metar["valid"] = pd.to_datetime(metar.valid)
    return metar


def to_utc(pm25):
    """FHMZ označava kraj sata po lokalnom vremenu (provjereno s EEA, zima i ljeto) -> početak sata u UTC."""
    pm25 = pm25.copy()
    pm25.index = (pm25.index.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")
                  .tz_convert("UTC").tz_localize(None) - pd.Timedelta(hours=1))
    return pm25[pm25.index.notna()]


def build_forecast():
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    start = (now - pd.Timedelta(days=4)).floor("D")
    pm25 = to_utc(fetch_fhmz(start, now + pd.Timedelta(days=1)))
    pm25 = pm25[:pm25.last_valid_index()]
    metar = fetch_metar(start, now + pd.Timedelta(days=1))

    result = prognoza(pm25, metar)
    result = result[result.lokalno_vrijeme >= pd.Timestamp.now(tz=TZ).floor("h")]   # od tekućeg sata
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
