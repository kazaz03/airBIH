"""Prognoza za naredna 24 sata: PM2.5 sa FHMZ, vrijeme iz METAR-a."""
import io
import urllib.parse
import urllib.request

import joblib
import pandas as pd

import airbih_model
from airbih_model import TZ, best_time, forecast, prepare_inputs
from fhmz import fetch_fhmz

HOURS_TO_UTC = 2   # FHMZ označava kraj sata, UTC+1 (zimi)
# Model je treniran s 30 dana historije. FHMZ trenutno daje manje, pa je dozvoljen minimum 21 dan.
airbih_model.MIN_HISTORY_H = 21 * 24

now = pd.Timestamp.now(tz="UTC").tz_localize(None)
start = (now - pd.Timedelta(days=45)).floor("D")

pm25 = fetch_fhmz(start, now + pd.Timedelta(days=1))
pm25.index -= pd.Timedelta(hours=HOURS_TO_UTC)
pm25 = pm25[:pm25.last_valid_index()]
print("Zadnje PM2.5 mjerenje počinje (UTC):", pm25.index.max())

end = now + pd.Timedelta(days=1)
params = [("station", "LQSA"), ("data", "all"),
          ("year1", start.year), ("month1", start.month), ("day1", start.day),
          ("year2", end.year), ("month2", end.month), ("day2", end.day),
          ("tz", "Etc/UTC"), ("format", "onlycomma"), ("missing", "M"),
          ("report_type", 3), ("report_type", 4)]
url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?" + urllib.parse.urlencode(params)
with urllib.request.urlopen(url, timeout=300) as response:
    metar = pd.read_csv(io.BytesIO(response.read()), na_values=["M"], low_memory=False)
metar["valid"] = pd.to_datetime(metar.valid)

bundle = "models/airbih.joblib"
df = prepare_inputs(pm25, metar, joblib.load(bundle)["thresholds"])
print(f"Historija: {len(df) / 24:.1f} dana, popunjeno PM2.5: {df.pm25_target.notna().mean():.0%}")
result = forecast(bundle, df)

result = result[result.lokalno_vrijeme > pd.Timestamp.now(tz=TZ)]   # samo budući sati
print(result.to_string(index=False))
print("Najčistiji termin:", best_time(result))
print("Izvor podataka: Federalni hidrometeorološki zavod (FHMZ), https://zrak.fhmzbih.gov.ba")
