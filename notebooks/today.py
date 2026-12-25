"""Prognoza ranijeg LSTM modela za naredna 24 sata: PM2.5 sa FHMZ, vrijeme iz METAR-a."""
import joblib
import pandas as pd

from airbih_model import TZ, best_time, forecast, prepare_inputs
from api import fetch_metar, to_utc
from fhmz import fetch_fhmz

now = pd.Timestamp.now(tz="UTC").tz_localize(None)
start = (now - pd.Timedelta(days=45)).floor("D")

pm25 = to_utc(fetch_fhmz(start, now + pd.Timedelta(days=1)))
pm25 = pm25[:pm25.last_valid_index()]
print("Zadnje PM2.5 mjerenje počinje (UTC):", pm25.index.max())

metar = fetch_metar(start, now + pd.Timedelta(days=1))

bundle = "models/airbih.joblib"
df = prepare_inputs(pm25, metar, joblib.load(bundle)["thresholds"])
print(f"Historija: {len(df) / 24:.1f} dana, popunjeno PM2.5: {df.pm25_target.notna().mean():.0%}")
result = forecast(bundle, df)

result = result[result.lokalno_vrijeme > pd.Timestamp.now(tz=TZ)]
print(result.to_string(index=False))
print("Najčistiji termin:", best_time(result))
print("Izvor podataka: Federalni hidrometeorološki zavod (FHMZ), https://zrak.fhmzbih.gov.ba")
