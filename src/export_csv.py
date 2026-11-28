"""Izvoz dva glavna dataseta u CSV (za dijeljenje, npr. na Drive).

Pokretanje (nakon src/download_data.py):
    python src/export_csv.py [izlazni_folder]

Pravi dva odvojena fajla, s originalnim kolonama izvora:
  eea_pm25_ilidza_2021_2025.csv  - EEA, satni PM2.5, stanica Sarajevo-Ilidza (BA0043A)
  metar_lqsa_2021_2025.csv       - METAR izvjestaji aerodroma Sarajevo (LQSA)
  cams_pm25_ilidza_2021_2025.csv - CAMS Europe prognoza PM2.5 za lokaciju Ilidze (samo za poredjenje)
"""
import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def main(out):
    out.mkdir(parents=True, exist_ok=True)

    eea = pd.read_parquet(RAW / "eea" / "d2_SPO-BA0043A_06001_100.parquet")
    eea["Value"] = eea.Value.astype(float)  # u parquetu je Decimal
    eea.to_csv(out / "eea_pm25_ilidza_2021_2025.csv", index=False)

    metar = pd.read_csv(RAW / "metar_lqsa.csv", low_memory=False)
    metar = metar[metar.valid < "2026-01-01"]  # isti period kao EEA
    metar.to_csv(out / "metar_lqsa_2021_2025.csv", index=False)

    raw = json.loads((RAW / "cams_ilidza.json").read_text())
    cams = pd.concat(pd.DataFrame(y["hourly"]) for y in raw.values())
    cams = cams[cams.time < "2026-01-01"][["time", "pm2_5"]]  # vrijeme u UTC
    cams.to_csv(out / "cams_pm25_ilidza_2021_2025.csv", index=False)

    print(f"EEA:   {len(eea)} redova -> {out / 'eea_pm25_ilidza_2021_2025.csv'}")
    print(f"METAR: {len(metar)} redova -> {out / 'metar_lqsa_2021_2025.csv'}")
    print(f"CAMS:  {len(cams)} redova -> {out / 'cams_pm25_ilidza_2021_2025.csv'}")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "csv")
