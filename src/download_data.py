"""Preuzimanje svih sirovih podataka za projekat u data/raw/.

Pokretanje (iz root foldera repozitorija):
    python src/download_data.py

Izvori:
  1. EEA Air Quality Download Service - satni PM2.5 za sve stanice u BiH (parquet)
  2. Iowa Environmental Mesonet - METAR izvjestaji aerodroma Sarajevo (LQSA)
  3. Open-Meteo Air Quality (CAMS Europe) - zvanicna evropska prognoza PM2.5 za Ilidzu (samo za poredjenje)
"""
import datetime as dt
import json
import pathlib
import urllib.parse
import urllib.request

RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"

# Stanica Sarajevo-Ilidza (BA0043A), koordinate iz EEA metapodataka (Eionet CDR, ba/eu/aqd/d)
LAT, LON = 43.8301, 18.3111
START = dt.date(2021, 1, 1)
END = dt.date.today() - dt.timedelta(days=1)

EEA_API = "https://eeadmz1-downloads-api-appservice.azurewebsites.net/ParquetFile/urls"
METAR_API = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
CAMS_API = "https://air-quality-api.open-meteo.com/v1/air-quality"

# "all" = sve kolone koje IEM nudi (temperatura je tada u °F: tmpf, dwpf)
METAR_VARS = ["all"]


def fetch(url, data=None, headers=None):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def download_eea():
    out = RAW / "eea"
    out.mkdir(parents=True, exist_ok=True)
    # dataset 2 = verificirani podaci, dataset 1 = neverificirani (tekuca godina).
    # Svaki fajl je cijela serija jedne stanice. API zna vratiti razlicit spisak fajlova
    # za razlicit period, pa pitamo za vise perioda i uzimamo uniju.
    ranges = [(START, dt.date(END.year - 1, 12, 31)), (dt.date(END.year, 1, 1), END), (START, END)]
    for dataset in (2, 1):
        urls = set()
        for s, e in ranges:
            body = json.dumps({
                "countries": ["BA"], "cities": [], "pollutants": ["PM2.5"], "dataset": dataset,
                "dateTimeStart": f"{s}T00:00:00Z", "dateTimeEnd": f"{e}T23:00:00Z",
                "aggregationType": "hour",
            }).encode()
            text = fetch(EEA_API, body, {"Content-Type": "application/json"}).decode("utf-8-sig")
            urls |= {u.strip() for u in text.splitlines()[1:] if u.strip()}
        for u in sorted(urls):
            name = f"d{dataset}_" + u.rsplit("/", 1)[-1]
            (out / name).write_bytes(fetch(u))
        print(f"EEA dataset {dataset}: {len(urls)} fajlova")


def download_metar():
    params = [("station", "LQSA")] + [("data", v) for v in METAR_VARS] + [
        ("year1", START.year), ("month1", START.month), ("day1", START.day),
        ("year2", END.year), ("month2", END.month), ("day2", END.day),
        ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"),
        ("missing", "M"), ("trace", "T"), ("report_type", 3), ("report_type", 4),
    ]
    body = fetch(METAR_API + "?" + urllib.parse.urlencode(params))
    (RAW / "metar_lqsa.csv").write_bytes(body)
    rows = body.count(b"\n") - 1
    print(f"METAR LQSA: {rows} redova")


def download_open_meteo(api, variables, name, extra=None):
    # godinu po godinu, da odgovori ne budu preveliki
    frames = {}
    for year in range(START.year, END.year + 1):
        s = max(START, dt.date(year, 1, 1))
        e = min(END, dt.date(year, 12, 31))
        q = {"latitude": LAT, "longitude": LON, "start_date": s, "end_date": e,
             "hourly": ",".join(variables), "timezone": "GMT", **(extra or {})}
        frames[year] = json.loads(fetch(api + "?" + urllib.parse.urlencode(q)))
    (RAW / f"{name}.json").write_text(json.dumps(frames))
    n = sum(len(f["hourly"]["time"]) for f in frames.values())
    print(f"{name}: {n} sati")


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    download_eea()
    download_metar()
    download_open_meteo(CAMS_API, ["pm2_5", "pm10"], "cams_ilidza", {"domains": "cams_europe"})
