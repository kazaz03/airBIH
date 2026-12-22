"""PM2.5 za Ilidžu sa FHMZ servisa. Izvor: Federalni hidrometeorološki zavod, https://zrak.fhmzbih.gov.ba"""
import gzip
import json
import time
import urllib.parse
import urllib.request

import pandas as pd

URL = "https://zrak.fhmzbih.gov.ba/rest/export/json"


def get_json(url):
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json", "Accept-Encoding": "gzip"}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
        raw, status, info = response.read(), response.status, response.headers
    if status == 204 or not raw:   # nema podataka za traženi period
        return []
    if raw[:2] == b"\x1f\x8b":   # sažet odgovor
        raw = gzip.decompress(raw)
    try:
        return json.loads(raw)   # iz bajtova prepoznaje UTF-8/16/32
    except ValueError:
        raise SystemExit(f"FHMZ odgovor nije JSON.\nURL: {url}\nStatus: {status}\n"
                         f"Content-Type: {info.get('Content-Type')}\nDužina: {len(raw)}\n"
                         f"Početak: {raw[:300]!r}")


def fetch_fhmz(start, end):
    """Satni podaci za dane start..end. Indeks je vrijeme tačno kako ga FHMZ označava."""
    records, day = [], start.normalize()
    while day <= end:
        last = min(day + pd.Timedelta(days=6), end.normalize())   # mali blokovi: prazan period ne ruši ostale
        query = urllib.parse.urlencode({
            "pollutant": 379, "aqdata_type": 0, "station": 13,
            "begin_date": day.strftime("%d.%m.%Y."), "end_date": last.strftime("%d.%m.%Y.")})
        block = get_json(f"{URL}?{query}")
        print(f"FHMZ {day:%d.%m.%Y} - {last:%d.%m.%Y}: {len(block)} zapisa --- URL: {URL}?{query}")
        records += block
        day = last + pd.Timedelta(days=1)
        time.sleep(1)   # najviše jedan zahtjev u pola sekunde

    if not records:
        raise SystemExit("FHMZ nije vratio podatke.")
    data = pd.DataFrame(records)
    midnight = data.time.str.contains("T24:")   # 24:00 = 00:00 narednog dana
    times = pd.to_datetime(data.time.str.replace("T24:", "T00:", regex=False))
    times += pd.to_timedelta(midnight.astype(int), unit="D")
    values = pd.to_numeric(data.value, errors="coerce")
    values = values.where((data.validity == "Valid") & (values >= 0))
    series = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(times)).sort_index()
    return series[~series.index.duplicated(keep="last")]