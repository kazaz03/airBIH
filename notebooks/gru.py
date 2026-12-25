"""GRU prognoza PM2.5 za Ilidžu za naredna 24 sata (prosjek pet mreža)."""
from pathlib import Path

import numpy as np
import pandas as pd

from zajednicko import ADVICE, NAMES, TZ, band, clean_metar

MODEL = Path(__file__).resolve().parent / "models" / "gru_ilidza.npz"
SKOKOVI = {"temp_c": 5.01, "dewp_c": 6.01, "pressure_hpa": 2.04}   # granice iz notebooka (3.3.2)
KOLONE = {"wind_speed_ms": "wind_ms", "skyl1_m": "cloud1_m", "skyl2_m": "cloud2_m", "skyl3_m": "cloud3_m",
          "wind_var": "wind_variable", "wx_fog": "fog", "wx_patchy_fog": "fog_patches", "wx_mist": "mist",
          "wx_rain": "rain", "wx_drizzle": "drizzle", "wx_snow": "snow"}
PROSJEK = ["temp_c", "dewp_c", "wind_ms", "pressure_hpa", "dir_sin", "dir_cos"]
OBLACI = ["cloud1_m", "cloud2_m", "cloud3_m", "ceiling_m"]
OZNAKE = ["wind_calm", "wind_variable", "fog", "fog_patches", "mist", "rain", "drizzle", "snow"]


def popuni(s, najvise=2):
    """Popunjava samo rupe do 2 sata, između dva poznata mjerenja."""
    prazno = s.isna()
    duzina = prazno.groupby((prazno != prazno.shift()).cumsum()).transform("size")
    return s.interpolate(limit_area="inside").where(prazno & (duzina <= najvise), s)


def slozi_ulaze(pm25, metar, m):
    """Satni PM2.5 (početak sata, UTC) i sirovi METAR -> 28 ulaza na kojima je GRU učio."""
    metar = metar.assign(**{c: metar[c].str.strip() for c in ["skyc1", "skyc2", "skyc3"]})   # "VV " ima razmak
    izv = clean_metar(metar, SKOKOVI)[0].rename(columns=KOLONE)
    ugao = np.deg2rad(izv["wind_dir_deg"])
    izv["dir_sin"], izv["dir_cos"] = np.sin(ugao), np.cos(ugao)
    pravila = {**{c: "mean" for c in PROSJEK}, **{c: "min" for c in ["vis_m", *OBLACI]}, **{c: "max" for c in OZNAKE}}
    f = izv.groupby(izv["valid"].dt.floor("h")).agg(pravila)
    f = f.reindex(pd.date_range(pm25.index.min(), pm25.index.max(), freq="h"))

    ugao = np.arctan2(f["dir_sin"], f["dir_cos"])
    bez_smjera = ugao.isna() & ((f["wind_calm"] == 1) | (f["wind_variable"] == 1))
    f["dir_sin"], f["dir_cos"] = np.sin(ugao).mask(bez_smjera, 0.0), np.cos(ugao).mask(bez_smjera, 0.0)
    ima_izvjestaj = f["fog"].notna()
    for c, visina in zip(m["oblaci"], m["popuna"]):
        f[f"ima_{c}"] = f[c].notna().astype(float).where(ima_izvjestaj)
        f[c] = f[c].fillna(visina).where(ima_izvjestaj)

    f["pm25"] = pm25.reindex(f.index)
    for c in ["pm25", "temp_c", "dewp_c", "wind_ms", "pressure_hpa", "vis_m"]:
        f[c] = popuni(f[c])
    f["log_pm25"] = np.log(f["pm25"].where(f["pm25"] > 0))
    sat = 2 * np.pi * f.index.hour / 24
    dan = 2 * np.pi * (f.index.dayofyear - 1) / np.where(f.index.is_leap_year, 366, 365)
    f["sat_sin"], f["sat_cos"], f["dan_sin"], f["dan_cos"] = np.sin(sat), np.cos(sat), np.sin(dan), np.cos(dan)
    return f[list(m["ulazi"])]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def gru_sloj(x, W, U, b):
    """Jedan GRU sloj, isti račun kao keras.layers.GRU. x: uzorak × sat × ulaz."""
    n = U.shape[0]
    h, izlaz = np.zeros((len(x), n)), []
    for t in range(x.shape[1]):
        a, c = x[:, t] @ W + b[0], h @ U[:, :2 * n] + b[1, :2 * n]
        z, r = sigmoid(a[:, :n] + c[:, :n]), sigmoid(a[:, n:2 * n] + c[:, n:])
        novo = np.tanh(a[:, 2 * n:] + r * (h @ U[:, 2 * n:] + b[1, 2 * n:]))
        h = z * h + (1 - z) * novo
        izlaz.append(h)
    return np.stack(izlaz, 1)


def predvidi(X, m):
    """X: uzorak × 24 sata × 28 ulaza (u stvarnim jedinicama) -> log(PM2.5) za naredna 24 sata."""
    prosjek, odstupanje = m["skala"].T
    S = (X - prosjek) / odstupanje
    mreze = []
    for s in range(1, 6):
        w = [m[f"s{s}_{i}"].astype(float) for i in range(8)]
        zadnji = gru_sloj(gru_sloj(S, *w[:3]), *w[3:6])[:, -1]
        mreze.append(zadnji @ w[6] + w[7] + X[:, -1:, 0])   # mreža uči promjenu od zadnjeg mjerenja
    return np.mean(mreze, axis=0)


def prognoza(pm25, metar, najvise_unazad=6):
    """24 sata poslije zadnjeg mjerenja. Ako zadnjim satima nešto fali, kreće od ranijeg potpunog sata."""
    m = dict(np.load(MODEL))
    f = slozi_ulaze(pm25, metar, m)
    for unazad in range(najvise_unazad + 1):
        X = f.iloc[len(f) - unazad - 24:len(f) - unazad]
        if len(X) == 24 and X.notna().all().all():
            break
    else:
        raise ValueError("Nedostaju svježa mjerenja PM2.5 ili METAR izvještaji.")

    log_pm = predvidi(X.to_numpy(float)[None], m)[0]
    pm, gornja = np.exp(log_pm), np.exp(log_pm + np.maximum(m["gornja"], 0))
    vrijeme = pd.date_range(X.index[-1] + pd.Timedelta(hours=1), periods=24, freq="h")
    return pd.DataFrame({"lokalno_vrijeme": vrijeme.tz_localize("UTC").tz_convert(TZ),
                         "pm25": pm.round(1), "pm25_oprezno": gornja.round(1),
                         "kategorija": [NAMES[i] for i in band(pm)], "moguce_i": [NAMES[i] for i in band(gornja)],
                         "preporuka": [ADVICE[i] for i in band(gornja)]}, index=vrijeme)
