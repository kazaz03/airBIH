"""Čišćenje METAR-a, kategorije zraka i najčistiji termin. Isto kao u airbih_model.py, ali bez PyTorcha."""
import numpy as np
import pandas as pd

TZ = "Europe/Sarajevo"
BANDS = [5, 15, 50, 90, 140]   # µg/m³, gornje granice
NAMES = ["Dobar", "Prihvatljiv", "Umjeren", "Loš", "Vrlo loš", "Izuzetno loš"]
ADVICE = [
    "Uobičajene aktivnosti napolju.",
    "Uobičajene aktivnosti napolju.",
    "Ako imate simptome, smanjite intenzivne aktivnosti napolju.",
    "Smanjite boravak i napor napolju. Ako morate izaći, razmislite o FFP2 maski.",
    "Ostanite unutra ako možete. Ako morate izaći, nosite FFP2 masku i skratite boravak.",
    "Izbjegavajte izlazak. Ako je neophodan, nosite FFP2 masku.",
]


def clean_metar(raw, thresholds=None, train_end="2023-12-31 23:59"):
    """Sirovi IEM METAR (kolone kao u preuzetom CSV-u) -> očišćeni izvještaji i pragovi."""
    import re
    m = raw.replace("M", np.nan).copy()
    for c in ["tmpf", "dwpf", "relh", "drct", "sknt", "alti", "vsby", "skyl1", "skyl2", "skyl3", "skyl4"]:
        m[c] = pd.to_numeric(m[c], errors="coerce") if c in m else np.nan
    m["valid"] = pd.to_datetime(m["valid"])
    m = m.sort_values("valid").reset_index(drop=True)
    txt = m["metar"].fillna("")
    # Samo opažanje: TEMPO/BECMG/NOSIG/RMK dio je prognoza ili napomena
    txt = txt.str.split(r"\s(?:TEMPO\w*|BECMG|NOSIG|RMK)\b", regex=True).str[0]

    # 1. Greške u formatu prema propisanom METAR zapisu
    # Vjetar: smjer u stepenima + brzina u 2 cifre (npr. 33009KT), VRB..KT ili 00000KT
    wind_tok = txt.str.extract(r"(?:^|\s)((?:VRB|\d{3})\d{2}(?:G\d{2})?KT|00000KT)(?:\s|$)")[0]
    has_wind_group = txt.str.contains(r"(?:^|\s)\S+KT(?:\s|$)", regex=True)
    bad_wind_fmt = has_wind_group & wind_tok.isna()
    m.loc[bad_wind_fmt, "drct"] = np.nan

    # Visina oblaka: kod sloja + 3 cifre u stotinama stopa (npr. BKN045, FEW020, VV003)
    cloud_toks = txt.str.findall(r"\b(?:FEW|SCT|BKN|OVC|VV)(\S+)\b")
    def has_bad_cloud_height(toks):
        return any(not re.fullmatch(r"\d{3}(?:CB|TCU|///)?|///(?:CB|TCU)?", h) for h in toks)
    bad_cloud_fmt = cloud_toks.apply(has_bad_cloud_height)
    m.loc[bad_cloud_fmt, ["skyl1", "skyl2", "skyl3", "skyl4"]] = np.nan

    # Pritisak: Q + 4 cifre u hPa (npr. Q1017)
    qnh_tok = txt.str.extract(r"(?:^|\s)(Q\S+)(?:\s|$)")[0]
    bad_qnh_fmt = qnh_tok.notna() & ~qnh_tok.str.match(r"^Q\d{4}$", na=False)
    m.loc[bad_qnh_fmt, "alti"] = np.nan

    # 2. Konverzija jedinica u SI (°C, m/s, hPa, m)
    m["temp_c"] = (m["tmpf"] - 32.0) * 5.0 / 9.0
    m["dewp_c"] = (m["dwpf"] - 32.0) * 5.0 / 9.0
    m["wind_speed_ms"] = m["sknt"] * 0.514444
    m["wind_dir_deg"] = m["drct"]
    m["pressure_hpa"] = m["alti"] * 33.8638866667
    m["vis_m"] = m["vsby"] * 1609.344
    m["relh_pct"] = m["relh"]

    for col in ["skyl1", "skyl2", "skyl3", "skyl4"]:
        m[f"{col}_m"] = m[col] * 0.3048

    # 3. Nagli skokovi: granica (99,9. percentil promjena između susjednih izvještaja)
    # procjenjuje se isključivo na trening skupu
    train_mask = m["valid"] <= pd.Timestamp(train_end)

    def remove_spikes(col, thresh):
        s = m[col]
        prev_s, next_s = s.shift(1), s.shift(-1)
        if thresh is None:   # trening: procijeni prag
            diffs = pd.concat([(s - prev_s).abs(), (next_s - s).abs()], axis=1).max(axis=1)
            thresh = float(diffs.loc[train_mask].dropna().quantile(0.999))
        spike = (((s - prev_s).abs() > thresh) & ((s - next_s).abs() > thresh)
                 & ((next_s - prev_s).abs() <= thresh))
        m[col] = s.where(~spike)
        return thresh

    thresholds = dict(thresholds or {})
    for col in ["temp_c", "dewp_c", "pressure_hpa"]:
        thresholds[col] = remove_spikes(col, thresholds.get(col))

    # Ako je uklonjena temperatura ili rosište, brišemo i vlažnost
    m.loc[m["temp_c"].isna() | m["dewp_c"].isna(), "relh_pct"] = np.nan

    # Provjera vlažnosti preko Magnusove formule: ako odstupanje > 1 postotni bod, brišemo relh_pct
    valid_td = m["temp_c"].notna() & m["dewp_c"].notna() & m["relh_pct"].notna()
    a, b = 17.625, 243.04
    gamma_t = (a * m["temp_c"]) / (b + m["temp_c"])
    gamma_td = (a * m["dewp_c"]) / (b + m["dewp_c"])
    rh_magnus = 100.0 * np.exp(gamma_td - gamma_t)
    bad_rh = valid_td & ((m["relh_pct"] - rh_magnus).abs() > 1.0)
    m.loc[bad_rh, "relh_pct"] = np.nan

    # Nemoguća visina oblaka (> 30.000 ft / 9144 m ili očigledna greška poput BKN945)
    for c_m in ["skyl1_m", "skyl2_m", "skyl3_m", "skyl4_m"]:
        m.loc[m[c_m] > 30_000 * 0.3048, c_m] = np.nan

    # 4. Vjetar: tišina (00000KT) i promjenljiv vjetar (VRB) -> 0/1 oznake, smjer na NaN
    m["wind_calm"] = txt.str.contains(r"(?:^|\s)00000KT(?:\s|$)", regex=True).astype(int)
    m["wind_var"] = txt.str.contains(r"(?:^|\s)VRB\d{2}(?:G\d{2})?KT(?:\s|$)", regex=True).astype(int)
    m.loc[(m["wind_calm"] == 1) | (m["wind_var"] == 1), "wind_dir_deg"] = np.nan

    # 5. Oblaci i plafon (visina najnižeg sloja BKN, OVC ili VV u metrima)
    sky_cols = ["skyc1", "skyc2", "skyc3", "skyc4"]
    skyl_m_cols = ["skyl1_m", "skyl2_m", "skyl3_m", "skyl4_m"]

    ceiling_vals = []
    for _, row in m[sky_cols + skyl_m_cols].iterrows():
        heights = []
        for sc, hm in zip(sky_cols, skyl_m_cols):
            if row[sc] in {"BKN", "OVC", "VV"} and pd.notna(row[hm]):
                heights.append(row[hm])
        ceiling_vals.append(min(heights) if heights else np.nan)

    m["ceiling_m"] = ceiling_vals
    no_low_clouds = txt.str.contains(r"\b(?:CAVOK|NSC|NCD|SKC|CLR)\b", regex=True)
    m["no_low_clouds"] = no_low_clouds.astype(int)

    # 6. Vremenske pojave (bez VC pojava u blizini; dim ne kodiramo)
    txt_no_vc = txt.str.replace(r"\bVC\S+\b", " ", regex=True)

    m["wx_fog"] = txt_no_vc.str.contains(r"\b(?:FG|FZFG)\b", regex=True).astype(int)
    m["wx_mist"] = txt_no_vc.str.contains(r"\bBR\b", regex=True).astype(int)
    m["wx_patchy_fog"] = txt_no_vc.str.contains(r"\b(?:BCFG|MIFG|PRFG)\b", regex=True).astype(int)
    # Pojave mogu biti složene (SHRA, TSRA, RASN, -SHSN)
    codes = r"(?:MI|BC|PR|DR|BL|SH|TS|FZ|DZ|RA|SN|SG|GS|PL|GR)"
    def has_wx(kind):
        pattern = rf"(?<!\S)[-+]?{codes}*?(?:{kind}){codes}*(?!\S)"
        return txt_no_vc.str.contains(pattern, regex=True).astype(int)

    m["wx_rain"] = has_wx("RA")
    m["wx_drizzle"] = has_wx("DZ")
    m["wx_snow"] = has_wx("SN|SG|GS|PL")

    # 7. Zadržavamo samo očišćene numeričke kolone i 0/1 oznake (bez sirovih/tekstualnih kolona)
    keep_cols = [
        "valid",
        "temp_c",
        "dewp_c",
        "relh_pct",
        "wind_speed_ms",
        "wind_dir_deg",
        "pressure_hpa",
        "vis_m",
        "ceiling_m",
        "skyl1_m",
        "skyl2_m",
        "skyl3_m",
        "wind_calm",
        "wind_var",
        "no_low_clouds",
        "wx_fog",
        "wx_mist",
        "wx_patchy_fog",
        "wx_rain",
        "wx_drizzle",
        "wx_snow",
    ]
    return m[keep_cols].copy(), thresholds


def band(value):
    return np.searchsorted(BANDS, np.round(value), side="left")


def best_window(values, local_hours, width=3, first=7, last=22):
    """Početak najčistijeg bloka od `width` sati unutar [first, last) po lokalnom vremenu."""
    starts = [i for i in range(len(values) - width + 1)
              if all(first <= local_hours[j] < last for j in range(i, i + width))
              and local_hours[i + width - 1] - local_hours[i] == width - 1]
    return min(starts, key=lambda i: values[i:i + width].mean())


def best_time(result, width=3):
    local = pd.DatetimeIndex(result["lokalno_vrijeme"])
    i = best_window(result["pm25"].to_numpy(), local.hour.to_numpy(), width)
    mean = float(result["pm25"].iloc[i:i + width].mean())
    return {"od": local[i], "do": local[i + width - 1] + pd.Timedelta("1h"),
            "pm25": round(mean, 1), "kategorija": NAMES[band(mean)]}
