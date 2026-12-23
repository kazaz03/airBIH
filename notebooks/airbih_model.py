"""airBIH: priprema podataka, model, prognoza i preporuke. Generiše ga notebook."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

LOOKBACK, HORIZON = 24, 24
MIN_HISTORY_H = 720          # 30 dana zbog pomičnih prosjeka
NO_CLOUD_M = 10_000.0        # "nema oblaka / plafona"
TZ = "Europe/Sarajevo"


def clean_pm25(value):
    """value: satni PM2.5 (UTC indeks), NaN = nema validnog mjerenja."""
    out = pd.DataFrame({"pm25_target": value.astype(float)})
    one_hour = value.isna() & value.shift(1).notna() & value.shift(-1).notna()
    out["pm25_clean"] = value.where(~one_hour, value.shift(1))
    return out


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


def hourly_dataset(pm25, metar_clean, index):
    """pm25: Series (UTC sat -> µg/m³); index: željeni satni raspon."""
    m_hr = metar_clean.copy()
    m_hr["time_utc"] = m_hr["valid"].dt.floor("h")

    mean_cols = [
        "temp_c", "dewp_c", "relh_pct", "wind_speed_ms",
        "pressure_hpa", "vis_m", "ceiling_m",
        "skyl1_m", "skyl2_m", "skyl3_m",
    ]
    max_cols = [
        "wind_calm", "wind_var", "no_low_clouds",
        "wx_fog", "wx_mist", "wx_patchy_fog",
        "wx_rain", "wx_drizzle", "wx_snow",
    ]

    # Vektorski prosjek smjera vjetra (ponderisan brzinom vjetra kad postoji smjer)
    has_dir_row = m_hr["wind_dir_deg"].notna()
    rad = np.deg2rad(m_hr["wind_dir_deg"])
    w_dir = np.where(has_dir_row, m_hr["wind_speed_ms"].fillna(0.0), 0.0)
    m_hr["_u"] = np.where(has_dir_row, w_dir * np.sin(rad), 0.0)
    m_hr["_v"] = np.where(has_dir_row, w_dir * np.cos(rad), 0.0)
    m_hr["_w_sum"] = np.where(has_dir_row, w_dir, 0.0)
    m_hr["_dir_cnt"] = has_dir_row.astype(int)

    agg_dict = {c: "mean" for c in mean_cols}
    agg_dict.update({c: "max" for c in max_cols})
    agg_dict.update({
        "_u": "sum",
        "_v": "sum",
        "_w_sum": "sum",
        "_dir_cnt": "sum",
        "valid": "size",
    })

    metar_hourly = (
        m_hr.groupby("time_utc")
        .agg(agg_dict)
        .rename(columns={"valid": "metar_reports"})
        .reindex(index)
        .rename_axis("time_utc")
    )

    metar_hourly["metar_reports"] = metar_hourly["metar_reports"].fillna(0).astype(int)

    # Ako postoji brzina > 0 uz poznati smjer, koristi vektorski prosjek;
    # ako su svi smjerovi uz brzinu 0, uzmi cirkularni prosjek uglova
    ang_from_vec = (np.rad2deg(np.arctan2(metar_hourly["_u"], metar_hourly["_v"])) + 360.0) % 360.0
    metar_hourly["wind_dir_deg"] = np.where(
        metar_hourly["_w_sum"] > 0,
        ang_from_vec,
        np.where(metar_hourly["_dir_cnt"] > 0, ang_from_vec, np.nan),
    )
    metar_hourly = metar_hourly.drop(columns=["_u", "_v", "_w_sum", "_dir_cnt"])

    # Kratke rupe u kontinuiranim meteorološkim varijablama (do 2h) popunjavamo zadnjom poznatom vrijednošću
    interp_cols = ["temp_c", "dewp_c", "relh_pct", "wind_speed_ms", "pressure_hpa", "vis_m"]
    metar_hourly[interp_cols] = metar_hourly[interp_cols].ffill(limit=2)
    return pd.concat([clean_pm25(pm25.reindex(index)), metar_hourly], axis=1)


def prepare_inputs(pm25, metar_raw, thresholds):
    """Ulaz za aplikaciju: satni PM2.5 (UTC) i sirovi METAR za zadnjih >= 30 dana."""
    metar_clean, _ = clean_metar(metar_raw, thresholds)
    index = pd.date_range(pm25.index.min(), pm25.index.max(), freq="h")
    return hourly_dataset(pm25, metar_clean, index)


def calendar(times):
    out = {}
    for name, value, period in [("hour", times.hour, 24), ("dow", times.dayofweek, 7),
                                ("doy", times.dayofyear, 365.25)]:
        angle = 2 * np.pi * np.asarray(value) / period
        out[f"{name}_sin"], out[f"{name}_cos"] = np.sin(angle), np.cos(angle)
    return pd.DataFrame(out, index=times)


def build_features(df):
    """Koristi samo sadašnjost i prošlost."""
    f = df.drop(columns=["pm25_clean", "pm25_target", "cams_pm25", "wind_dir_deg"], errors="ignore").copy()
    has_report = df["metar_reports"] > 0
    f["has_ceiling"] = df["ceiling_m"].notna().astype(float)
    for c in ["ceiling_m", "skyl1_m", "skyl2_m", "skyl3_m"]:
        f[c] = f[c].mask(has_report & f[c].isna(), NO_CLOUD_M)

    rad = np.deg2rad(df["wind_dir_deg"])
    f["wind_dir_missing"] = df["wind_dir_deg"].isna().astype(float)
    f["wind_dir_sin"], f["wind_dir_cos"] = np.sin(rad).fillna(0.0), np.cos(rad).fillna(0.0)

    pm = df["pm25_clean"]
    for lag in [0, 1, 2, 3, 6, 12, 24]:
        f[f"pm25_lag_{lag}h"] = pm.shift(lag)
    for hours in [6, 24, 168, 720]:
        f[f"pm25_roll{hours}h"] = pm.rolling(hours, min_periods=1).mean()
    return pd.concat([f, calendar(df.index)], axis=1).ffill()


class PM25LSTM(nn.Module):
    def __init__(self, input_size, hidden_size=192, num_layers=2, dropout=0.25, horizon=HORIZON):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(hidden_size), nn.Dropout(dropout),
                                  nn.Linear(hidden_size, horizon))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(0.7 * out[:, -1, :] + 0.3 * out.mean(dim=1))


def lstm_predict(model, X, device="cpu"):
    model.eval()
    with torch.no_grad():
        return np.vstack([torch.expm1(model(torch.from_numpy(X[i:i + 512]).to(device))).clamp_min(0).cpu().numpy()
                          for i in range(0, len(X), 512)])


def tabular(features, origins):
    """Za svaki trenutak prognoze 24 reda: obilježja u t + horizont + kalendar ciljnog sata."""
    base = np.repeat(features.loc[origins].to_numpy(np.float32), HORIZON, axis=0)
    h = np.tile(np.arange(1, HORIZON + 1), len(origins))
    target_times = origins.repeat(HORIZON) + pd.to_timedelta(h, unit="h")
    return np.column_stack([base, h, calendar(target_times).to_numpy(np.float32)]).astype(np.float32)


def gbm_predict(model, features, origins):
    return np.expm1(model.predict(tabular(features, origins))).clip(0).reshape(-1, HORIZON)


def combine(preds, choice):
    return (preds["LSTM"] + preds["GBM"]) / 2 if choice == "Ensemble" else preds[choice]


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


def band(value):
    return np.searchsorted(BANDS, np.round(value), side="left")


def best_window(values, local_hours, width=3, first=7, last=22):
    """Početak najčistijeg bloka od `width` sati unutar [first, last) po lokalnom vremenu."""
    starts = [i for i in range(len(values) - width + 1)
              if all(first <= local_hours[j] < last for j in range(i, i + width))
              and local_hours[i + width - 1] - local_hours[i] == width - 1]
    return min(starts, key=lambda i: values[i:i + width].mean())


def forecast(bundle_path, df_recent):
    """24 sata nakon zadnjeg reda u df_recent (izlaz prepare_inputs)."""
    b = joblib.load(bundle_path)   # učitavati samo vlastite fajlove
    steps = df_recent.index.to_series().diff().dropna()
    if len(df_recent) < MIN_HISTORY_H or not (steps == pd.Timedelta("1h")).all():
        raise ValueError(f"Potrebno je najmanje {MIN_HISTORY_H} uzastopnih sati.")
    recent = df_recent.tail(LOOKBACK)
    if recent["pm25_target"].notna().mean() < 0.75 or recent["pm25_target"].tail(3).isna().all():
        raise ValueError("Nedostaju svježa PM2.5 mjerenja.")
    if (recent["metar_reports"] > 0).mean() < 0.75:
        raise ValueError("Nedostaju svježi METAR izvještaji.")

    f = build_features(df_recent)[b["feature_cols"]].fillna(b["fill_values"])
    X = ((f.tail(LOOKBACK).to_numpy() - b["mean"]) / b["scale"]).astype(np.float32)[None]
    lstm = PM25LSTM(**b["model_config"])
    lstm.load_state_dict(b["lstm_state"])
    preds = {"LSTM": lstm_predict(lstm, X), "GBM": gbm_predict(b["gbm"], f, f.index[-1:])}
    value = combine(preds, b["choice"])[0]
    high = np.maximum(value, np.expm1(np.log1p(value) + b["upper_q"]))

    times = pd.date_range(df_recent.index[-1] + pd.Timedelta("1h"), periods=HORIZON, freq="h")
    local = times.tz_localize("UTC").tz_convert(TZ)
    return pd.DataFrame({
        "lokalno_vrijeme": local,
        "pm25": value.round(1),
        "pm25_oprezno": high.round(1),
        "kategorija": [NAMES[i] for i in band(value)],
        "moguce_i": [NAMES[i] for i in band(high)],
        "preporuka": [ADVICE[i] for i in band(high)],
    }, index=times)


def best_time(result, width=3):
    local = pd.DatetimeIndex(result["lokalno_vrijeme"])
    i = best_window(result["pm25"].to_numpy(), local.hour.to_numpy(), width)
    mean = float(result["pm25"].iloc[i:i + width].mean())
    return {"od": local[i], "do": local[i + width - 1] + pd.Timedelta("1h"),
            "pm25": round(mean, 1), "kategorija": NAMES[band(mean)]}
