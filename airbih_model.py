"""airBIH: model i pripremu ulaza koriste i notebook (trening) i aplikacija (predikcija)."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

LOOKBACK, HORIZON = 24, 24
NO_CLOUD_M = 10_000.0   # "nema oblaka / plafona"
CLOUD_COLS = ["ceiling_m", "skyl1_m", "skyl2_m", "skyl3_m"]


class PM25LSTM(nn.Module):
    """Izlaz je log1p(PM2.5) za sate t+1 ... t+HORIZON."""

    def __init__(self, input_size, hidden_size=192, num_layers=2, dropout=0.25, horizon=HORIZON):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(hidden_size), nn.Dropout(dropout),
                                  nn.Linear(hidden_size, horizon))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(0.7 * out[:, -1, :] + 0.3 * out.mean(dim=1))


def build_features(df):
    """Satni spojeni skup (UTC indeks) -> ulazna obilježja. Koristi samo sadašnjost i prošlost."""
    f = df.drop(columns=["pm25_clean", "pm25_target", "is_valid_raw", "is_imputed_1h",
                         "cams_pm25", "wind_dir_deg"], errors="ignore").copy()

    has_report = df["metar_reports"] > 0
    f["has_ceiling"] = df["ceiling_m"].notna().astype(float)
    for c in CLOUD_COLS:   # prazno uz postojeći izvještaj znači da sloja nema
        f[c] = f[c].mask(has_report & f[c].isna(), NO_CLOUD_M)

    hour, doy = df.index.hour, df.index.day_of_year
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)

    rad = np.deg2rad(df["wind_dir_deg"])
    f["wind_dir_missing"] = df["wind_dir_deg"].isna().astype(float)
    f["wind_dir_sin"] = np.sin(rad).fillna(0.0)
    f["wind_dir_cos"] = np.cos(rad).fillna(0.0)

    pm = df["pm25_clean"]
    for lag in [0, 1, 2, 3, 6, 12, 24]:   # lag 0 = zadnje poznato mjerenje
        f[f"pm25_lag_{lag}h"] = pm.shift(lag)
    f["pm25_roll6h_mean"] = pm.rolling(6, min_periods=1).mean()
    f["pm25_roll24h_mean"] = pm.rolling(24, min_periods=1).mean()
    return f.ffill()   # bez bfill: budućnost se ne koristi


def predict(bundle_path, df_recent, device="cpu"):
    """Predikcija za 24 sata nakon zadnjeg reda u df_recent.

    df_recent: isti oblik kao data/processed/airbih_hourly_*.parquet,
    uzastopni satni redovi (UTC), najmanje 48 sati.
    """
    b = torch.load(bundle_path, map_location=device, weights_only=True)
    if len(df_recent) < 48 or not (df_recent.index.to_series().diff().dropna() == pd.Timedelta("1h")).all():
        raise ValueError("Potrebno je najmanje 48 uzastopnih sati.")
    if df_recent["pm25_clean"].tail(LOOKBACK).isna().mean() > 0.5:
        raise ValueError("Previše PM2.5 mjerenja nedostaje u zadnja 24 sata.")

    f = build_features(df_recent)[b["feature_cols"]].tail(b["lookback"])
    f = f.fillna(dict(zip(b["feature_cols"], b["fill_values"])))
    x = (f.to_numpy(np.float64) - np.array(b["mean"])) / np.array(b["scale"])

    model = PM25LSTM(**b["model_config"]).to(device)
    model.load_state_dict(b["state_dict"])
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(x[None], dtype=torch.float32, device=device))
    values = torch.expm1(out).clamp_min(0).cpu().numpy()[0]
    times = pd.date_range(df_recent.index[-1] + pd.Timedelta("1h"), periods=len(values), freq="h")
    return pd.Series(values, index=times, name="pm25_pred")
