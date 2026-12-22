"""Koliko sati treba oduzeti od FHMZ vremena da se dobije UTC početak sata (kao u treningu)?"""
import pandas as pd
from fhmz import fetch_fhmz

train = pd.read_parquet("data/processed/airbih_hourly_2021_2025.parquet")["pm25_target"]

for label, start, end in [("ZIMA", "2025-12-01", "2025-12-30"), ("LJETO", "2025-07-01", "2025-07-30")]:
    live = fetch_fhmz(pd.Timestamp(start), pd.Timestamp(end))
    print(f"\n{label}")
    for offset in [0, 1, 2, 3]:
        shifted = live.copy()
        shifted.index -= pd.Timedelta(hours=offset)
        both = pd.concat([shifted.rename("fhmz"), train.rename("eea")], axis=1).dropna()
        diff = (both.fhmz - both.eea).abs()
        print(f"pomak -{offset} h: zajedničkih sati {len(both)}, "
              f"prosječna razlika {diff.mean():.2f}, isti (±0.5) {(diff <= 0.5).mean():.0%}")
