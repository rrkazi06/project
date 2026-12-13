"""Generate synthetic daily streams for the fictional album.

Each song's daily rate comes from data/kworb_daily_rates.csv. Each day gets
that rate plus or minus 5%, drawn from a fixed seed so every run matches.
Run from the project root: python code/generate_streams.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 356
START = "2025-12-07"
END = "2026-12-07"
NOISE = 10000  # max daily swing in streams, up or down
RATES = Path("data/kworb_daily_rates.csv")
OUT = Path("cache/streams.csv")


def main():
    rng = np.random.default_rng(SEED)
    rates = pd.read_csv(RATES)
    dates = pd.date_range(START, END, freq="D")

    frames = []
    for _, row in rates.iterrows():
        wobble = rng.uniform(-NOISE, NOISE, size=len(dates))
        streams = np.clip(np.round(row["daily_streams"] + wobble), 0, None).astype(int)
        frames.append(pd.DataFrame({
            "date": dates.date,
            "song_id": row["song_id"],
            "streams": streams,
        }))

    out = pd.concat(frames, ignore_index=True)
    out["source"] = "synthetic_from_kworb_rate"

    OUT.parent.mkdir(exist_ok=True)
    out.to_csv(OUT, index=False)
    print(out.groupby("song_id")["streams"].sum())


if __name__ == "__main__":
    main()