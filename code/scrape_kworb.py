"""Scrape daily Spotify stream counts for ten tracks from Kworb.

Run once from the project root: python code/scrape_kworb.py
Writes data/kworb_daily_rates.csv, the input for generate_streams.py.
"""
from io import StringIO
from pathlib import Path
import time
import re

import pandas as pd
import requests

URL = "https://kworb.net/spotify/artist/3TVXtAsR1Inumwj472S9r4_songs.html"
OUT = Path("data/kworb_daily_rates.csv")
HEADERS = {"User-Agent": "IST356 class project (student use)"}

# Titles exactly as Kworb lists them, in the order they map to the album's songs
TRACKS = [
    "Survival",
    "Nonstop",
    "Elevate",
    "Emotionless",
    "Jaded",
    "I'm Upset",
    "Peak",
    "Don't Matter To Me (with Michael Jackson)",
    "Can't Take A Joke",
    "Finesse",
]

# Fictional song IDs from data/album.json, in track order
SONG_IDS = [4422, 4423, 4424, 4425, 4426, 4427, 4428, 4429, 4430, 4431]


def fetch_tables():
    response = requests.get(URL, headers=HEADERS, timeout=30)
    response.raise_for_status()
    time.sleep(1)  # pause to be polite to the site
    html = response.content.decode("utf-8")  # raw bytes, decoded as UTF-8
    return pd.read_html(StringIO(html))


def find_song_table(tables):
    for table in tables:
        if "Streams" in table.columns and "Daily" in table.columns:
            return table
    raise ValueError("No table with Streams and Daily columns found")

def clean_title(text):
    """Keep only lowercase letters and digits, so apostrophes and encoding don't matter."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())

def main():
    table = find_song_table(fetch_tables())
    table["match_key"] = table["Song Title"].map(clean_title)
    table["Daily"] = pd.to_numeric(table["Daily"].astype(str).str.replace(",", ""), errors="coerce")

    wanted = {clean_title(t): (t, song_id) for t, song_id in zip(TRACKS, SONG_IDS)}
    picked = table[table["match_key"].isin(wanted)].copy()

    missing = set(wanted) - set(picked["match_key"])
    if missing:
        raise ValueError(f"Titles not found: {[wanted[k][0] for k in missing]}")

    picked["source_track"] = picked["match_key"].map(lambda k: wanted[k][0])
    picked["song_id"] = picked["match_key"].map(lambda k: wanted[k][1])
    picked = picked.sort_values("song_id")

    OUT.parent.mkdir(exist_ok=True)
    picked[["song_id", "source_track", "Daily"]].rename(columns={"Daily": "daily_streams"}).to_csv(OUT, index=False)
    print(picked[["song_id", "source_track", "Daily"]])


if __name__ == "__main__":
    main()