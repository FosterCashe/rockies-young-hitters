"""
Pull Statcast pitch-level data for the Rockies young-hitter project.

What it downloads (one parquet file per season, into ./data):
  1. MLB, 2015-2026 regular season        -> data/mlb_2015.parquet ... mlb_2026.parquet
  2. Triple-A, 2023-2026 regular season   -> data/aaa_2023.parquet ... aaa_2026.parquet
  3. Player info (name, birth date, MLB debut, current team) for every batter
                                          -> data/players.parquet

The script is resumable: if a season's file already exists it is skipped,
so if it crashes or Savant times out, just run it again.

Setup (once):
    pip install pybaseball baseball-stats-python pandas pyarrow requests duckdb

Run:
    python pull_statcast.py              # everything (several hours, run overnight)
    python pull_statcast.py --only aaa   # just Triple-A
    python pull_statcast.py --only mlb   # just MLB
    python pull_statcast.py --only players
"""

import argparse
import os
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

# Everything is saved next to this script: <script folder>/data.
# To save somewhere else, replace this with a full path, e.g.
#   DATA_DIR = Path(r"D:\rockies-project\data")
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# Keep pybaseball's download cache in the same place instead of your home folder.
os.environ.setdefault("PYBASEBALL_CACHE", str(DATA_DIR / "pybaseball_cache"))

MLB_SEASONS = range(2015, 2027)   # 2015 through 2026
AAA_SEASONS = range(2023, 2027)   # all of Triple-A is tracked from 2023 on

# Savant caps a single CSV download at roughly 25,000 rows. If a chunk comes
# back near that size, it probably got cut off, so we split it into single days.
SAVANT_ROW_CAP = 25_000
AAA_CHUNK_DAYS = 3                # ~3 days of Triple-A is ~10-15k pitches
PAUSE_SECONDS = 2                 # be polite to Savant between requests


# ---------------------------------------------------------------------------
# 1. MLB (pybaseball handles chunking and retries for the MLB endpoint)
# ---------------------------------------------------------------------------
def pull_mlb():
    from pybaseball import cache, statcast

    cache.enable()

    for season in MLB_SEASONS:
        out = DATA_DIR / f"mlb_{season}.parquet"
        if out.exists():
            print(f"[mlb {season}] already have it, skipping")
            continue

        # Wide window so early international openers and late games are included.
        # Spring training and postseason rows get filtered out below.
        start, end = f"{season}-03-15", f"{season}-11-05"
        if season == date.today().year:
            end = min(date.fromisoformat(end), date.today()).isoformat()

        print(f"[mlb {season}] pulling {start} to {end} (10-20 min)...")
        try:
            df = statcast(start_dt=start, end_dt=end, verbose=False)
        except Exception as e:
            print(f"[mlb {season}] FAILED: {e}. Re-run the script to retry.")
            continue

        df = df[df["game_type"] == "R"]
        df.to_parquet(out, index=False)
        print(f"[mlb {season}] saved {len(df):,} pitches -> {out}")


# ---------------------------------------------------------------------------
# 2. Triple-A (no chunking in the library, so we do it ourselves)
# ---------------------------------------------------------------------------
def fetch_aaa(start: date, end: date, season: int, tries: int = 4) -> pd.DataFrame:
    """One request to the minor league Statcast search, with retries."""
    from baseball_stats_python import minor_statcast_search

    for attempt in range(1, tries + 1):
        try:
            df = minor_statcast_search(
                season=str(season),
                player_type="batter",
                level="AAA",
                start_dt=start.isoformat(),
                end_dt=end.isoformat(),
            )
            return df if df is not None else pd.DataFrame()
        except pd.errors.EmptyDataError:
            return pd.DataFrame()  # off days return an empty file
        except Exception as e:
            wait = 10 * attempt
            print(f"    attempt {attempt} failed ({e}); waiting {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Gave up on {start} to {end}")


def pull_aaa():
    for season in AAA_SEASONS:
        out = DATA_DIR / f"aaa_{season}.parquet"
        if out.exists():
            print(f"[aaa {season}] already have it, skipping")
            continue

        start, season_end = date(season, 3, 20), date(season, 10, 1)
        season_end = min(season_end, date.today())
        chunks = []

        print(f"[aaa {season}] pulling in {AAA_CHUNK_DAYS}-day chunks...")
        while start <= season_end:
            end = min(start + timedelta(days=AAA_CHUNK_DAYS - 1), season_end)
            df = fetch_aaa(start, end, season)

            # Possibly truncated: redo this window one day at a time.
            if len(df) >= SAVANT_ROW_CAP * 0.95:
                print(f"    {start} to {end} hit the row cap, splitting by day")
                parts = []
                day = start
                while day <= end:
                    parts.append(fetch_aaa(day, day, season))
                    time.sleep(PAUSE_SECONDS)
                    day += timedelta(days=1)
                df = pd.concat(parts, ignore_index=True)

            if len(df):
                chunks.append(df)
            print(f"    {start} to {end}: {len(df):,} pitches")
            time.sleep(PAUSE_SECONDS)
            start = end + timedelta(days=1)

        if not chunks:
            print(f"[aaa {season}] no data returned, nothing saved")
            continue

        season_df = pd.concat(chunks, ignore_index=True)
        # Guard against overlapping windows double-counting pitches.
        key = [c for c in ["game_pk", "at_bat_number", "pitch_number"] if c in season_df]
        if key:
            season_df = season_df.drop_duplicates(subset=key)
        season_df.to_parquet(out, index=False)
        print(f"[aaa {season}] saved {len(season_df):,} pitches -> {out}")


# ---------------------------------------------------------------------------
# 3. Player info from the MLB Stats API (birth dates for the age rule)
# ---------------------------------------------------------------------------
def pull_players():
    files = sorted(DATA_DIR.glob("mlb_*.parquet")) + sorted(DATA_DIR.glob("aaa_*.parquet"))
    if not files:
        print("[players] no Statcast files yet, run the MLB/AAA pulls first")
        return

    ids = set()
    for f in files:
        ids.update(pd.read_parquet(f, columns=["batter"])["batter"].dropna().astype(int))
    ids = sorted(ids)
    print(f"[players] looking up {len(ids):,} batters...")

    rows = []
    for i in range(0, len(ids), 100):
        batch = ",".join(str(x) for x in ids[i:i + 100])
        r = requests.get(
            "https://statsapi.mlb.com/api/v1/people",
            params={"personIds": batch, "hydrate": "currentTeam"},
            timeout=30,
        )
        r.raise_for_status()
        for p in r.json().get("people", []):
            team = p.get("currentTeam", {}) or {}
            rows.append({
                "player_id": p["id"],
                "name": p.get("fullName"),
                "birth_date": p.get("birthDate"),
                "mlb_debut_date": p.get("mlbDebutDate"),
                "bats": (p.get("batSide") or {}).get("code"),
                "primary_position": (p.get("primaryPosition") or {}).get("abbreviation"),
                "current_team_id": team.get("id"),
                "current_team_name": team.get("name"),
                "current_parent_org_id": team.get("parentOrgId"),
            })
        time.sleep(0.5)

    players = pd.DataFrame(rows)
    out = DATA_DIR / "players.parquet"
    players.to_parquet(out, index=False)
    print(f"[players] saved {len(players):,} players -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["mlb", "aaa", "players"])
    args = parser.parse_args()

    # Triple-A first: it's faster and it's the part most likely to need fixing.
    if args.only in (None, "aaa"):
        pull_aaa()
    if args.only in (None, "mlb"):
        pull_mlb()
    if args.only in (None, "players"):
        pull_players()

    print("Done.")
