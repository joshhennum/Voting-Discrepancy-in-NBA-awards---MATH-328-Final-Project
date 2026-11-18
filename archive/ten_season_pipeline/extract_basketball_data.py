"""
Downloads 10 seasons of NBA player data from Basketball Reference:
  - per-game stats
  - advanced stats
  - shooting stats (by distance, dunks, corner 3s, heaves, etc.)

Requirements:  pip install "pandas>=1.5" requests beautifulsoup4 lxml

Every row has a Player_ID (Basketball Reference's unique id, e.g. "curryst01"),
so you can safely join the three files on ["Player_ID", "Season"].

Players traded mid-season get ONE row per season: Basketball Reference's
combined full-season row (Team = "TOT"). Two extra columns describe the stints:
  - Teams:      every team they played for, in order, e.g. "GSW, LAL"
  - Team_Count: how many teams that is
"""

import re
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup, Comment

# 2017 = 2016-17 season
# 2026 = 2025-26 season
START_YEAR = 2017
END_YEAR = 2026

STAT_TYPES = ["per_game", "advanced", "shooting"]

# Basketball Reference has used different table ids over the years,
# so we try several candidates for each stat type.
TABLE_IDS = {
    "per_game": ["per_game_stats", "per_game"],
    "advanced": ["advanced", "advanced_stats"],
    "shooting": ["shooting", "shooting_stats"],
}

OUTPUT_FILES = {
    "per_game": "nba_per_game_2016_17_to_2025_26.csv",
    "advanced": "nba_advanced_2016_17_to_2025_26.csv",
    "shooting": "nba_shooting_2016_17_to_2025_26.csv",
}

# Columns that stay as text; everything else is converted to numbers.
TEXT_COLUMNS = {"Player", "Player_ID", "Team", "Teams", "Pos", "Awards", "Season"}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# Raw HTML is cached here so re-runs don't re-download (and don't get rate limited).
CACHE_DIR = Path("raw_html")
CACHE_DIR.mkdir(exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def fetch_html(url, cache_name, max_retries=5):
    """Download a page (with caching and retry on rate limiting)."""
    cache_file = CACHE_DIR / cache_name
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")

    for attempt in range(1, max_retries + 1):
        response = SESSION.get(url, timeout=30)

        if response.status_code == 429:
            wait = int(response.headers.get("Retry-After", 60 * attempt))
            print(f"  Rate limited (429). Waiting {wait} seconds...")
            time.sleep(wait)
            continue

        response.raise_for_status()
        response.encoding = "utf-8"
        cache_file.write_text(response.text, encoding="utf-8")
        return response.text

    raise RuntimeError(f"Gave up after {max_retries} attempts: {url}")


def get_table_html(page_html, table_ids):
    """
    Finds a Basketball Reference table. Some tables are visible normally,
    while others are hidden inside HTML comments.
    """
    soup = BeautifulSoup(page_html, "html.parser")

    # 1) Try to find the table normally.
    for table_id in table_ids:
        table = soup.find("table", {"id": table_id})
        if table is not None:
            return str(table)

    # 2) Search inside HTML comments (parsed, so we extract only the table).
    for comment in soup.find_all(string=lambda t: isinstance(t, Comment)):
        if not any(table_id in comment for table_id in table_ids):
            continue
        comment_soup = BeautifulSoup(comment, "html.parser")
        for table_id in table_ids:
            table = comment_soup.find("table", {"id": table_id})
            if table is not None:
                return str(table)

    found = [t.get("id") for t in soup.find_all("table") if t.get("id")]
    raise ValueError(
        f"Could not find any of these tables: {table_ids}. "
        f"Tables on the page: {found}"
    )


def flatten_columns(columns):
    """
    Turns (possibly two-level) headers into single names.
    e.g. ("% of FGA by Distance", "0-3") -> "% of FGA by Distance_0-3"
    Blank spacer columns become "Unnamed_spacer" so they can be dropped.
    """
    names = []
    for col in columns:
        parts = col if isinstance(col, tuple) else (col,)
        parts = [str(p).strip() for p in parts if not str(p).startswith("Unnamed")]
        names.append("_".join(parts) if parts else "Unnamed_spacer")
    return names


def cell_text(cell):
    """read_html(extract_links='body') gives (text, href) tuples."""
    return cell[0] if isinstance(cell, tuple) else cell


def cell_href(cell):
    return cell[1] if isinstance(cell, tuple) else None


def clean_table(df, season_name):
    """Clean one season's raw table."""

    df.columns = flatten_columns(df.columns)
    df = df.loc[:, ~pd.Index(df.columns).str.startswith("Unnamed")]

    # Newer seasons may call the team column "Team" instead of "Tm".
    df = df.rename(columns={"Tm": "Team"})

    # Pull the player id out of each player's link: /players/c/curryst01.html
    player_ids = (
        df["Player"]
        .map(cell_href)
        .astype(str)
        .str.extract(r"/players/\w/([^/.]+)\.html")[0]
    )

    # Replace (text, href) tuples with plain text.
    df = df.apply(lambda col: col.map(cell_text))
    df.insert(df.columns.get_loc("Player") + 1, "Player_ID", player_ids)

    # Keep only real player rows: removes repeated header rows and the
    # "League Average" footer row.
    df = df[pd.to_numeric(df["Rk"], errors="coerce").notna()].copy()

    # Remove Hall of Fame asterisks from names.
    df["Player"] = df["Player"].astype(str).str.replace("*", "", regex=False).str.strip()

    # Convert stat columns to numbers.
    for col in df.columns:
        if col not in TEXT_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Season"] = season_name

    # Traded players have one combined row ("TOT" in older seasons, "2TM"/"3TM"
    # in newer ones) plus one row per team. Record the teams, keep the combined row.
    is_combined = df["Team"].astype(str).str.match(r"^(TOT|\d+TM)$")

    teams_by_player = (
        df[~is_combined].groupby("Player_ID")["Team"].agg(", ".join)
    )
    players_with_combined = set(df.loc[is_combined, "Player_ID"])
    keep_rows = is_combined | ~df["Player_ID"].isin(players_with_combined)
    df = df[keep_rows].copy()

    df.loc[is_combined[df.index], "Team"] = "TOT"
    df.insert(df.columns.get_loc("Team") + 1, "Teams", df["Player_ID"].map(teams_by_player))
    df.insert(df.columns.get_loc("Teams") + 1, "Team_Count", df["Teams"].str.count(",") + 1)

    return df.reset_index(drop=True)


def get_season_data(year, stat_type):
    """Downloads and cleans one season table for the given stat type."""
    season_name = f"{year - 1}-{str(year)[-2:]}"
    cache_name = f"NBA_{year}_{stat_type}.html"
    url = f"https://www.basketball-reference.com/leagues/NBA_{year}_{stat_type}.html"

    print(f"Downloading {season_name} {stat_type} data...")

    already_cached = (CACHE_DIR / cache_name).exists()
    page_html = fetch_html(url, cache_name)

    table_html = get_table_html(page_html, TABLE_IDS[stat_type])
    df = pd.read_html(StringIO(table_html), extract_links="body")[0]
    df = clean_table(df, season_name)

    # Pause only after real downloads (the site allows ~20 requests per minute).
    if not already_cached:
        time.sleep(4)

    return df


def main():
    seasons = {stat: [] for stat in STAT_TYPES}

    for year in range(START_YEAR, END_YEAR + 1):
        for stat in STAT_TYPES:
            seasons[stat].append(get_season_data(year, stat))

    print("\nFinished downloading. Saving files...\n")

    for stat in STAT_TYPES:
        combined = pd.concat(seasons[stat], ignore_index=True)
        combined.to_csv(OUTPUT_FILES[stat], index=False)

        duplicates = combined.duplicated(["Player_ID", "Season"]).sum()
        print(f"Created: {OUTPUT_FILES[stat]}")
        print(f"  player-season rows: {len(combined)}, "
              f"columns: {combined.shape[1]}, "
              f"duplicate Player_ID+Season rows: {duplicates}")

    print("\nFinished successfully!")


if __name__ == "__main__":
    main()