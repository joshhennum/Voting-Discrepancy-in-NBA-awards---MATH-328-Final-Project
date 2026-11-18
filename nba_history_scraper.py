"""
nba_history_scraper.py

Downloads NBA history since the ABA-NBA merger (1976-77 season) from
Basketball Reference, for an award-voting project:

  1. Player per-game stats          (every season)
  2. Player advanced stats          (every season)
  3. Player shooting stats          (1996-97 onward; skipped automatically if missing)
  4. Team results per season        (wins, losses, MOV, SRS, ratings, playoff flag)
  5. Award voting                   (MVP, DPOY, ROY, 6MOY, MIP, Clutch POY, All-NBA,
                                     All-Defense, All-Rookie: votes, points, SHARE)

Requirements:  pip install "pandas>=1.5" requests beautifulsoup4 lxml

Notes
  * About 200+ page requests, paced at 4 seconds each: expect 15-20 minutes the first time.
  * Pages are cached in ./raw_html. If anything fails, just re-run: finished pages are
    not downloaded again. (The cache is shared with nba_scraper.py, so seasons you
    already downloaded there are reused.)
  * Every player row has a Player_ID; every award row has Player_ID + Season, so
    everything joins on ["Player_ID", "Season"].

Outputs (in the current folder)
    nba_history_per_game_<span>.csv
    nba_history_advanced_<span>.csv
    nba_history_shooting_<span>.csv
    nba_history_team_seasons_<span>.csv
    nba_history_award_voting_<span>.csv     (long format: one row per award per player-season)
"""

import re
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup, Comment

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
START_YEAR = 1977   # 1976-77: first season after the ABA-NBA merger
END_YEAR = 2026     # 2025-26

INCLUDE_SHOOTING = True
SHOOTING_FIRST_YEAR = 1997   # shot-distance tables don't exist before this

SPAN = f"{START_YEAR - 1}_{str(START_YEAR)[-2:]}_to_{END_YEAR - 1}_{str(END_YEAR)[-2:]}"
OUTPUT_FILES = {
    "per_game": f"nba_history_per_game_{SPAN}.csv",
    "advanced": f"nba_history_advanced_{SPAN}.csv",
    "shooting": f"nba_history_shooting_{SPAN}.csv",
    "team": f"nba_history_team_seasons_{SPAN}.csv",
    "awards": f"nba_history_award_voting_{SPAN}.csv",
}

# Table ids (several candidates, since ids have changed over the years) plus a
# last-resort fallback that recognizes a table by the data-stat names it contains.
TABLE_SPECS = {
    "per_game": (["per_game_stats", "per_game"],
                 ['data-stat="pts_per_g"', 'data-stat="pos"']),
    "advanced": (["advanced", "advanced_stats"],
                 ['data-stat="per"', 'data-stat="pos"']),
    "shooting": (["shooting", "shooting_stats"], []),
    "team": (["advanced-team", "misc_stats"],
             ['data-stat="mov"', 'data-stat="srs"']),
}

# Award voting tables on awards_<year>.html
AWARD_SPECS = {
    "mvp": ["mvp"],
    "roy": ["roy"],
    "dpoy": ["dpoy"],
    "smoy": ["smoy"],
    "mip": ["mip"],
    "clutch_poy": ["clutch_poy"],
    "all_nba": ["leading_all_nba", "all_league"],
    "all_defense": ["leading_all_defense", "all_defense"],
    "all_rookie": ["leading_all_rookie", "all_rookie"],
}

TEXT_COLUMNS = {"Player", "Player_ID", "Team", "Teams", "Pos", "Awards", "Season"}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

PLAYER_LINK_RE = r"/players/\w/([^/.]+)\.html"
TEAM_LINK_RE = r"/teams/([A-Z0-9]+)/"

CACHE_DIR = Path("raw_html")
CACHE_DIR.mkdir(exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update(HEADERS)


# ----------------------------------------------------------------------------
# DOWNLOADING (cached, rate-limit aware)
# ----------------------------------------------------------------------------
def fetch_html(url, cache_name, max_retries=5):
    """Returns (html, downloaded_now)."""
    cache_file = CACHE_DIR / cache_name
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8"), False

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
        time.sleep(4)  # stay under ~20 requests per minute
        return response.text, True

    raise RuntimeError(f"Gave up after {max_retries} attempts: {url}")


# ----------------------------------------------------------------------------
# FINDING TABLES (visible ones AND ones hidden inside HTML comments)
# ----------------------------------------------------------------------------
def collect_tables(page_html):
    """Returns a list of (table_element, wrapper_div_id) for every table on the page."""
    soup = BeautifulSoup(page_html, "html.parser")
    entries = []

    for table in soup.find_all("table"):
        wrapper = table.find_parent(id=re.compile(r"^all_"))
        entries.append((table, wrapper.get("id") if wrapper else None))

    for comment in soup.find_all(string=lambda t: isinstance(t, Comment)):
        if "<table" not in comment:
            continue
        wrapper_id = comment.parent.get("id") if comment.parent is not None else None
        for table in BeautifulSoup(comment, "html.parser").find_all("table"):
            entries.append((table, wrapper_id))

    return entries


def pick_table(entries, table_ids, markers=()):
    """Find a table by id, then by its wrapper div, then by marker strings."""
    for table_id in table_ids:
        for table, _ in entries:
            if table.get("id") == table_id:
                return str(table)

    for table_id in table_ids:
        for table, wrapper_id in entries:
            if wrapper_id == f"all_{table_id}":
                return str(table)

    if markers:
        for table, _ in entries:
            html = str(table)
            if all(m in html for m in markers):
                return html

    return None


# ----------------------------------------------------------------------------
# GENERIC HELPERS
# ----------------------------------------------------------------------------
def season_label(year):
    return f"{year - 1}-{str(year)[-2:]}"


def flatten_columns(columns):
    """Joins multi-level headers: ('Voting','Share') -> 'Voting_Share'; spacers -> 'Unnamed_spacer'."""
    names = []
    for col in columns:
        parts = col if isinstance(col, tuple) else (col,)
        parts = [str(p).strip() for p in parts if not str(p).startswith("Unnamed")]
        names.append("_".join(parts) if parts else "Unnamed_spacer")
    return names


def flatten_leaf(columns):
    """Keeps only the bottom header level ('Voting','Share') -> 'Share' (made unique)."""
    names, seen = [], {}
    for col in columns:
        parts = col if isinstance(col, tuple) else (col,)
        parts = [str(p).strip() for p in parts if not str(p).startswith("Unnamed")]
        name = parts[-1] if parts else "Unnamed_spacer"
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            name = f"{name}_{seen[name]}"
        names.append(name)
    return names


def cell_text(cell):
    """read_html(extract_links='body') gives (text, href) tuples."""
    return cell[0] if isinstance(cell, tuple) else cell


def cell_href(cell):
    return cell[1] if isinstance(cell, tuple) else None


def drop_spacer_columns(df):
    return df.loc[:, ~pd.Index(df.columns).str.startswith("Unnamed")]


def strip_asterisk(series):
    return series.astype(str).str.replace("*", "", regex=False).str.strip()


# ----------------------------------------------------------------------------
# PLAYER TABLES (per game / advanced / shooting)
# ----------------------------------------------------------------------------
def clean_player_table(df, season_name):
    df.columns = flatten_columns(df.columns)
    df = drop_spacer_columns(df)
    df = df.rename(columns={"Tm": "Team"})

    player_ids = (
        df["Player"].map(cell_href).astype(str).str.extract(PLAYER_LINK_RE)[0]
    )
    df = df.apply(lambda col: col.map(cell_text))
    df.insert(df.columns.get_loc("Player") + 1, "Player_ID", player_ids)

    # Keep only real player rows (drops repeated header rows and League Average).
    df = df[pd.to_numeric(df["Rk"], errors="coerce").notna()].copy()
    df["Player"] = strip_asterisk(df["Player"])

    for col in df.columns:
        if col not in TEXT_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Season"] = season_name

    # Traded players: one combined row ("TOT", or "2TM"/"3TM" in newer seasons)
    # plus one row per team. Keep the combined row and record the teams.
    is_combined = df["Team"].astype(str).str.match(r"^(TOT|\d+TM)$")
    teams_by_player = df[~is_combined].groupby("Player_ID")["Team"].agg(", ".join)
    players_with_combined = set(df.loc[is_combined, "Player_ID"])
    keep_rows = is_combined | ~df["Player_ID"].isin(players_with_combined)
    df = df[keep_rows].copy()

    df.loc[is_combined[df.index], "Team"] = "TOT"
    df.insert(df.columns.get_loc("Team") + 1, "Teams", df["Player_ID"].map(teams_by_player))
    df.insert(df.columns.get_loc("Teams") + 1, "Team_Count", df["Teams"].str.count(",") + 1)

    return df.reset_index(drop=True)


def get_player_data(year, stat_type):
    season = season_label(year)
    cache_name = f"NBA_{year}_{stat_type}.html"
    url = f"https://www.basketball-reference.com/leagues/NBA_{year}_{stat_type}.html"

    print(f"{season} {stat_type}")
    html, _ = fetch_html(url, cache_name)

    ids, markers = TABLE_SPECS[stat_type]
    table_html = pick_table(collect_tables(html), ids, markers)
    if table_html is None:
        print(f"  ! no {stat_type} table found for {season}; skipped")
        return None

    df = pd.read_html(StringIO(table_html), extract_links="body")[0]
    return clean_player_table(df, season)


# ----------------------------------------------------------------------------
# TEAM RESULTS
# ----------------------------------------------------------------------------
TEAM_KEEP = ["Team_Abbr", "Team", "Playoffs", "W", "L", "PW", "PL",
             "MOV", "SOS", "SRS", "ORtg", "DRtg", "NRtg", "Pace"]


def clean_team_table(df, season_name):
    df.columns = flatten_leaf(df.columns)
    df = drop_spacer_columns(df)

    team_abbr = df["Team"].map(cell_href).astype(str).str.extract(TEAM_LINK_RE)[0]
    df = df.apply(lambda col: col.map(cell_text))
    df["Team_Abbr"] = team_abbr

    # Only real team rows have a team link (drops League Average / header rows).
    df = df[df["Team_Abbr"].notna()].copy()

    df["Playoffs"] = df["Team"].astype(str).str.contains("*", regex=False).astype(int)
    df["Team"] = strip_asterisk(df["Team"])

    df = df[[c for c in TEAM_KEEP if c in df.columns]].copy()
    for col in df.columns:
        if col not in {"Team_Abbr", "Team"}:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if {"W", "L"} <= set(df.columns):
        df["Win_Pct"] = df["W"] / (df["W"] + df["L"])
    df["Season"] = season_name
    return df.reset_index(drop=True)


def get_team_data(year):
    season = season_label(year)
    url = f"https://www.basketball-reference.com/leagues/NBA_{year}.html"

    print(f"{season} team results")
    html, _ = fetch_html(url, f"NBA_{year}_season.html")

    ids, markers = TABLE_SPECS["team"]
    table_html = pick_table(collect_tables(html), ids, markers)
    if table_html is None:
        print(f"  ! no team table found for {season}; skipped")
        return None

    df = pd.read_html(StringIO(table_html), extract_links="body")[0]
    return clean_team_table(df, season)


# ----------------------------------------------------------------------------
# AWARD VOTING
# ----------------------------------------------------------------------------
AWARD_RENAMES = {
    "# Tm": "Tier", "Tm": "Team", "First": "First_Place_Votes",
    "Pts Won": "Pts_Won", "Pts Max": "Pts_Max",
    "1st Tm": "Votes_1st_Team", "2nd Tm": "Votes_2nd_Team", "3rd Tm": "Votes_3rd_Team",
}
AWARD_KEEP = ["Rank", "Tier", "Player", "Player_ID", "Pos", "Age", "Team",
              "First_Place_Votes", "Pts_Won", "Pts_Max", "Share",
              "Votes_1st_Team", "Votes_2nd_Team", "Votes_3rd_Team"]
AWARD_NUMERIC = ["Age", "First_Place_Votes", "Pts_Won", "Pts_Max", "Share",
                 "Votes_1st_Team", "Votes_2nd_Team", "Votes_3rd_Team"]


def parse_award_table(table_html, award, season_name):
    df = pd.read_html(StringIO(table_html), extract_links="body")[0]
    df.columns = flatten_leaf(df.columns)
    df = drop_spacer_columns(df)
    if "Player" not in df.columns:
        return None

    player_ids = (
        df["Player"].map(cell_href).astype(str).str.extract(PLAYER_LINK_RE)[0]
    )
    df = df.apply(lambda col: col.map(cell_text))
    df["Player_ID"] = player_ids

    # Keep only real player rows (drops blank spacer rows between teams).
    df = df[df["Player_ID"].notna()].copy()
    if df.empty:
        return None

    df = df.rename(columns=AWARD_RENAMES)
    df = df[[c for c in AWARD_KEEP if c in df.columns]].copy()

    df["Player"] = strip_asterisk(df["Player"])
    for col in AWARD_NUMERIC:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "Rank" in df.columns:
        df["Rank_Num"] = pd.to_numeric(
            df["Rank"].astype(str).str.extract(r"(\d+)")[0], errors="coerce"
        )

    df.insert(0, "Award", award)
    df.insert(0, "Season", season_name)
    return df.reset_index(drop=True)


def get_award_data(year):
    season = season_label(year)
    url = f"https://www.basketball-reference.com/awards/awards_{year}.html"

    print(f"{season} award voting")
    html, _ = fetch_html(url, f"awards_{year}.html")
    entries = collect_tables(html)

    frames, found = [], []
    for award, ids in AWARD_SPECS.items():
        table_html = pick_table(entries, ids)
        if table_html is None:
            continue
        parsed = parse_award_table(table_html, award, season)
        if parsed is not None:
            frames.append(parsed)
            found.append(award)

    print(f"  awards found: {found if found else 'none'}")
    return pd.concat(frames, ignore_index=True) if frames else None


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    collected = {key: [] for key in OUTPUT_FILES}

    for year in range(START_YEAR, END_YEAR + 1):
        stat_types = ["per_game", "advanced"]
        if INCLUDE_SHOOTING and year >= SHOOTING_FIRST_YEAR:
            stat_types.append("shooting")

        for stat in stat_types:
            df = get_player_data(year, stat)
            if df is not None:
                collected[stat].append(df)

        team = get_team_data(year)
        if team is not None:
            collected["team"].append(team)

        awards = get_award_data(year)
        if awards is not None:
            collected["awards"].append(awards)

    print("\nSaving files...\n")
    for key, frames in collected.items():
        if not frames:
            print(f"(nothing collected for {key}; no file written)")
            continue

        combined = pd.concat(frames, ignore_index=True)
        combined.to_csv(OUTPUT_FILES[key], index=False)

        n_seasons = combined["Season"].nunique()
        print(f"Created: {OUTPUT_FILES[key]}")
        print(f"  rows: {len(combined)}, columns: {combined.shape[1]}, seasons: {n_seasons}")

        if key in {"per_game", "advanced", "shooting"}:
            dupes = combined.duplicated(["Player_ID", "Season"]).sum()
            print(f"  duplicate Player_ID+Season rows: {dupes} (should be 0)")

        if key == "awards":
            summary = combined.groupby("Award")["Season"].nunique().to_dict()
            print(f"  seasons of data per award: {summary}")

    print("\nFinished successfully!")


if __name__ == "__main__":
    main()