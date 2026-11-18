"""
clean_nba_data.py

Cleans, merges and validates the three CSVs produced by nba_scraper.py and
writes one analysis-ready master file.

Run AFTER nba_scraper.py (the three input CSVs must be in the same folder):
    python clean_nba_data.py

Outputs
    nba_master_2016_17_to_2025_26.csv   one row per player per season
    nba_data_dictionary.csv             every column explained (source, meaning, range)
    nba_outliers_for_review.csv         rows that look odd (NOTHING is changed or deleted)
    nba_cleaning_report.txt             a log of everything the script checked/did

Steps
    1. Validate the raw files
    2. Standardize column names, types and team abbreviations
    3. Merge per-game + advanced + shooting on Player_ID + Season
    4. Check missing values (missing is never filled with zero)
    5. Normalize categories (positions, awards)
    6. Flag small samples (qualified = 41+ games AND 15+ minutes per game)
    7. Add season info (shortened seasons)
    8. Sanity checks
    9. Export
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
START_YEAR = 2017  # 2016-17
END_YEAR = 2026    # 2025-26

INPUT_FILES = {
    "per_game": "nba_per_game_2016_17_to_2025_26.csv",
    "advanced": "nba_advanced_2016_17_to_2025_26.csv",
    "shooting": "nba_shooting_2016_17_to_2025_26.csv",
}

OUTPUT_MASTER = "nba_master_2016_17_to_2025_26.csv"
OUTPUT_DICTIONARY = "nba_data_dictionary.csv"
OUTPUT_OUTLIERS = "nba_outliers_for_review.csv"
OUTPUT_REPORT = "nba_cleaning_report.txt"

# "Qualified" player-season thresholds (small-sample flag)
MIN_GAMES = 41
MIN_MINUTES_PER_GAME = 15.0

KEYS = ["player_id", "season"]
EXPECTED_SEASONS = [f"{y - 1}-{str(y)[-2:]}" for y in range(START_YEAR, END_YEAR + 1)]

# Regular-season length. 2019-20 was cut short by COVID (teams played 63-75 games,
# so 72 is a nominal figure); 2020-21 was a 72-game season.
SHORTENED_SEASONS = {"2019-20": 72, "2020-21": 72}
FULL_SEASON_GAMES = 82

# Basketball Reference codes -> official NBA codes (used by NBA.com and most other sources)
TEAM_CODE_MAP = {"BRK": "BKN", "CHO": "CHA", "PHO": "PHX"}
VALID_TEAMS = {
    "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW",
    "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NOP", "NYK",
    "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SAS", "TOR", "UTA", "WAS",
}
VALID_POSITIONS = {"PG", "SG", "SF", "PF", "C"}

TEXT_COLUMNS = {"player", "player_id", "team", "teams", "pos", "awards", "season"}

# ----------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------
REPORT_LINES = []
OUTLIERS = []
COLUMN_SOURCE = {}


def log(message=""):
    print(message)
    REPORT_LINES.append(str(message))


def flag_rows(df, mask, issue, value_cols=()):
    """Record rows that look odd (for review only; the data is not changed)."""
    sub = df.loc[mask]
    if sub.empty:
        return
    for _, row in sub.iterrows():
        values = "; ".join(f"{c}={row[c]}" for c in value_cols if c in df.columns)
        OUTLIERS.append({
            "player_id": row.get("player_id"),
            "player": row.get("player"),
            "season": row.get("season"),
            "issue": issue,
            "values": values,
        })
    extra = ""
    if "qualified" in sub.columns:
        extra = f" ({int(sub['qualified'].sum())} of them qualified)"
    log(f"  ! {issue}: {len(sub)} rows{extra}")


# ----------------------------------------------------------------------------
# STEP 1: LOAD + VALIDATE RAW FILES
# ----------------------------------------------------------------------------
def load_and_validate(label, path):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Could not find {path}. Run nba_scraper.py first, and run this "
            f"script from the same folder."
        )

    df = pd.read_csv(path, dtype={"Player_ID": str})
    log(f"\n[{label}] {path}: {len(df)} rows, {df.shape[1]} columns")

    seasons_found = set(df["Season"].dropna().unique())
    missing_seasons = [s for s in EXPECTED_SEASONS if s not in seasons_found]
    if missing_seasons:
        log(f"  ! missing seasons: {missing_seasons}")

    per_season = df.groupby("Season").size()
    odd = per_season[(per_season < 400) | (per_season > 700)]
    if len(odd):
        log(f"  ! unusual row counts (expected roughly 450-600): {odd.to_dict()}")

    no_id = int(df["Player_ID"].isna().sum())
    if no_id:
        log(f"  ! {no_id} rows have no Player_ID and were dropped")
        df = df[df["Player_ID"].notna()].copy()

    dupes = int(df.duplicated(["Player_ID", "Season"]).sum())
    if dupes:
        log(f"  ! {dupes} duplicate Player_ID+Season rows; kept the first of each")
        df = df.drop_duplicates(["Player_ID", "Season"], keep="first").copy()

    if not missing_seasons and not no_id and not dupes and not len(odd):
        log("  ok: all seasons present, no duplicates, no missing IDs")

    return df


# ----------------------------------------------------------------------------
# STEP 2: COLUMN NAMES, TYPES, TEAM CODES
# ----------------------------------------------------------------------------
EXPLICIT_RENAMES = {
    "Player": "player", "Player_ID": "player_id", "Season": "season",
    "Age": "age", "Team": "team", "Tm": "team", "Teams": "teams",
    "Team_Count": "team_count", "Pos": "pos", "Awards": "awards",
    "G": "games", "GS": "games_started",
    "3P": "fg3", "3PA": "fg3a", "3P%": "fg3_pct",
    "2P": "fg2", "2PA": "fg2a", "2P%": "fg2_pct",
    "3PAr": "fg3a_rate", "FTr": "ft_rate", "Dist.": "avg_shot_dist_ft",
}

# MP means minutes PER GAME in the per-game file but TOTAL minutes in the others.
SOURCE_RENAMES = {
    "per_game": {"MP": "mp_per_game"},
    "advanced": {"MP": "mp_total"},
    "shooting": {"MP": "mp_total"},
}

DIST_SUFFIX = {
    "2P": "2p", "0-3": "0_3ft", "3-10": "3_10ft",
    "10-16": "10_16ft", "16-3P": "16ft_3p", "3P": "3p",
}

SHOOTING_OTHER = {
    ("dunks", "%fga"): "dunk_fga_pct",
    ("dunks", "md."): "dunks_made",
    ("layups", "%fga"): "layup_fga_pct",
    ("layups", "md."): "layups_made",
    ("corner 3s", "%3pa"): "corner3_pct_of_3pa",
    ("corner 3s", "3p%"): "corner3_fg_pct",
    ("heaves", "att."): "heave_att",
    ("heaves", "md."): "heave_made",
}


def to_snake(name):
    s = str(name).strip()
    s = s.replace("%", " pct ").replace("/", " per ").replace("+", " plus ")
    s = s.replace("'", "").replace("\u2019", "")
    s = re.sub(r"[^0-9A-Za-z]+", "_", s).strip("_").lower()
    if s and s[0].isdigit():
        s = "x" + s
    return s


def shooting_name(col):
    """Names for the two-level shooting headers, e.g. 'FG% by Distance_0-3'."""
    if "_" not in col:
        return None
    group, leaf = col.split("_", 1)
    g = group.lower().replace("'", "").replace("\u2019", "").strip()

    if leaf in DIST_SUFFIX:
        if g == "% of fga by distance":
            return f"fga_pct_{DIST_SUFFIX[leaf]}"
        if g == "fg% by distance":
            return f"fg_pct_{DIST_SUFFIX[leaf]}"
        if g.startswith("% of fg ast"):
            return f"fg_ast_pct_{DIST_SUFFIX[leaf]}"

    return SHOOTING_OTHER.get((g, leaf.lower()))


def rename_columns(df, source):
    df = df.drop(columns=[c for c in ["Rk"] if c in df.columns])

    mapping = {}
    for col in df.columns:
        new = (
            SOURCE_RENAMES[source].get(col)
            or EXPLICIT_RENAMES.get(col)
            or shooting_name(col)
            or to_snake(col)
        )
        mapping[col] = new

    # Guard against two columns ending up with the same name.
    seen = {}
    for col, new in mapping.items():
        if new in seen:
            seen[new] += 1
            mapping[col] = f"{new}_{seen[new]}"
        else:
            seen[new] = 1

    return df.rename(columns=mapping)


def fix_team_list(value):
    if pd.isna(value):
        return value
    tokens = [t.strip() for t in str(value).split(",")]
    return ", ".join(TEAM_CODE_MAP.get(t, t) for t in tokens)


def prepare_source(label, df):
    df = rename_columns(df, label)

    for col in df.columns:
        if col not in TEXT_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ["player", "player_id", "season"]:
        df[col] = df[col].astype(str).str.strip()

    for col in ["team", "teams"]:
        if col in df.columns:
            df[col] = df[col].map(fix_team_list)

    log(f"[{label}] standardized {df.shape[1]} column names; team codes unified")
    return df


# ----------------------------------------------------------------------------
# STEP 3: MERGE
# ----------------------------------------------------------------------------
def agreement_rate(a, b):
    """Share of overlapping rows where two columns hold the same value."""
    both = a.notna() & b.notna()
    if both.sum() == 0:
        return None
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        same = np.isclose(a[both].astype(float), b[both].astype(float), atol=1e-3)
        return float(np.mean(same))
    return float((a[both].astype(str) == b[both].astype(str)).mean())


MISSING_FROM_SOURCE = []


def merge_sources(master, other, label):
    other = other.set_index(KEYS)

    only_master = master.index.difference(other.index)
    only_other = other.index.difference(master.index)
    log(f"  + {label}: {len(other)} rows | only in earlier files: {len(only_master)}"
        f" | only in {label}: {len(only_other)}")
    for key in only_master:
        MISSING_FROM_SOURCE.append((key, f"missing from {label} file"))
    for key in only_other:
        MISSING_FROM_SOURCE.append((key, f"only present in {label} file"))

    union = master.index.union(other.index)
    master = master.reindex(union)
    other = other.reindex(union)

    new_cols = {}
    shared = []
    for col in other.columns:
        if col in master.columns:
            rate = agreement_rate(master[col], other[col])
            if rate is None or rate >= 0.99:
                # Same information in both files: keep one copy, fill any gaps.
                master[col] = master[col].where(master[col].notna(), other[col])
                shared.append(col)
            else:
                new_name = f"{col}_{label}"
                new_cols[new_name] = other[col]
                COLUMN_SOURCE[new_name] = label
                log(f"    ! '{col}' differs between files ({rate:.0%} agree); "
                    f"kept both as '{col}' and '{new_name}'")
        else:
            new_cols[col] = other[col]
            COLUMN_SOURCE[col] = label

    if new_cols:
        master = pd.concat([master, pd.DataFrame(new_cols, index=master.index)], axis=1)

    log(f"    shared columns verified as identical and kept once: {shared}")
    return master


# ----------------------------------------------------------------------------
# STEP 4: MISSING VALUES
# ----------------------------------------------------------------------------
PCT_ATTEMPT_PAIRS = [
    ("fg_pct", "fga"), ("fg2_pct", "fg2a"), ("fg3_pct", "fg3a"),
    ("ft_pct", "fta"), ("efg_pct", "fga"),
]


def check_missing(df):
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    log(f"  columns with any missing values: {len(missing)} of {df.shape[1]}")
    for col, n in missing.head(15).items():
        log(f"    {col}: {n} missing ({n / len(df):.1%})")
    if len(missing) > 15:
        log(f"    ... and {len(missing) - 15} more (see the data dictionary)")

    log("  Missing percentages are left as missing (no attempts is not 0%).")
    log("  Checking that missing percentages line up with zero attempts:")
    all_ok = True
    for pct, att in PCT_ATTEMPT_PAIRS:
        if pct in df.columns and att in df.columns:
            before = len(OUTLIERS)
            flag_rows(df, df[pct].isna() & (df[att] > 0),
                      f"{pct} missing although {att} > 0", [pct, att])
            flag_rows(df, df[pct].notna() & (df[att] == 0),
                      f"{pct} present although {att} = 0", [pct, att])
            all_ok = all_ok and len(OUTLIERS) == before
    if all_ok:
        log("    ok: every missing percentage matches zero attempts")


# ----------------------------------------------------------------------------
# STEP 5: CATEGORIES
# ----------------------------------------------------------------------------
AWARD_COLUMNS = [
    "all_star", "all_nba_1", "all_nba_2", "all_nba_3", "all_nba_any",
    "all_defense_1", "all_defense_2", "all_defense_any",
    "mvp_rank", "dpoy_rank", "roy_rank", "mip_rank", "smoy_rank", "cpoy_rank",
]
KNOWN_AWARD_CODES = {"MVP", "DPOY", "ROY", "MIP", "6MOY", "CPOY", "AS",
                     "NBA1", "NBA2", "NBA3", "DEF1", "DEF2"}


def add_award_columns(df):
    aw = df["awards"].fillna("").astype(str)

    def has(code):
        return aw.str.contains(rf"(?:^|,)\s*{re.escape(code)}\s*(?:,|$)", regex=True)

    def rank(code):
        return pd.to_numeric(
            aw.str.extract(rf"(?:^|,)\s*{re.escape(code)}-(\d+)")[0], errors="coerce"
        )

    df["all_star"] = has("AS").astype(int)
    df["all_nba_1"] = has("NBA1").astype(int)
    df["all_nba_2"] = has("NBA2").astype(int)
    df["all_nba_3"] = has("NBA3").astype(int)
    df["all_nba_any"] = df[["all_nba_1", "all_nba_2", "all_nba_3"]].max(axis=1)
    df["all_defense_1"] = has("DEF1").astype(int)
    df["all_defense_2"] = has("DEF2").astype(int)
    df["all_defense_any"] = df[["all_defense_1", "all_defense_2"]].max(axis=1)
    df["mvp_rank"] = rank("MVP")
    df["dpoy_rank"] = rank("DPOY")
    df["roy_rank"] = rank("ROY")
    df["mip_rank"] = rank("MIP")
    df["smoy_rank"] = rank("6MOY")
    df["cpoy_rank"] = rank("CPOY")

    # Warn about award codes we don't parse (they stay in the raw 'awards' text).
    tokens = aw[aw != ""].str.split(",").explode().str.strip()
    codes = set(tokens.str.replace(r"-\d+$", "", regex=True))
    unknown = sorted(c for c in codes if c and c not in KNOWN_AWARD_CODES)
    if unknown:
        log(f"  ! award codes not turned into columns (kept in 'awards' text): {unknown}")
    return df


def normalize_categories(df):
    # Team codes were unified in step 2; check that they are all recognized.
    bad_team = df["team"].notna() & ~df["team"].isin(VALID_TEAMS | {"TOT"})
    flag_rows(df, bad_team, "unrecognized team code", ["team"])

    team_tokens = df["teams"].dropna().str.split(", ").explode().unique()
    bad_codes = sorted(t for t in team_tokens if t not in VALID_TEAMS)
    if bad_codes:
        log(f"  ! unrecognized codes in 'teams': {bad_codes}")
    else:
        log("  ok: all team codes recognized (30 teams + TOT)")

    # Positions: keep the original, add the primary position and a hybrid flag.
    df["pos_primary"] = df["pos"].str.split("-").str[0]
    df["is_hybrid_pos"] = df["pos"].str.contains("-", na=False).astype(int)
    bad_pos = df["pos_primary"].notna() & ~df["pos_primary"].isin(VALID_POSITIONS)
    flag_rows(df, bad_pos, "unrecognized position", ["pos"])
    log(f"  positions: {int(df['is_hybrid_pos'].sum())} hybrid-position rows "
        f"(e.g. SG-SF); primary position = first listed")

    df = add_award_columns(df)
    log(f"  awards parsed: {int(df['all_star'].sum())} All-Star, "
        f"{int(df['all_nba_any'].sum())} All-NBA, "
        f"{int(df['all_defense_any'].sum())} All-Defense player-seasons")
    return df


# ----------------------------------------------------------------------------
# STEPS 6 + 7: SMALL-SAMPLE FLAG, SEASON INFO
# ----------------------------------------------------------------------------
def add_qualified_flag(df):
    df["qualified"] = (
        (df["games"] >= MIN_GAMES) & (df["mp_per_game"] >= MIN_MINUTES_PER_GAME)
    ).astype(int)
    log(f"  qualified = games >= {MIN_GAMES} AND minutes per game >= {MIN_MINUTES_PER_GAME:g}")
    log(f"  {int(df['qualified'].sum())} of {len(df)} player-seasons qualify (no rows removed)")
    per_season = df.groupby("season")["qualified"].sum().to_dict()
    log(f"  qualified per season: {per_season}")
    return df


def add_season_info(df):
    df["season_start_year"] = df["season"].str[:4].astype(int)
    df["season_end_year"] = df["season_start_year"] + 1
    df["season_games"] = df["season"].map(SHORTENED_SEASONS).fillna(FULL_SEASON_GAMES).astype(int)
    df["shortened_season"] = df["season"].isin(SHORTENED_SEASONS).astype(int)
    log(f"  shortened seasons flagged: {sorted(SHORTENED_SEASONS)}")
    return df


# ----------------------------------------------------------------------------
# STEP 8: SANITY CHECKS (report only, nothing is modified)
# ----------------------------------------------------------------------------
PERCENT_100_COLUMNS = ["orb_pct", "drb_pct", "trb_pct", "ast_pct", "stl_pct", "blk_pct",
                       "tov_pct", "usg_pct"]
FRACTION_PREFIXES = ("fga_pct_", "fg_pct_", "fg_ast_pct_")
FRACTION_COLUMNS = ["fg_pct", "fg2_pct", "fg3_pct", "ft_pct", "efg_pct", "ts_pct",
                    "fg3a_rate", "ft_rate", "dunk_fga_pct", "layup_fga_pct",
                    "corner3_pct_of_3pa", "corner3_fg_pct"]
DISTANCE_SHARE_COLUMNS = ["fga_pct_0_3ft", "fga_pct_3_10ft", "fga_pct_10_16ft",
                          "fga_pct_16ft_3p", "fga_pct_3p"]


def sanity_checks(df):
    # Percentages on a 0-1 scale
    fraction_cols = [c for c in df.columns
                     if c in FRACTION_COLUMNS or c.startswith(FRACTION_PREFIXES)]
    for col in fraction_cols:
        bad = df[col].notna() & ((df[col] < 0) | (df[col] > 1))
        flag_rows(df, bad, f"{col} outside 0-1", [col, "games", "mp_per_game"])

    # Rate stats on a 0-100 scale
    for col in PERCENT_100_COLUMNS:
        if col in df.columns:
            bad = df[col].notna() & ((df[col] < 0) | (df[col] > 100))
            flag_rows(df, bad, f"{col} outside 0-100", [col, "games", "mp_per_game"])

    # Shot-distance shares should add up to about 100%
    if all(c in df.columns for c in DISTANCE_SHARE_COLUMNS):
        total = df[DISTANCE_SHARE_COLUMNS].sum(axis=1, min_count=len(DISTANCE_SHARE_COLUMNS))
        bad = total.notna() & ((total - 1).abs() > 0.02)
        df["_dist_total"] = total
        flag_rows(df, bad, "shot-distance shares do not sum to ~1", ["_dist_total"])
        df.drop(columns="_dist_total", inplace=True)

    # Basic plausibility
    if "age" in df.columns:
        flag_rows(df, df["age"].notna() & ((df["age"] < 18) | (df["age"] > 46)),
                  "age outside 18-46", ["age"])
    flag_rows(df, df["mp_per_game"].notna() & ((df["mp_per_game"] <= 0) | (df["mp_per_game"] > 48)),
              "minutes per game outside 0-48", ["mp_per_game"])
    flag_rows(df, df["games"].notna() & ((df["games"] < 1) | (df["games"] > FULL_SEASON_GAMES)),
              "games outside 1-82", ["games"])
    if "games_started" in df.columns:
        flag_rows(df, df["games_started"] > df["games"],
                  "games started exceeds games played", ["games_started", "games"])

    # Cross-file consistency: total minutes ~ games x minutes per game
    if "mp_total" in df.columns:
        expected = df["games"] * df["mp_per_game"]
        tolerance = df["games"] * 0.06 + 1
        bad = df["mp_total"].notna() & expected.notna() & ((df["mp_total"] - expected).abs() > tolerance)
        flag_rows(df, bad, "total minutes inconsistent with games x minutes per game",
                  ["mp_total", "games", "mp_per_game"])

    # Rows per season
    per_season = df.groupby("season").size()
    log(f"  rows per season: {per_season.to_dict()}")

    if not OUTLIERS:
        log("  ok: no outliers found")
    else:
        log(f"  {len(OUTLIERS)} outlier flags recorded in {OUTPUT_OUTLIERS} (data left unchanged)")
        log("  tip: filter that file on qualified players first; tiny samples are the usual cause")


# ----------------------------------------------------------------------------
# STEP 9: EXPORT + DATA DICTIONARY
# ----------------------------------------------------------------------------
FRONT_COLUMNS = [
    "player_id", "player", "season", "season_start_year", "season_end_year",
    "season_games", "shortened_season", "age", "team", "teams", "team_count",
    "pos", "pos_primary", "is_hybrid_pos", "games", "games_started",
    "mp_per_game", "mp_total", "qualified", "awards",
] + AWARD_COLUMNS

INTEGER_COLUMNS = ["age", "games", "games_started", "team_count", "mp_total"]

DESCRIPTIONS = {
    "player_id": "Basketball Reference unique player id (join key, together with season)",
    "player": "Player name (Hall of Fame asterisks removed)",
    "season": "Season label, e.g. 2016-17 (join key, together with player_id)",
    "season_start_year": "Calendar year the season started",
    "season_end_year": "Calendar year the season ended",
    "season_games": "Scheduled regular-season games (nominal; 2019-20 actually ranged 63-75 per team)",
    "shortened_season": "1 if the season was shortened (2019-20, 2020-21)",
    "age": "Player age on Feb 1 of the season (Basketball Reference convention)",
    "team": "Team (official NBA code). TOT = combined row for a player traded mid-season",
    "teams": "All teams the player appeared for that season, in order",
    "team_count": "Number of teams the player appeared for that season",
    "pos": "Listed position(s), e.g. SG-SF",
    "pos_primary": "First listed position (PG, SG, SF, PF, C)",
    "is_hybrid_pos": "1 if more than one position is listed",
    "games": "Games played",
    "games_started": "Games started",
    "mp_per_game": "Minutes per game",
    "mp_total": "Total minutes played in the season",
    "qualified": f"1 if games >= {MIN_GAMES} AND minutes per game >= {MIN_MINUTES_PER_GAME:g} (small-sample flag)",
    "awards": "Raw awards text from Basketball Reference",
    "all_star": "1 if an All-Star that season",
    "all_nba_1": "1 if All-NBA First Team",
    "all_nba_2": "1 if All-NBA Second Team",
    "all_nba_3": "1 if All-NBA Third Team",
    "all_nba_any": "1 if on any All-NBA team",
    "all_defense_1": "1 if All-Defensive First Team",
    "all_defense_2": "1 if All-Defensive Second Team",
    "all_defense_any": "1 if on any All-Defensive team",
    "mvp_rank": "Finish in MVP voting (1 = winner); blank if not in the voting",
    "dpoy_rank": "Finish in Defensive Player of the Year voting (1 = winner)",
    "roy_rank": "Finish in Rookie of the Year voting (1 = winner)",
    "mip_rank": "Finish in Most Improved Player voting (1 = winner)",
    "smoy_rank": "Finish in Sixth Man of the Year voting (1 = winner)",
    "cpoy_rank": "Finish in Clutch Player of the Year voting (1 = winner)",
    # per-game
    "fg": "Field goals made per game", "fga": "Field goals attempted per game",
    "fg_pct": "Field goal percentage (0-1)",
    "fg3": "3-pointers made per game", "fg3a": "3-pointers attempted per game",
    "fg3_pct": "3-point percentage (0-1)",
    "fg2": "2-pointers made per game", "fg2a": "2-pointers attempted per game",
    "fg2_pct": "2-point percentage (0-1)",
    "efg_pct": "Effective field goal percentage (0-1)",
    "ft": "Free throws made per game", "fta": "Free throws attempted per game",
    "ft_pct": "Free throw percentage (0-1)",
    "orb": "Offensive rebounds per game", "drb": "Defensive rebounds per game",
    "trb": "Total rebounds per game", "ast": "Assists per game",
    "stl": "Steals per game", "blk": "Blocks per game",
    "tov": "Turnovers per game", "pf": "Personal fouls per game",
    "pts": "Points per game",
    # advanced
    "per": "Player Efficiency Rating (league average = 15)",
    "ts_pct": "True shooting percentage (0-1)",
    "fg3a_rate": "Share of field-goal attempts that are 3-pointers (0-1)",
    "ft_rate": "Free throw attempts per field-goal attempt",
    "orb_pct": "Offensive rebound percentage (0-100)",
    "drb_pct": "Defensive rebound percentage (0-100)",
    "trb_pct": "Total rebound percentage (0-100)",
    "ast_pct": "Assist percentage (0-100)",
    "stl_pct": "Steal percentage (0-100)",
    "blk_pct": "Block percentage (0-100)",
    "tov_pct": "Turnover percentage (0-100)",
    "usg_pct": "Usage percentage (0-100)",
    "ows": "Offensive win shares", "dws": "Defensive win shares", "ws": "Win shares",
    "ws_per_48": "Win shares per 48 minutes",
    "obpm": "Offensive box plus/minus", "dbpm": "Defensive box plus/minus",
    "bpm": "Box plus/minus", "vorp": "Value over replacement player",
    # shooting
    "avg_shot_dist_ft": "Average shot distance in feet",
    "dunk_fga_pct": "Share of field-goal attempts that are dunks (0-1)",
    "dunks_made": "Dunks made (season total)",
    "layup_fga_pct": "Share of field-goal attempts that are layups (0-1)",
    "layups_made": "Layups made (season total)",
    "corner3_pct_of_3pa": "Share of 3-point attempts taken from the corners (0-1)",
    "corner3_fg_pct": "3-point percentage on corner 3s (0-1)",
    "heave_att": "Heave attempts (beyond half court, season total)",
    "heave_made": "Heaves made (season total)",
}

DIST_LABELS = {
    "2p": "all 2-point shots", "0_3ft": "0-3 ft", "3_10ft": "3-10 ft",
    "10_16ft": "10-16 ft", "16ft_3p": "16 ft to the 3-point line", "3p": "3-point shots",
}


def describe(col):
    if col in DESCRIPTIONS:
        return DESCRIPTIONS[col]
    for prefix, template in [
        ("fga_pct_", "Share of the player's field-goal attempts taken from {}"),
        ("fg_pct_", "Field goal percentage on shots from {}"),
        ("fg_ast_pct_", "Share of made field goals that were assisted: {}"),
    ]:
        if col.startswith(prefix) and col[len(prefix):] in DIST_LABELS:
            return template.format(DIST_LABELS[col[len(prefix):]])
    for suffix in ("_advanced", "_shooting", "_per_game"):
        if col.endswith(suffix) and col[:-len(suffix)] in DESCRIPTIONS:
            return DESCRIPTIONS[col[:-len(suffix)]] + f" (version from the {suffix[1:]} file)"
    return "See Basketball Reference glossary"


def build_dictionary(df):
    rows = []
    for col in df.columns:
        numeric = pd.api.types.is_numeric_dtype(df[col])
        rows.append({
            "column": col,
            "source": COLUMN_SOURCE.get(col, "derived"),
            "description": describe(col),
            "dtype": str(df[col].dtype),
            "missing_count": int(df[col].isna().sum()),
            "min": df[col].min() if numeric else "",
            "max": df[col].max() if numeric else "",
        })
    return pd.DataFrame(rows)


def finalize_and_export(df):
    front = [c for c in FRONT_COLUMNS if c in df.columns]
    rest = [c for c in df.columns if c not in front]
    df = df[front + rest]

    for col in INTEGER_COLUMNS:
        if col in df.columns:
            df[col] = df[col].round().astype("Int64")

    df = df.sort_values(["season_start_year", "player"]).reset_index(drop=True)

    df.to_csv(OUTPUT_MASTER, index=False)
    build_dictionary(df).to_csv(OUTPUT_DICTIONARY, index=False)

    # Outliers: add the 'qualified' flag so they are easy to filter, plus any
    # rows that were present in some files but not others.
    lookup = df.set_index(KEYS)
    for key, issue in MISSING_FROM_SOURCE:
        if key in lookup.index:
            OUTLIERS.append({
                "player_id": key[0], "player": lookup.loc[key, "player"],
                "season": key[1], "issue": issue, "values": "",
            })
    outliers = pd.DataFrame(
        OUTLIERS, columns=["player_id", "player", "season", "issue", "values"]
    )
    if len(outliers):
        outliers = outliers.merge(df[KEYS + ["qualified"]], on=KEYS, how="left")
    outliers.to_csv(OUTPUT_OUTLIERS, index=False)

    log(f"  wrote {OUTPUT_MASTER}: {df.shape[0]} rows x {df.shape[1]} columns")
    log(f"  wrote {OUTPUT_DICTIONARY}")
    log(f"  wrote {OUTPUT_OUTLIERS}: {len(outliers)} flagged rows")
    return df


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    log("STEP 1: Validate raw files")
    raw = {label: load_and_validate(label, path) for label, path in INPUT_FILES.items()}

    log("\nSTEP 2: Standardize column names, types and team codes")
    cleaned = {label: prepare_source(label, df) for label, df in raw.items()}

    log("\nSTEP 3: Merge on player_id + season")
    master = cleaned["per_game"].set_index(KEYS)
    for col in master.columns:
        COLUMN_SOURCE[col] = "per_game"
    log(f"  base: per_game, {len(master)} rows")
    master = merge_sources(master, cleaned["advanced"], "advanced")
    master = merge_sources(master, cleaned["shooting"], "shooting")
    master = master.reset_index()
    log(f"  merged table: {master.shape[0]} rows x {master.shape[1]} columns")

    log("\nSTEP 4: Missing values")
    check_missing(master)

    log("\nSTEP 5: Normalize categories (teams, positions, awards)")
    master = normalize_categories(master)

    log("\nSTEP 6: Small-sample flag")
    master = add_qualified_flag(master)

    log("\nSTEP 7: Season info")
    master = add_season_info(master)

    log("\nSTEP 8: Sanity checks")
    sanity_checks(master)

    log("\nSTEP 9: Export")
    finalize_and_export(master)

    log("\nFinished successfully!")
    Path(OUTPUT_REPORT).write_text("\n".join(REPORT_LINES), encoding="utf-8")
    print(f"(Full log saved to {OUTPUT_REPORT})")


if __name__ == "__main__":
    main()