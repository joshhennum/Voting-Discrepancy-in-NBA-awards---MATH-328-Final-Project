"""
League-Relative MVP Voting Analysis

This model retains VORP, the PPG-by-team-success interaction, and PPG squared.

The difference is standardization:
- Existing season-relative models compare a player to MVP candidates that year.
- This model compares a player to ALL NBA players that year.

Run:
    python .\src\league_relative_mvp_model.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# -------------------------------------------------------------------
# FOLDERS AND FILES
# -------------------------------------------------------------------

SCRIPT_FOLDER = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_FOLDER.parent if SCRIPT_FOLDER.name == "src" else SCRIPT_FOLDER

HISTORY_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "history"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "league_relative_model"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports" / "league_relative_model"
FIGURE_FOLDER = PROJECT_ROOT / "outputs" / "figures" / "league_relative_model"

for folder in [PROCESSED_DATA_DIR, REPORTS_DIR, FIGURE_FOLDER]:
    folder.mkdir(parents=True, exist_ok=True)

AWARDS_FILE = HISTORY_DATA_DIR / "nba_history_award_voting_1976_77_to_2025_26.csv"
PER_GAME_FILE = HISTORY_DATA_DIR / "nba_history_per_game_1976_77_to_2025_26.csv"
ADVANCED_FILE = HISTORY_DATA_DIR / "nba_history_advanced_1976_77_to_2025_26.csv"
TEAM_FILE = HISTORY_DATA_DIR / "nba_history_team_seasons_1976_77_to_2025_26.csv"

OUTPUT_DATASET = PROCESSED_DATA_DIR / "league_relative_mvp_analysis_dataset.csv"
OUTPUT_COEFFICIENTS = PROCESSED_DATA_DIR / "league_relative_mvp_regression_coefficients.csv"
OUTPUT_RESIDUALS = PROCESSED_DATA_DIR / "league_relative_mvp_voting_residuals.csv"
OUTPUT_WINNERS = PROCESSED_DATA_DIR / "league_relative_mvp_actual_vs_predicted_winners.csv"
OUTPUT_SUMMARY = REPORTS_DIR / "league_relative_mvp_analysis_summary.txt"


# -------------------------------------------------------------------
# FEATURES
# -------------------------------------------------------------------

RAW_FEATURES = [
    "ppg",
    "rpg",
    "apg",
    "ts_pct",
    "win_shares",
    "vorp",
    "team_win_pct",
]

PLAYER_FEATURES = [
    "ppg",
    "rpg",
    "apg",
    "ts_pct",
    "win_shares",
    "vorp",
]

LEAGUE_RELATIVE_FEATURES = [
    "ppg_league_z",
    "rpg_league_z",
    "apg_league_z",
    "ts_pct_league_z",
    "win_shares_league_z",
    "vorp_league_z",
    "team_win_pct_league_z",
]

MODEL_FEATURES = LEAGUE_RELATIVE_FEATURES + [
    "ppg_x_team_win_pct",
    "ppg_league_z_squared",
]


def require_columns(df, columns, file_name):
    missing = [column for column in columns if column not in df.columns]

    if missing:
        raise ValueError(
            f"\nMissing columns in {file_name}:\n{missing}\n\n"
            f"Available columns:\n{list(df.columns)}"
        )


def add_league_relative_z_scores(
    analysis_df,
    player_baseline,
    team_baseline,
):
    """
    Standardizes player statistics against all NBA players in that season
    and team winning percentage against all NBA teams in that season.
    """
    analysis_df = analysis_df.copy()

    player_means = player_baseline.groupby("Season")[
        PLAYER_FEATURES
    ].mean()

    player_stds = player_baseline.groupby("Season")[
        PLAYER_FEATURES
    ].std(ddof=0).replace(0, 1)

    for feature in PLAYER_FEATURES:
        mean_map = analysis_df["Season"].map(player_means[feature])
        std_map = analysis_df["Season"].map(player_stds[feature])

        analysis_df[f"{feature}_league_z"] = (
            (analysis_df[feature] - mean_map) / std_map
        )

    team_means = team_baseline.groupby("Season")[
        "team_win_pct"
    ].mean()

    team_stds = team_baseline.groupby("Season")[
        "team_win_pct"
    ].std(ddof=0).replace(0, 1)

    team_mean_map = analysis_df["Season"].map(team_means)
    team_std_map = analysis_df["Season"].map(team_stds)

    analysis_df["team_win_pct_league_z"] = (
        (analysis_df["team_win_pct"] - team_mean_map) / team_std_map
    )

    return analysis_df


def make_figures(df):
    plt.figure(figsize=(8, 5))
    plt.hist(df["vote_share"], bins=20, edgecolor="black", color="steelblue")
    plt.title("Distribution of MVP Vote Share")
    plt.xlabel("MVP Vote Share")
    plt.ylabel("Number of MVP Candidates")
    plt.tight_layout()
    plt.savefig(FIGURE_FOLDER / "01_mvp_vote_share_histogram.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(
        df["ppg_league_z"],
        df["vote_share"],
        alpha=0.65,
        color="darkorange",
    )
    plt.title("MVP Vote Share vs. League-Relative Scoring")
    plt.xlabel("PPG Z-Score Relative to All NBA Players")
    plt.ylabel("MVP Vote Share")
    plt.tight_layout()
    plt.savefig(
        FIGURE_FOLDER / "02_vote_share_vs_league_relative_ppg.png",
        dpi=300,
    )
    plt.close()

    plt.figure(figsize=(7, 7))
    plt.scatter(
        df["predicted_vote_share"],
        df["vote_share"],
        alpha=0.65,
        color="purple",
    )

    minimum = min(df["predicted_vote_share"].min(), df["vote_share"].min())
    maximum = max(df["predicted_vote_share"].max(), df["vote_share"].max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        color="black",
        linestyle="--",
        label="Perfect prediction",
    )

    plt.title("Actual vs. Predicted MVP Vote Share\nLeague-Relative Model")
    plt.xlabel("Predicted MVP Vote Share")
    plt.ylabel("Actual MVP Vote Share")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        FIGURE_FOLDER / "03_actual_vs_predicted_vote_share.png",
        dpi=300,
    )
    plt.close()

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        df["PC1"],
        df["PC2"],
        c=df["vote_share"],
        cmap="viridis",
        alpha=0.75,
    )

    plt.colorbar(scatter, label="MVP Vote Share")
    plt.title("PCA of MVP Candidate Profiles\nLeague-Relative Model")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.tight_layout()
    plt.savefig(FIGURE_FOLDER / "04_mvp_candidate_pca.png", dpi=300)
    plt.close()


def main():
    print("Loading data...")

    awards = pd.read_csv(AWARDS_FILE)
    per_game = pd.read_csv(PER_GAME_FILE)
    advanced = pd.read_csv(ADVANCED_FILE)
    teams = pd.read_csv(TEAM_FILE)

    # ---------------------------------------------------------------
    # MVP VOTING DATA
    # ---------------------------------------------------------------

    require_columns(
        awards,
        ["Season", "Award", "Player", "Player_ID", "Team", "Share"],
        AWARDS_FILE,
    )

    mvp = awards[
        awards["Award"].astype(str).str.lower() == "mvp"
    ].copy()

    mvp = mvp.rename(
        columns={
            "Team": "award_team",
            "Share": "vote_share",
        }
    )

    mvp["vote_share"] = pd.to_numeric(mvp["vote_share"], errors="coerce")

    print(f"MVP voting rows before merging: {len(mvp)}")

    # ---------------------------------------------------------------
    # PLAYER AND TEAM DATA
    # ---------------------------------------------------------------

    require_columns(
        per_game,
        ["Player_ID", "Season", "PTS", "TRB", "AST"],
        PER_GAME_FILE,
    )

    per_game_small = per_game[
        ["Player_ID", "Season", "PTS", "TRB", "AST"]
    ].rename(
        columns={
            "PTS": "ppg",
            "TRB": "rpg",
            "AST": "apg",
        }
    )

    require_columns(
        advanced,
        ["Player_ID", "Season", "TS%", "WS", "VORP"],
        ADVANCED_FILE,
    )

    advanced_small = advanced[
        ["Player_ID", "Season", "TS%", "WS", "VORP"]
    ].rename(
        columns={
            "TS%": "ts_pct",
            "WS": "win_shares",
            "VORP": "vorp",
        }
    )

    require_columns(
        teams,
        ["Season", "Team_Abbr", "Win_Pct"],
        TEAM_FILE,
    )

    team_small = teams[
        ["Season", "Team_Abbr", "Win_Pct"]
    ].rename(
        columns={
            "Team_Abbr": "award_team",
            "Win_Pct": "team_win_pct",
        }
    )

    # ---------------------------------------------------------------
    # MERGE MVP CANDIDATES WITH THEIR STATS
    # ---------------------------------------------------------------

    mvp = mvp.merge(per_game_small, on=["Player_ID", "Season"], how="left")
    mvp = mvp.merge(advanced_small, on=["Player_ID", "Season"], how="left")
    mvp = mvp.merge(team_small, on=["Season", "award_team"], how="left")

    numeric_columns = ["vote_share"] + RAW_FEATURES

    for column in numeric_columns:
        mvp[column] = pd.to_numeric(mvp[column], errors="coerce")

    analysis_df = mvp.dropna(subset=numeric_columns).copy()

    print(f"MVP rows after merging and cleaning: {len(analysis_df)}")

    if analysis_df.empty:
        raise ValueError("No usable MVP rows remain after merging.")

    # ---------------------------------------------------------------
    # BUILD LEAGUE-WIDE BASELINES
    # ---------------------------------------------------------------

    # These rows represent all NBA player-seasons, not only MVP candidates.
    player_baseline = per_game_small.merge(
        advanced_small,
        on=["Player_ID", "Season"],
        how="inner",
    )

    player_baseline = player_baseline.drop_duplicates(
        ["Player_ID", "Season"]
    ).copy()

    for column in PLAYER_FEATURES:
        player_baseline[column] = pd.to_numeric(
            player_baseline[column],
            errors="coerce",
        )

    player_baseline = player_baseline.dropna(
        subset=PLAYER_FEATURES
    )

    # Keep regular NBA team abbreviation rows for league win-percentage means.
    team_baseline = team_small.copy()

    team_baseline["team_win_pct"] = pd.to_numeric(
        team_baseline["team_win_pct"],
        errors="coerce",
    )

    team_baseline = team_baseline[
        team_baseline["award_team"].astype(str).str.len() == 3
    ].dropna(
        subset=["team_win_pct"]
    )

    # ---------------------------------------------------------------
    # LEAGUE-RELATIVE Z-SCORES, INTERACTION, AND POLYNOMIAL TERM
    # ---------------------------------------------------------------

    analysis_df = add_league_relative_z_scores(
        analysis_df,
        player_baseline,
        team_baseline,
    )

    analysis_df["ppg_x_team_win_pct"] = (
        analysis_df["ppg_league_z"]
        * analysis_df["team_win_pct_league_z"]
    )

    analysis_df["ppg_league_z_squared"] = (
        analysis_df["ppg_league_z"] ** 2
    )

    # ---------------------------------------------------------------
    # MATRIX ANALYSIS AND REGRESSION
    # ---------------------------------------------------------------

    X = analysis_df[MODEL_FEATURES].to_numpy()
    y = analysis_df["vote_share"].to_numpy()

    matrix_rank = np.linalg.matrix_rank(X)
    condition_number = np.linalg.cond(X)

    X_with_intercept = np.column_stack([np.ones(len(X)), X])

    coefficients, _, _, _ = np.linalg.lstsq(
        X_with_intercept,
        y,
        rcond=None,
    )

    analysis_df["predicted_vote_share"] = (
        X_with_intercept @ coefficients
    ).clip(0, 1)

    analysis_df["voting_residual"] = (
        analysis_df["vote_share"]
        - analysis_df["predicted_vote_share"]
    )

    correlation = np.corrcoef(
        analysis_df["vote_share"],
        analysis_df["predicted_vote_share"],
    )[0, 1]

    r_squared = correlation ** 2

    n_rows = len(analysis_df)
    n_predictors = len(MODEL_FEATURES)

    adjusted_r_squared = 1 - (
        (1 - r_squared)
        * (n_rows - 1)
        / (n_rows - n_predictors - 1)
    )

    coefficient_df = pd.DataFrame(
        {
            "feature": ["intercept"] + MODEL_FEATURES,
            "coefficient": coefficients,
        }
    )

    coefficient_df.to_csv(OUTPUT_COEFFICIENTS, index=False)

    # ---------------------------------------------------------------
    # PCA
    # ---------------------------------------------------------------

    _, singular_values, Vt = np.linalg.svd(X, full_matrices=False)
    pca_scores = X @ Vt.T

    analysis_df["PC1"] = pca_scores[:, 0]
    analysis_df["PC2"] = pca_scores[:, 1]

    explained_variance = (
        singular_values ** 2
    ) / np.sum(singular_values ** 2)

    # ---------------------------------------------------------------
    # RESIDUALS AND WINNERS
    # ---------------------------------------------------------------

    residual_df = analysis_df[
        [
            "Season",
            "Player",
            "award_team",
            "vote_share",
            "predicted_vote_share",
            "voting_residual",
            "ppg_league_z",
            "vorp_league_z",
        ]
    ].sort_values("voting_residual", ascending=False)

    residual_df.to_csv(OUTPUT_RESIDUALS, index=False)

    actual_winners = analysis_df.loc[
        analysis_df.groupby("Season")["vote_share"].idxmax()
    ][["Season", "Player", "vote_share"]].rename(
        columns={
            "Player": "actual_mvp_winner",
            "vote_share": "actual_winner_vote_share",
        }
    )

    predicted_winners = analysis_df.loc[
        analysis_df.groupby("Season")["predicted_vote_share"].idxmax()
    ][["Season", "Player", "predicted_vote_share"]].rename(
        columns={
            "Player": "model_predicted_winner",
            "predicted_vote_share": "model_winner_predicted_share",
        }
    )

    winner_comparison = actual_winners.merge(
        predicted_winners,
        on="Season",
        how="inner",
    )

    winner_comparison["same_winner"] = (
        winner_comparison["actual_mvp_winner"]
        == winner_comparison["model_predicted_winner"]
    )

    winner_comparison.to_csv(OUTPUT_WINNERS, index=False)
    analysis_df.to_csv(OUTPUT_DATASET, index=False)

    # ---------------------------------------------------------------
    # FIGURES AND SUMMARY
    # ---------------------------------------------------------------

    make_figures(analysis_df)

    descriptive_stats = analysis_df[
        ["vote_share"] + RAW_FEATURES
    ].describe()

    summary_lines = [
        "LEAGUE-RELATIVE MVP VOTING ANALYSIS SUMMARY",
        "",
        (
            "This model standardizes player statistics against all NBA players "
            "in the same season, rather than only against MVP candidates."
        ),
        "",
        f"Number of MVP candidate-seasons analyzed: {len(analysis_df)}",
        f"Seasons analyzed: {analysis_df['Season'].nunique()}",
        f"Number of regression features: {len(MODEL_FEATURES)}",
        "",
        "DESCRIPTIVE STATISTICS",
        descriptive_stats.to_string(),
        "",
        "MATRIX ANALYSIS",
        f"Matrix rank: {matrix_rank}",
        f"Condition number: {condition_number:.2f}",
        "",
        "REGRESSION RESULTS",
        f"R-squared: {r_squared:.3f}",
        f"Adjusted R-squared: {adjusted_r_squared:.3f}",
        "",
        "PCA RESULTS",
        f"PC1 explained variance: {explained_variance[0]:.2%}",
        f"PC2 explained variance: {explained_variance[1]:.2%}",
        "",
        "MODEL-AGREEMENT RESULTS",
        (
            "Seasons where the model selected the actual MVP: "
            f"{winner_comparison['same_winner'].sum()} "
            f"out of {len(winner_comparison)}"
        ),
        "",
        "Largest positive voting residuals:",
        residual_df.head(10).to_string(index=False),
        "",
        "Largest negative voting residuals:",
        residual_df.tail(10)
        .sort_values("voting_residual")
        .to_string(index=False),
    ]

    OUTPUT_SUMMARY.write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    print("\nFinished successfully.")
    print(f"Created: {OUTPUT_DATASET}")
    print(f"Created: {OUTPUT_COEFFICIENTS}")
    print(f"Created: {OUTPUT_RESIDUALS}")
    print(f"Created: {OUTPUT_WINNERS}")
    print(f"Created: {OUTPUT_SUMMARY}")
    print(f"Created figures in: {FIGURE_FOLDER}")


if __name__ == "__main__":
    main()