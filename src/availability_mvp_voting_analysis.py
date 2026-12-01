"""
Availability-Adjusted, Season-Relative MVP Voting Analysis

This is a separate third model. It does not overwrite prior outputs.

It uses the season-relative MVP model and adds:
    - Games played
    - Minutes per game

Run:
    python .\src\availability_mvp_voting_analysis.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# -------------------------------------------------------------------
# PROJECT FOLDERS
# -------------------------------------------------------------------

SCRIPT_FOLDER = Path(__file__).resolve().parent

if SCRIPT_FOLDER.name == "src":
    PROJECT_ROOT = SCRIPT_FOLDER.parent
else:
    PROJECT_ROOT = SCRIPT_FOLDER

HISTORY_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "history"

# Separate folders for this third model only.
PROCESSED_DATA_DIR = (
    PROJECT_ROOT / "data" / "processed" / "availability_model"
)

REPORTS_DIR = (
    PROJECT_ROOT / "outputs" / "reports" / "availability_model"
)

FIGURE_FOLDER = (
    PROJECT_ROOT / "outputs" / "figures" / "availability_model"
)

for folder in [PROCESSED_DATA_DIR, REPORTS_DIR, FIGURE_FOLDER]:
    folder.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------------------------
# INPUT FILES
# -------------------------------------------------------------------

AWARDS_FILE = HISTORY_DATA_DIR / "nba_history_award_voting_1976_77_to_2025_26.csv"
PER_GAME_FILE = HISTORY_DATA_DIR / "nba_history_per_game_1976_77_to_2025_26.csv"
ADVANCED_FILE = HISTORY_DATA_DIR / "nba_history_advanced_1976_77_to_2025_26.csv"
TEAM_FILE = HISTORY_DATA_DIR / "nba_history_team_seasons_1976_77_to_2025_26.csv"


# -------------------------------------------------------------------
# OUTPUT FILES
# -------------------------------------------------------------------

OUTPUT_DATASET = (
    PROCESSED_DATA_DIR / "availability_mvp_analysis_dataset.csv"
)

OUTPUT_COEFFICIENTS = (
    PROCESSED_DATA_DIR / "availability_mvp_regression_coefficients.csv"
)

OUTPUT_RESIDUALS = (
    PROCESSED_DATA_DIR / "availability_mvp_voting_residuals.csv"
)

OUTPUT_WINNERS = (
    PROCESSED_DATA_DIR / "availability_mvp_actual_vs_predicted_winners.csv"
)

OUTPUT_SUMMARY = (
    REPORTS_DIR / "availability_mvp_analysis_summary.txt"
)


# -------------------------------------------------------------------
# FEATURES
# -------------------------------------------------------------------

# The first seven are from the season-relative model.
# The final two account for player availability.
RAW_FEATURES = [
    "ppg",
    "rpg",
    "apg",
    "ts_pct",
    "win_shares",
    "bpm",
    "team_win_pct",
    "games_played",
    "mpg",
]

# Every predictor is standardized relative to other MVP candidates
# from the same season.
SEASON_RELATIVE_FEATURES = [
    "ppg_season_z",
    "rpg_season_z",
    "apg_season_z",
    "ts_pct_season_z",
    "win_shares_season_z",
    "bpm_season_z",
    "team_win_pct_season_z",
    "games_played_season_z",
    "mpg_season_z",
]


def require_columns(df, required_columns, file_name):
    """Stops with a useful message if a dataset is missing needed columns."""
    missing = [column for column in required_columns if column not in df.columns]

    if missing:
        raise ValueError(
            f"\nMissing columns in {file_name}:\n{missing}\n\n"
            f"Available columns are:\n{list(df.columns)}"
        )


def add_season_relative_features(df, raw_features):
    """
    Creates z-scores within each season.

    Example:
    games_played_season_z = 1.0 means the player appeared in
    one standard deviation more games than the average MVP candidate
    that season.
    """
    df = df.copy()

    for feature in raw_features:
        season_mean = df.groupby("Season")[feature].transform("mean")

        season_std = df.groupby("Season")[feature].transform(
            lambda values: values.std(ddof=0)
        )

        new_column = f"{feature}_season_z"

        df[new_column] = (
            (df[feature] - season_mean) / season_std
        ).where(season_std != 0, 0)

    return df


def make_histogram(df):
    plt.figure(figsize=(8, 5))
    plt.hist(df["vote_share"], bins=20, edgecolor="black", color="steelblue")
    plt.title("Distribution of MVP Vote Share")
    plt.xlabel("MVP Vote Share")
    plt.ylabel("Number of MVP Candidates")
    plt.tight_layout()

    plt.savefig(
        FIGURE_FOLDER / "01_mvp_vote_share_histogram.png",
        dpi=300,
    )
    plt.close()


def make_scatterplots(df):
    plt.figure(figsize=(8, 5))

    plt.scatter(
        df["win_shares"],
        df["vote_share"],
        alpha=0.65,
        color="darkorange",
    )

    plt.title("MVP Vote Share vs. Win Shares")
    plt.xlabel("Win Shares")
    plt.ylabel("MVP Vote Share")
    plt.tight_layout()

    plt.savefig(
        FIGURE_FOLDER / "02_vote_share_vs_win_shares.png",
        dpi=300,
    )
    plt.close()

    plt.figure(figsize=(8, 5))

    plt.scatter(
        df["games_played"],
        df["vote_share"],
        alpha=0.65,
        color="seagreen",
    )

    plt.title("MVP Vote Share vs. Games Played")
    plt.xlabel("Games Played")
    plt.ylabel("MVP Vote Share")
    plt.tight_layout()

    plt.savefig(
        FIGURE_FOLDER / "03_vote_share_vs_games_played.png",
        dpi=300,
    )
    plt.close()


def make_prediction_plot(df):
    plt.figure(figsize=(7, 7))

    plt.scatter(
        df["predicted_vote_share"],
        df["vote_share"],
        alpha=0.65,
        color="purple",
    )

    minimum = min(
        df["predicted_vote_share"].min(),
        df["vote_share"].min(),
    )

    maximum = max(
        df["predicted_vote_share"].max(),
        df["vote_share"].max(),
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        color="black",
        linestyle="--",
        label="Perfect prediction",
    )

    plt.title(
        "Actual vs. Predicted MVP Vote Share\n"
        "Availability-Adjusted Model"
    )

    plt.xlabel("Predicted MVP Vote Share")
    plt.ylabel("Actual MVP Vote Share")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_FOLDER / "04_actual_vs_predicted_vote_share.png",
        dpi=300,
    )
    plt.close()


def make_pca_plot(df):
    plt.figure(figsize=(8, 6))

    scatter = plt.scatter(
        df["PC1"],
        df["PC2"],
        c=df["vote_share"],
        cmap="viridis",
        alpha=0.75,
    )

    plt.colorbar(scatter, label="MVP Vote Share")
    plt.title("PCA of Availability-Adjusted MVP Candidate Profiles")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.tight_layout()

    plt.savefig(
        FIGURE_FOLDER / "05_mvp_candidate_pca.png",
        dpi=300,
    )
    plt.close()


def main():
    print("Loading data...")

    awards = pd.read_csv(AWARDS_FILE)
    per_game = pd.read_csv(PER_GAME_FILE)
    advanced = pd.read_csv(ADVANCED_FILE)
    teams = pd.read_csv(TEAM_FILE)

    # ---------------------------------------------------------------
    # STEP 1: KEEP MVP VOTING RECORDS ONLY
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

    mvp["vote_share"] = pd.to_numeric(
        mvp["vote_share"],
        errors="coerce",
    )

    print(f"MVP voting rows before merging: {len(mvp)}")

    # ---------------------------------------------------------------
    # STEP 2: PLAYER PERFORMANCE AND AVAILABILITY VARIABLES
    # ---------------------------------------------------------------

    require_columns(
        per_game,
        ["Player_ID", "Season", "PTS", "TRB", "AST", "G", "MP"],
        PER_GAME_FILE,
    )

    per_game_small = per_game[
        ["Player_ID", "Season", "PTS", "TRB", "AST", "G", "MP"]
    ].copy()

    per_game_small = per_game_small.rename(
        columns={
            "PTS": "ppg",
            "TRB": "rpg",
            "AST": "apg",
            "G": "games_played",
            "MP": "mpg",
        }
    )

    require_columns(
        advanced,
        ["Player_ID", "Season", "TS%", "WS", "BPM"],
        ADVANCED_FILE,
    )

    advanced_small = advanced[
        ["Player_ID", "Season", "TS%", "WS", "BPM"]
    ].copy()

    advanced_small = advanced_small.rename(
        columns={
            "TS%": "ts_pct",
            "WS": "win_shares",
            "BPM": "bpm",
        }
    )

    require_columns(
        teams,
        ["Season", "Team_Abbr", "Win_Pct"],
        TEAM_FILE,
    )

    team_small = teams[
        ["Season", "Team_Abbr", "Win_Pct"]
    ].copy()

    team_small = team_small.rename(
        columns={
            "Team_Abbr": "award_team",
            "Win_Pct": "team_win_pct",
        }
    )

    # ---------------------------------------------------------------
    # STEP 3: MERGE DATASETS
    # ---------------------------------------------------------------

    mvp = mvp.merge(
        per_game_small,
        on=["Player_ID", "Season"],
        how="left",
    )

    mvp = mvp.merge(
        advanced_small,
        on=["Player_ID", "Season"],
        how="left",
    )

    mvp = mvp.merge(
        team_small,
        on=["Season", "award_team"],
        how="left",
    )

    numeric_columns = ["vote_share"] + RAW_FEATURES

    for column in numeric_columns:
        mvp[column] = pd.to_numeric(mvp[column], errors="coerce")

    analysis_df = mvp.dropna(subset=numeric_columns).copy()

    print(f"MVP rows after merging and cleaning: {len(analysis_df)}")

    if analysis_df.empty:
        raise ValueError(
            "No usable MVP rows remain after merging. "
            "Check the historical datasets."
        )

    # ---------------------------------------------------------------
    # STEP 4: CREATE SEASON-RELATIVE FEATURES
    # ---------------------------------------------------------------

    analysis_df = add_season_relative_features(
        analysis_df,
        RAW_FEATURES,
    )

    # ---------------------------------------------------------------
    # STEP 5: DESCRIPTIVE STATISTICS
    # ---------------------------------------------------------------

    descriptive_stats = analysis_df[
        ["vote_share"] + RAW_FEATURES
    ].describe()

    # ---------------------------------------------------------------
    # STEP 6: MATRIX ANALYSIS
    # ---------------------------------------------------------------

    X = analysis_df[SEASON_RELATIVE_FEATURES].to_numpy()

    matrix_rank = np.linalg.matrix_rank(X)
    condition_number = np.linalg.cond(X)

    # ---------------------------------------------------------------
    # STEP 7: MULTIVARIABLE LINEAR REGRESSION
    # ---------------------------------------------------------------

    X_with_intercept = np.column_stack([np.ones(len(X)), X])
    y = analysis_df["vote_share"].to_numpy()

    coefficients, _, _, _ = np.linalg.lstsq(
        X_with_intercept,
        y,
        rcond=None,
    )

    analysis_df["predicted_vote_share"] = X_with_intercept @ coefficients

    analysis_df["predicted_vote_share"] = analysis_df[
        "predicted_vote_share"
    ].clip(0, 1)

    analysis_df["voting_residual"] = (
        analysis_df["vote_share"]
        - analysis_df["predicted_vote_share"]
    )

    correlation = np.corrcoef(
        analysis_df["vote_share"],
        analysis_df["predicted_vote_share"],
    )[0, 1]

    r_squared = correlation ** 2

    coefficient_df = pd.DataFrame(
        {
            "feature": ["intercept"] + SEASON_RELATIVE_FEATURES,
            "coefficient": coefficients,
        }
    )

    coefficient_df.to_csv(OUTPUT_COEFFICIENTS, index=False)

    # ---------------------------------------------------------------
    # STEP 8: PCA USING SVD
    # ---------------------------------------------------------------

    _, singular_values, Vt = np.linalg.svd(
        X,
        full_matrices=False,
    )

    pca_scores = X @ Vt.T

    analysis_df["PC1"] = pca_scores[:, 0]
    analysis_df["PC2"] = pca_scores[:, 1]

    explained_variance = (singular_values ** 2) / np.sum(
        singular_values ** 2
    )

    # ---------------------------------------------------------------
    # STEP 9: VOTING-DISCREPANCY RESULTS
    # ---------------------------------------------------------------

    residual_columns = [
        "Season",
        "Player",
        "award_team",
        "vote_share",
        "predicted_vote_share",
        "voting_residual",
        "games_played",
        "mpg",
    ]

    residual_df = analysis_df[
        residual_columns
    ].sort_values("voting_residual", ascending=False)

    residual_df.to_csv(OUTPUT_RESIDUALS, index=False)

    actual_winners = analysis_df.loc[
        analysis_df.groupby("Season")["vote_share"].idxmax()
    ].copy()

    actual_winners = actual_winners[
        ["Season", "Player", "vote_share"]
    ].rename(
        columns={
            "Player": "actual_mvp_winner",
            "vote_share": "actual_winner_vote_share",
        }
    )

    predicted_winners = analysis_df.loc[
        analysis_df.groupby("Season")["predicted_vote_share"].idxmax()
    ].copy()

    predicted_winners = predicted_winners[
        ["Season", "Player", "predicted_vote_share"]
    ].rename(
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

    # Save the dataset after predicted values, residuals, PCA values,
    # and season-relative variables are added.
    analysis_df.to_csv(OUTPUT_DATASET, index=False)

    # ---------------------------------------------------------------
    # STEP 10: FIGURES
    # ---------------------------------------------------------------

    make_histogram(analysis_df)
    make_scatterplots(analysis_df)
    make_prediction_plot(analysis_df)
    make_pca_plot(analysis_df)

    # ---------------------------------------------------------------
    # STEP 11: WRITE SUMMARY
    # ---------------------------------------------------------------

    summary_lines = [
        "AVAILABILITY-ADJUSTED, SEASON-RELATIVE MVP ANALYSIS SUMMARY",
        "",
        (
            "This model uses the seven original MVP predictors plus "
            "games played and minutes per game. All predictors are "
            "standardized relative to MVP candidates in the same season."
        ),
        "",
        f"Number of MVP candidate-seasons analyzed: {len(analysis_df)}",
        f"Seasons analyzed: {analysis_df['Season'].nunique()}",
        f"Number of regression features: {len(SEASON_RELATIVE_FEATURES)}",
        "",
        "DESCRIPTIVE STATISTICS FOR RAW VARIABLES",
        descriptive_stats.to_string(),
        "",
        "MATRIX ANALYSIS",
        f"Matrix rank: {matrix_rank}",
        f"Condition number: {condition_number:.2f}",
        "",
        "REGRESSION RESULTS",
        f"R-squared: {r_squared:.3f}",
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