"""
MVP Voting Analysis

Creates an MVP-only dataset by combining award voting, player statistics,
advanced statistics, and team performance.

Run:
    python .\src\mvp_voting_analysis.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# -------------------------------------------------------------------
# PROJECT FOLDERS
# -------------------------------------------------------------------
SCRIPT_FOLDER = Path(__file__).resolve().parent

# Works both before and after this file is moved into src/.
if SCRIPT_FOLDER.name == "src":
    PROJECT_ROOT = SCRIPT_FOLDER.parent
else:
    PROJECT_ROOT = SCRIPT_FOLDER

HISTORY_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "history"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
FIGURE_FOLDER = PROJECT_ROOT / "outputs" / "figures"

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
OUTPUT_DATASET = PROCESSED_DATA_DIR / "mvp_analysis_dataset.csv"
OUTPUT_COEFFICIENTS = PROCESSED_DATA_DIR / "mvp_regression_coefficients.csv"
OUTPUT_RESIDUALS = PROCESSED_DATA_DIR / "mvp_voting_residuals.csv"
OUTPUT_WINNERS = PROCESSED_DATA_DIR / "mvp_actual_vs_predicted_winners.csv"
OUTPUT_SUMMARY = REPORTS_DIR / "mvp_analysis_summary.txt"


# Regression predictors
FEATURES = [
    "ppg",
    "rpg",
    "apg",
    "ts_pct",
    "win_shares",
    "bpm",
    "team_win_pct",
]


def require_columns(df, required_columns, file_name):
    """Stops with a useful message if a dataset is missing needed columns."""
    missing = [column for column in required_columns if column not in df.columns]

    if missing:
        raise ValueError(
            f"\nMissing columns in {file_name}:\n{missing}\n\n"
            f"Available columns are:\n{list(df.columns)}"
        )


def standardize(data):
    """Standardizes data using z-scores."""
    means = data.mean()
    stds = data.std(ddof=0).replace(0, 1)

    standardized = (data - means) / stds

    return standardized, means, stds


def make_histogram(df):
    plt.figure(figsize=(8, 5))
    plt.hist(df["vote_share"], bins=20, edgecolor="black", color="steelblue")
    plt.title("Distribution of MVP Vote Share")
    plt.xlabel("MVP Vote Share")
    plt.ylabel("Number of MVP Candidates")
    plt.tight_layout()
    plt.savefig(FIGURE_FOLDER / "01_mvp_vote_share_histogram.png", dpi=300)
    plt.close()


def make_scatterplots(df):
    plt.figure(figsize=(8, 5))
    plt.scatter(df["win_shares"], df["vote_share"], alpha=0.65, color="darkorange")
    plt.title("MVP Vote Share vs. Win Shares")
    plt.xlabel("Win Shares")
    plt.ylabel("MVP Vote Share")
    plt.tight_layout()
    plt.savefig(FIGURE_FOLDER / "02_vote_share_vs_win_shares.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(df["team_win_pct"], df["vote_share"], alpha=0.65, color="seagreen")
    plt.title("MVP Vote Share vs. Team Winning Percentage")
    plt.xlabel("Team Winning Percentage")
    plt.ylabel("MVP Vote Share")
    plt.tight_layout()
    plt.savefig(FIGURE_FOLDER / "03_vote_share_vs_team_win_pct.png", dpi=300)
    plt.close()


def make_prediction_plot(df):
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

    plt.title("Actual vs. Predicted MVP Vote Share")
    plt.xlabel("Predicted MVP Vote Share")
    plt.ylabel("Actual MVP Vote Share")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_FOLDER / "04_actual_vs_predicted_vote_share.png", dpi=300)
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
    plt.title("PCA of MVP Candidate Statistical Profiles")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.tight_layout()
    plt.savefig(FIGURE_FOLDER / "05_mvp_candidate_pca.png", dpi=300)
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

    mvp["vote_share"] = pd.to_numeric(mvp["vote_share"], errors="coerce")

    print(f"MVP voting rows before merging: {len(mvp)}")

    # ---------------------------------------------------------------
    # STEP 2: PLAYER PERFORMANCE VARIABLES
    # ---------------------------------------------------------------
    require_columns(
        per_game,
        ["Player_ID", "Season", "PTS", "TRB", "AST"],
        PER_GAME_FILE,
    )

    per_game_small = per_game[
        ["Player_ID", "Season", "PTS", "TRB", "AST"]
    ].copy()

    per_game_small = per_game_small.rename(
        columns={
            "PTS": "ppg",
            "TRB": "rpg",
            "AST": "apg",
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

    numeric_columns = ["vote_share"] + FEATURES

    for column in numeric_columns:
        mvp[column] = pd.to_numeric(mvp[column], errors="coerce")

    analysis_df = mvp.dropna(subset=numeric_columns).copy()

    print(f"MVP rows after merging and cleaning: {len(analysis_df)}")

    analysis_df.to_csv(OUTPUT_DATASET, index=False)

    # ---------------------------------------------------------------
    # STEP 4: DESCRIPTIVE STATISTICS
    # ---------------------------------------------------------------
    descriptive_stats = analysis_df[
        ["vote_share"] + FEATURES
    ].describe()

    # ---------------------------------------------------------------
    # STEP 5: MATRIX ANALYSIS
    # ---------------------------------------------------------------
    X_raw = analysis_df[FEATURES].copy()
    X_standardized, _, _ = standardize(X_raw)
    X = X_standardized.to_numpy()

    matrix_rank = np.linalg.matrix_rank(X)
    condition_number = np.linalg.cond(X)

    # ---------------------------------------------------------------
    # STEP 6: MULTIVARIABLE LINEAR REGRESSION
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
            "feature": ["intercept"] + FEATURES,
            "coefficient": coefficients,
        }
    )

    coefficient_df.to_csv(OUTPUT_COEFFICIENTS, index=False)

    # ---------------------------------------------------------------
    # STEP 7: PCA USING SVD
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
    # STEP 8: VOTING-DISCREPANCY RESULTS
    # ---------------------------------------------------------------
    residual_columns = [
        "Season",
        "Player",
        "award_team",
        "vote_share",
        "predicted_vote_share",
        "voting_residual",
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

    # ---------------------------------------------------------------
    # STEP 9: FIGURES
    # ---------------------------------------------------------------
    make_histogram(analysis_df)
    make_scatterplots(analysis_df)
    make_prediction_plot(analysis_df)
    make_pca_plot(analysis_df)

    # ---------------------------------------------------------------
    # STEP 10: WRITE SUMMARY
    # ---------------------------------------------------------------
    summary_lines = [
        "MVP VOTING ANALYSIS SUMMARY",
        "",
        f"Number of MVP candidate-seasons analyzed: {len(analysis_df)}",
        f"Seasons analyzed: {analysis_df['Season'].nunique()}",
        f"Number of regression features: {len(FEATURES)}",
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
        "",
        "PCA RESULTS",
        f"PC1 explained variance: {explained_variance[0]:.2%}",
        f"PC2 explained variance: {explained_variance[1]:.2%}",
        "",
        "MODEL-AGREEMENT RESULTS",
        f"Seasons where the model selected the actual MVP: "
        f"{winner_comparison['same_winner'].sum()} "
        f"out of {len(winner_comparison)}",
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