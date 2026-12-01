"""
OBPM/DBPM MVP Voting Analysis

This model uses the leading PPG-squared model but replaces VORP with:
    - Offensive Box Plus/Minus (OBPM)
    - Defensive Box Plus/Minus (DBPM)

Run:
    python .\src\obpm_dbpm_mvp_model.py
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
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "obpm_dbpm_model"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports" / "obpm_dbpm_model"
FIGURE_FOLDER = PROJECT_ROOT / "outputs" / "figures" / "obpm_dbpm_model"

for folder in [PROCESSED_DATA_DIR, REPORTS_DIR, FIGURE_FOLDER]:
    folder.mkdir(parents=True, exist_ok=True)

AWARDS_FILE = HISTORY_DATA_DIR / "nba_history_award_voting_1976_77_to_2025_26.csv"
PER_GAME_FILE = HISTORY_DATA_DIR / "nba_history_per_game_1976_77_to_2025_26.csv"
ADVANCED_FILE = HISTORY_DATA_DIR / "nba_history_advanced_1976_77_to_2025_26.csv"
TEAM_FILE = HISTORY_DATA_DIR / "nba_history_team_seasons_1976_77_to_2025_26.csv"

OUTPUT_DATASET = PROCESSED_DATA_DIR / "obpm_dbpm_mvp_analysis_dataset.csv"
OUTPUT_COEFFICIENTS = PROCESSED_DATA_DIR / "obpm_dbpm_mvp_regression_coefficients.csv"
OUTPUT_RESIDUALS = PROCESSED_DATA_DIR / "obpm_dbpm_mvp_voting_residuals.csv"
OUTPUT_WINNERS = PROCESSED_DATA_DIR / "obpm_dbpm_mvp_actual_vs_predicted_winners.csv"
OUTPUT_SUMMARY = REPORTS_DIR / "obpm_dbpm_mvp_analysis_summary.txt"


# VORP is intentionally removed and replaced by OBPM and DBPM.
RAW_FEATURES = [
    "ppg",
    "rpg",
    "apg",
    "ts_pct",
    "win_shares",
    "obpm",
    "dbpm",
    "team_win_pct",
]

SEASON_FEATURES = [
    "ppg_season_z",
    "rpg_season_z",
    "apg_season_z",
    "ts_pct_season_z",
    "win_shares_season_z",
    "obpm_season_z",
    "dbpm_season_z",
    "team_win_pct_season_z",
]

MODEL_FEATURES = SEASON_FEATURES + [
    "ppg_x_team_win_pct",
    "ppg_season_z_squared",
]


def require_columns(df, columns, file_name):
    missing = [column for column in columns if column not in df.columns]

    if missing:
        raise ValueError(
            f"\nMissing columns in {file_name}:\n{missing}\n\n"
            f"Available columns:\n{list(df.columns)}"
        )


def add_season_z_scores(df, features):
    df = df.copy()

    for feature in features:
        mean = df.groupby("Season")[feature].transform("mean")
        std = df.groupby("Season")[feature].transform(
            lambda values: values.std(ddof=0)
        )

        df[f"{feature}_season_z"] = (
            (df[feature] - mean) / std
        ).where(std != 0, 0)

    return df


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
        df["obpm"],
        df["dbpm"],
        c=df["vote_share"],
        cmap="viridis",
        alpha=0.70,
    )
    plt.colorbar(label="MVP Vote Share")
    plt.title("Offensive vs. Defensive Box Plus/Minus")
    plt.xlabel("OBPM")
    plt.ylabel("DBPM")
    plt.tight_layout()
    plt.savefig(FIGURE_FOLDER / "02_obpm_vs_dbpm.png", dpi=300)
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

    plt.title("Actual vs. Predicted MVP Vote Share\nOBPM/DBPM Model")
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
    plt.title("PCA of MVP Candidate Profiles\nOBPM/DBPM Model")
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
        ["Player_ID", "Season", "TS%", "WS", "OBPM", "DBPM"],
        ADVANCED_FILE,
    )

    advanced_small = advanced[
        ["Player_ID", "Season", "TS%", "WS", "OBPM", "DBPM"]
    ].rename(
        columns={
            "TS%": "ts_pct",
            "WS": "win_shares",
            "OBPM": "obpm",
            "DBPM": "dbpm",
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
    # MERGE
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
    # SEASON-RELATIVE FEATURES AND POLYNOMIAL TERMS
    # ---------------------------------------------------------------

    analysis_df = add_season_z_scores(analysis_df, RAW_FEATURES)

    analysis_df["ppg_x_team_win_pct"] = (
        analysis_df["ppg_season_z"]
        * analysis_df["team_win_pct_season_z"]
    )

    analysis_df["ppg_season_z_squared"] = (
        analysis_df["ppg_season_z"] ** 2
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
            "obpm",
            "dbpm",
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
        "OBPM/DBPM MVP VOTING ANALYSIS SUMMARY",
        "",
        (
            "This model replaces VORP with separate Offensive Box Plus/Minus "
            "and Defensive Box Plus/Minus predictors, while retaining "
            "Win Shares, the PPG-by-team-success interaction, and PPG squared."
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