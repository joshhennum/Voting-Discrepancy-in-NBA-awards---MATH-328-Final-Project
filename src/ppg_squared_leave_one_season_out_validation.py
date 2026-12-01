"""
Leave-One-Season-Out Validation for the PPG-Squared MVP Model

For each season:
    1. Train the regression on the other 49 seasons.
    2. Predict MVP vote share for the omitted season.
    3. Record whether the model selected the actual MVP.

This does not overwrite any existing model results.

Run:
    python .\src\ppg_squared_leave_one_season_out_validation.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# -------------------------------------------------------------------
# PROJECT FOLDERS
# -------------------------------------------------------------------

SCRIPT_FOLDER = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_FOLDER.parent if SCRIPT_FOLDER.name == "src" else SCRIPT_FOLDER

HISTORY_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "history"
PROCESSED_DATA_DIR = (
    PROJECT_ROOT / "data" / "processed" / "ppg_squared_validation"
)
REPORTS_DIR = (
    PROJECT_ROOT / "outputs" / "reports" / "ppg_squared_validation"
)
FIGURE_FOLDER = (
    PROJECT_ROOT / "outputs" / "figures" / "ppg_squared_validation"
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
    PROCESSED_DATA_DIR / "ppg_squared_validation_dataset.csv"
)

OUTPUT_PREDICTIONS = (
    PROCESSED_DATA_DIR / "ppg_squared_loo_predictions.csv"
)

OUTPUT_COEFFICIENTS = (
    PROCESSED_DATA_DIR / "ppg_squared_loo_coefficients_by_season.csv"
)

OUTPUT_FOLD_RESULTS = (
    PROCESSED_DATA_DIR / "ppg_squared_loo_fold_results.csv"
)

OUTPUT_WINNERS = (
    PROCESSED_DATA_DIR / "ppg_squared_loo_actual_vs_predicted_winners.csv"
)

OUTPUT_SUMMARY = (
    REPORTS_DIR / "ppg_squared_loo_validation_summary.txt"
)


# -------------------------------------------------------------------
# LEADING PPG-SQUARED/VORP MODEL FEATURES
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

SEASON_FEATURES = [
    "ppg_season_z",
    "rpg_season_z",
    "apg_season_z",
    "ts_pct_season_z",
    "win_shares_season_z",
    "vorp_season_z",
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
    """
    Standardizes each statistic against MVP candidates in the same season.

    No voting-share information is used when calculating z-scores.
    """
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


def calculate_r_squared(actual, predicted):
    """Calculate R-squared from residual and total sums of squares."""
    residual_sum_squares = np.sum((actual - predicted) ** 2)
    total_sum_squares = np.sum((actual - np.mean(actual)) ** 2)

    if total_sum_squares == 0:
        return np.nan

    return 1 - (residual_sum_squares / total_sum_squares)


def make_validation_figures(predictions_df):
    plt.figure(figsize=(7, 7))

    plt.scatter(
        predictions_df["predicted_vote_share"],
        predictions_df["vote_share"],
        alpha=0.65,
        color="purple",
    )

    minimum = min(
        predictions_df["predicted_vote_share"].min(),
        predictions_df["vote_share"].min(),
    )

    maximum = max(
        predictions_df["predicted_vote_share"].max(),
        predictions_df["vote_share"].max(),
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        color="black",
        linestyle="--",
        label="Perfect prediction",
    )

    plt.title(
        "Leave-One-Season-Out Validation\n"
        "Actual vs. Predicted MVP Vote Share"
    )

    plt.xlabel("Out-of-Sample Predicted MVP Vote Share")
    plt.ylabel("Actual MVP Vote Share")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_FOLDER / "01_loo_actual_vs_predicted_vote_share.png",
        dpi=300,
    )

    plt.close()

    plt.figure(figsize=(8, 5))

    plt.hist(
        predictions_df["validation_residual"],
        bins=25,
        edgecolor="black",
        color="steelblue",
    )

    plt.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    plt.title("Distribution of Leave-One-Season-Out Residuals")
    plt.xlabel("Actual Vote Share - Predicted Vote Share")
    plt.ylabel("Number of Candidate-Seasons")
    plt.tight_layout()

    plt.savefig(
        FIGURE_FOLDER / "02_loo_residual_histogram.png",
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

    mvp["vote_share"] = pd.to_numeric(
        mvp["vote_share"],
        errors="coerce",
    )

    print(f"MVP voting rows before merging: {len(mvp)}")

    # ---------------------------------------------------------------
    # PLAYER PERFORMANCE AND TEAM DATA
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
    # MERGE DATA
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
        raise ValueError("No usable MVP rows remain after merging.")

    # ---------------------------------------------------------------
    # CREATE THE SAME FEATURES AS THE LEADING PPG-SQUARED MODEL
    # ---------------------------------------------------------------

    analysis_df = add_season_z_scores(analysis_df, RAW_FEATURES)

    analysis_df["ppg_x_team_win_pct"] = (
        analysis_df["ppg_season_z"]
        * analysis_df["team_win_pct_season_z"]
    )

    analysis_df["ppg_season_z_squared"] = (
        analysis_df["ppg_season_z"] ** 2
    )

    analysis_df.to_csv(OUTPUT_DATASET, index=False)

    # ---------------------------------------------------------------
    # LEAVE-ONE-SEASON-OUT VALIDATION
    # ---------------------------------------------------------------

    seasons = sorted(analysis_df["Season"].unique())

    all_predictions = []
    all_coefficients = []
    fold_results = []
    winner_results = []

    print(f"\nRunning leave-one-season-out validation for {len(seasons)} seasons...\n")

    for season in seasons:
        training_df = analysis_df[
            analysis_df["Season"] != season
        ].copy()

        testing_df = analysis_df[
            analysis_df["Season"] == season
        ].copy()

        X_train = training_df[MODEL_FEATURES].to_numpy()
        y_train = training_df["vote_share"].to_numpy()

        X_test = testing_df[MODEL_FEATURES].to_numpy()
        y_test = testing_df["vote_share"].to_numpy()

        X_train_with_intercept = np.column_stack(
            [np.ones(len(X_train)), X_train]
        )

        X_test_with_intercept = np.column_stack(
            [np.ones(len(X_test)), X_test]
        )

        coefficients, _, _, _ = np.linalg.lstsq(
            X_train_with_intercept,
            y_train,
            rcond=None,
        )

        predictions = (
            X_test_with_intercept @ coefficients
        ).clip(0, 1)

        testing_df["predicted_vote_share"] = predictions

        testing_df["validation_residual"] = (
            testing_df["vote_share"]
            - testing_df["predicted_vote_share"]
        )

        all_predictions.append(testing_df)

        fold_r_squared = calculate_r_squared(
            y_test,
            predictions,
        )

        fold_condition_number = np.linalg.cond(X_train)

        actual_winner = testing_df.loc[
            testing_df["vote_share"].idxmax()
        ]

        predicted_winner = testing_df.loc[
            testing_df["predicted_vote_share"].idxmax()
        ]

        same_winner = (
            actual_winner["Player"]
            == predicted_winner["Player"]
        )

        fold_results.append(
            {
                "held_out_season": season,
                "training_rows": len(training_df),
                "testing_rows": len(testing_df),
                "fold_r_squared": fold_r_squared,
                "training_condition_number": fold_condition_number,
                "actual_mvp_winner": actual_winner["Player"],
                "predicted_mvp_winner": predicted_winner["Player"],
                "same_winner": same_winner,
            }
        )

        winner_results.append(
            {
                "Season": season,
                "actual_mvp_winner": actual_winner["Player"],
                "actual_winner_vote_share": actual_winner["vote_share"],
                "model_predicted_winner": predicted_winner["Player"],
                "model_winner_predicted_share": (
                    predicted_winner["predicted_vote_share"]
                ),
                "same_winner": same_winner,
            }
        )

        coefficient_row = {
            "held_out_season": season,
            "feature": "intercept",
            "coefficient": coefficients[0],
        }

        all_coefficients.append(coefficient_row)

        for feature, coefficient in zip(
            MODEL_FEATURES,
            coefficients[1:],
        ):
            all_coefficients.append(
                {
                    "held_out_season": season,
                    "feature": feature,
                    "coefficient": coefficient,
                }
            )

        print(
            f"Predicted {season}: "
            f"actual MVP = {actual_winner['Player']}, "
            f"model MVP = {predicted_winner['Player']}"
        )

    # ---------------------------------------------------------------
    # COMBINE OUT-OF-SAMPLE RESULTS
    # ---------------------------------------------------------------

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    fold_results_df = pd.DataFrame(fold_results)
    winners_df = pd.DataFrame(winner_results)
    coefficients_df = pd.DataFrame(all_coefficients)

    overall_validation_r_squared = calculate_r_squared(
        predictions_df["vote_share"].to_numpy(),
        predictions_df["predicted_vote_share"].to_numpy(),
    )

    validation_correlation = np.corrcoef(
        predictions_df["vote_share"],
        predictions_df["predicted_vote_share"],
    )[0, 1]

    validation_correlation_squared = validation_correlation ** 2

    correct_winner_count = winners_df["same_winner"].sum()

    mean_fold_r_squared = fold_results_df["fold_r_squared"].mean()
    median_fold_r_squared = fold_results_df["fold_r_squared"].median()
    mean_training_condition = fold_results_df[
        "training_condition_number"
    ].mean()

    predictions_df.to_csv(OUTPUT_PREDICTIONS, index=False)
    fold_results_df.to_csv(OUTPUT_FOLD_RESULTS, index=False)
    winners_df.to_csv(OUTPUT_WINNERS, index=False)
    coefficients_df.to_csv(OUTPUT_COEFFICIENTS, index=False)

    make_validation_figures(predictions_df)

    largest_positive_residuals = predictions_df.nlargest(
        10,
        "validation_residual",
    )[
        [
            "Season",
            "Player",
            "award_team",
            "vote_share",
            "predicted_vote_share",
            "validation_residual",
        ]
    ]

    largest_negative_residuals = predictions_df.nsmallest(
        10,
        "validation_residual",
    )[
        [
            "Season",
            "Player",
            "award_team",
            "vote_share",
            "predicted_vote_share",
            "validation_residual",
        ]
    ]

    summary_lines = [
        "PPG-SQUARED LEAVE-ONE-SEASON-OUT VALIDATION SUMMARY",
        "",
        (
            "For each NBA season, the PPG-squared/VORP model was trained "
            "using the other 49 seasons and then used to predict MVP voting "
            "share for the season that was omitted."
        ),
        "",
        f"Candidate-seasons evaluated out of sample: {len(predictions_df)}",
        f"Seasons evaluated: {len(seasons)}",
        f"Regression predictors: {len(MODEL_FEATURES)}",
        "",
        "OUT-OF-SAMPLE RESULTS",
        f"Overall validation R-squared: {overall_validation_r_squared:.3f}",
        (
            "Overall validation correlation squared: "
            f"{validation_correlation_squared:.3f}"
        ),
        (
            "Mean individual-season validation R-squared: "
            f"{mean_fold_r_squared:.3f}"
        ),
        (
            "Median individual-season validation R-squared: "
            f"{median_fold_r_squared:.3f}"
        ),
        (
            "Seasons where the model selected the actual MVP: "
            f"{correct_winner_count} out of {len(winners_df)}"
        ),
        (
            "Mean training-matrix condition number across folds: "
            f"{mean_training_condition:.2f}"
        ),
        "",
        "Largest positive validation residuals:",
        largest_positive_residuals.to_string(index=False),
        "",
        "Largest negative validation residuals:",
        largest_negative_residuals.to_string(index=False),
    ]

    OUTPUT_SUMMARY.write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    print("\nFinished successfully.")
    print(f"Created: {OUTPUT_DATASET}")
    print(f"Created: {OUTPUT_PREDICTIONS}")
    print(f"Created: {OUTPUT_COEFFICIENTS}")
    print(f"Created: {OUTPUT_FOLD_RESULTS}")
    print(f"Created: {OUTPUT_WINNERS}")
    print(f"Created: {OUTPUT_SUMMARY}")
    print(f"Created figures in: {FIGURE_FOLDER}")


if __name__ == "__main__":
    main()