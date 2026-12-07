from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ppg_squared_validation"
    / "ppg_squared_loo_predictions.csv"
)

OUTPUT_FOLDER = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "ppg_squared_validation"
)

OUTPUT_FIGURE = OUTPUT_FOLDER / "03_loo_season_by_season_performance.png"

OUTPUT_CSV = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ppg_squared_validation"
    / "ppg_squared_loo_season_by_season_results.csv"
)


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Could not find:\n{INPUT_FILE}\n\n"
            "Run ppg_squared_leave_one_season_out_validation.py first."
        )

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(INPUT_FILE)

    required_columns = [
        "Season",
        "Player",
        "vote_share",
        "predicted_vote_share",
    ]

    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}\n\n"
            f"Available columns: {data.columns.tolist()}"
        )

    results = []

    for season, season_data in data.groupby("Season"):
        season_data = season_data.copy()

        actual = season_data["vote_share"].to_numpy()
        predicted = season_data["predicted_vote_share"].to_numpy()

        residual_sum_of_squares = np.sum((actual - predicted) ** 2)
        total_sum_of_squares = np.sum((actual - actual.mean()) ** 2)

        if total_sum_of_squares == 0:
            season_r_squared = np.nan
        else:
            season_r_squared = 1 - (
                residual_sum_of_squares / total_sum_of_squares
            )

        actual_winner = season_data.loc[
            season_data["vote_share"].idxmax()
        ]

        predicted_winner = season_data.loc[
            season_data["predicted_vote_share"].idxmax()
        ]

        season_data["predicted_rank"] = (
            season_data["predicted_vote_share"]
            .rank(ascending=False, method="min")
            .astype(int)
        )

        actual_winner_rank = int(
            season_data.loc[
                season_data["Player"] == actual_winner["Player"],
                "predicted_rank",
            ].iloc[0]
        )

        correct_winner = actual_winner["Player"] == predicted_winner["Player"]

        results.append(
            {
                "Season": season,
                "validation_r_squared": season_r_squared,
                "actual_mvp": actual_winner["Player"],
                "predicted_mvp": predicted_winner["Player"],
                "actual_mvp_predicted_rank": actual_winner_rank,
                "actual_mvp_vote_share": actual_winner["vote_share"],
                "actual_mvp_predicted_vote_share": actual_winner[
                    "predicted_vote_share"
                ],
                "correct_mvp_selected": correct_winner,
            }
        )

    results_df = pd.DataFrame(results).sort_values("Season").reset_index(drop=True)

    results_df.to_csv(OUTPUT_CSV, index=False)

    seasons = results_df["Season"].tolist()
    x_positions = np.arange(len(seasons))

    colors = np.where(
        results_df["correct_mvp_selected"],
        "#2E8B57",
        "#C0392B",
    )

    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(14, 9),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1]},
    )

    # Top panel: validation R-squared by season.
    axes[0].bar(
        x_positions,
        results_df["validation_r_squared"],
        color="#4472C4",
        width=0.8,
    )

    axes[0].axhline(
        y=0.633,
        color="#C0392B",
        linestyle="--",
        linewidth=2,
        label="Overall validation $R^2$ = 0.633",
    )

    axes[0].set_ylabel("Season Validation $R^2$")
    axes[0].set_title(
        "Leave-One-Season-Out MVP Model Performance by NBA Season",
        fontsize=15,
        pad=12,
    )
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    # Bottom panel: where the actual MVP ranked in the model.
    axes[1].scatter(
        x_positions,
        results_df["actual_mvp_predicted_rank"],
        c=colors,
        s=65,
        edgecolors="black",
        linewidths=0.4,
        zorder=3,
    )

    axes[1].axhline(
        y=1,
        color="#2E8B57",
        linestyle="--",
        linewidth=1.5,
    )

    axes[1].set_ylabel("Actual MVP's Rank in Model")
    axes[1].set_xlabel("NBA Season")
    axes[1].set_yticks(range(1, int(results_df["actual_mvp_predicted_rank"].max()) + 1))
    axes[1].invert_yaxis()
    axes[1].grid(axis="y", alpha=0.25)

    correct_legend = plt.Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        label="Model selected actual MVP",
        markerfacecolor="#2E8B57",
        markeredgecolor="black",
        markersize=8,
    )

    incorrect_legend = plt.Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        label="Model selected different player",
        markerfacecolor="#C0392B",
        markeredgecolor="black",
        markersize=8,
    )

    axes[1].legend(handles=[correct_legend, incorrect_legend], loc="upper right")

    tick_positions = list(range(0, len(seasons), 5))

    if tick_positions[-1] != len(seasons) - 1:
        tick_positions.append(len(seasons) - 1)

    axes[1].set_xticks(tick_positions)
    axes[1].set_xticklabels(
        [seasons[position] for position in tick_positions],
        rotation=45,
        ha="right",
    )

    fig.tight_layout()
    fig.savefig(OUTPUT_FIGURE, dpi=300, bbox_inches="tight")
    plt.close(fig)

    correct_count = results_df["correct_mvp_selected"].sum()

    print("Finished successfully.")
    print(f"Created figure: {OUTPUT_FIGURE}")
    print(f"Created season-by-season CSV: {OUTPUT_CSV}")
    print(f"Actual MVP selected correctly: {correct_count} out of {len(results_df)} seasons")


if __name__ == "__main__":
    main()