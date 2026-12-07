from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Find the project folder from this script's location.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ppg_squared_model"
    / "ppg_squared_mvp_analysis_dataset.csv"
)

OUTPUT_FOLDER = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "ppg_squared_model"
)

OUTPUT_FILE = OUTPUT_FOLDER / "06_final_model_correlation_heatmap.png"

# Final-model response variable and predictors.
COLUMNS_TO_PLOT = [
    "vote_share",
    "ppg_season_z",
    "rpg_season_z",
    "apg_season_z",
    "ts_pct_season_z",
    "win_shares_season_z",
    "vorp_season_z",
    "team_win_pct_season_z",
    "ppg_x_team_win_pct",
    "ppg_season_z_squared",
]

# Cleaner labels for the figure.
DISPLAY_LABELS = [
    "Vote Share",
    "PPG (z)",
    "RPG (z)",
    "APG (z)",
    "TS% (z)",
    "Win Shares (z)",
    "VORP (z)",
    "Team Win% (z)",
    "PPG x Team Win%",
    "PPG Squared",
]


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Could not find:\n{INPUT_FILE}\n\n"
            "Run ppg_squared_mvp_voting_analysis.py first."
        )

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(INPUT_FILE)

    missing_columns = [column for column in COLUMNS_TO_PLOT if column not in data.columns]
    if missing_columns:
        raise ValueError(
            "The following expected columns were not found:\n"
            f"{missing_columns}\n\n"
            f"Columns available in the dataset:\n{data.columns.tolist()}"
        )

    correlation_matrix = data[COLUMNS_TO_PLOT].apply(
        pd.to_numeric, errors="coerce"
    ).corr()

    fig, ax = plt.subplots(figsize=(10, 8))

    image = ax.imshow(
        correlation_matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto",
    )

    ax.set_xticks(np.arange(len(DISPLAY_LABELS)))
    ax.set_yticks(np.arange(len(DISPLAY_LABELS)))
    ax.set_xticklabels(DISPLAY_LABELS, rotation=45, ha="right")
    ax.set_yticklabels(DISPLAY_LABELS)

    for row in range(len(DISPLAY_LABELS)):
        for column in range(len(DISPLAY_LABELS)):
            value = correlation_matrix.iloc[row, column]
            text_color = "white" if abs(value) >= 0.55 else "black"

            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=8,
            )

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Pearson Correlation")

    ax.set_title(
        "Correlation Heat Map: Final MVP Voting Model Variables",
        fontsize=14,
        pad=15,
    )

    fig.tight_layout()
    fig.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Finished successfully.")
    print(f"Created: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()