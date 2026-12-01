# Reproducing the MVP Voting Analysis

This guide explains how to view or reproduce the NBA MVP voting analysis. All commands below are written for **Windows PowerShell** and should be run from the repository's top-level folder.

## 1. Clone and enter the repository

```powershell
git clone https://github.com/joshhennum/Voting-Bias-in-NBA-award---MATH-328-Final-Project.git
cd "Voting-Bias-in-NBA-award---MATH-328-Final-Project"
```

If the repository was downloaded as a ZIP file instead, extract it and open PowerShell in the extracted folder.

## 2. Create a Python environment and install packages

Python 3.11 or newer is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell prevents activation, run this once for the current terminal session and then run the activation command again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 3. View the included project files

The repository already contains the historical NBA data and generated results. No script has to be run merely to inspect the project.

| Location | Contents |
|---|---|
| `src/` | Python scripts for the baseline model, alternative models, and validation |
| `data/raw/history/` | Historical NBA player statistics, team records, and MVP voting data |
| `data/processed/` | Merged analysis data, coefficients, residuals, and model comparison outputs |
| `outputs/figures/` | Figures created by each analysis |
| `outputs/reports/` | Plain-text summaries of each model |
| `archive/ten_season_pipeline/` | Earlier ten-season data collection and cleaning pipeline |

The main final-model summary is located at:

```text
outputs/reports/ppg_squared_model/ppg_squared_mvp_analysis_summary.txt
```

The out-of-sample validation summary is located at:

```text
outputs/reports/ppg_squared_validation/ppg_squared_loo_validation_summary.txt
```

## 4. Run the final model first

The preferred final specification is the **PPG-squared/VORP interaction model**.

```powershell
python .\src\ppg_squared_mvp_voting_analysis.py
```

This recreates files in:

```text
data/processed/ppg_squared_model/
outputs/reports/ppg_squared_model/
outputs/figures/ppg_squared_model/
```

## 5. Run out-of-sample validation second

This performs leave-one-season-out validation: each NBA season is predicted by a model trained on the other 49 seasons.

```powershell
python .\src\ppg_squared_leave_one_season_out_validation.py
```

This recreates files in:

```text
data/processed/ppg_squared_validation/
outputs/reports/ppg_squared_validation/
outputs/figures/ppg_squared_validation/
```

## 6. Run alternative models (optional)

These scripts are independent comparisons. They can be run in any order after the raw historical data is present.

```powershell
python .\src\SR_mvp_voting_analysis.py
python .\src\availability_mvp_voting_analysis.py
python .\src\interaction_mvp_voting_analysis.py
python .\src\team_standing_mvp_voting_analysis.py
python .\src\vorp_interaction_mvp_model.py
python .\src\vorp_squared_mvp_voting_analysis.py
python .\src\per_replacement_mvp_model.py
python .\src\obpm_dbpm_mvp_model.py
python .\src\league_relative_mvp_model.py
```

Each script prints the folders where it saved its data, report, and figures.

## 7. Re-download historical data only if needed

The historical raw CSV files are already included. Re-run the scraper only if the raw history files are missing or need to be refreshed.

```powershell
python .\src\nba_history_scraper.py
```

Do not upload the `raw_html/` cache folder. It is a temporary cache of downloaded pages and is intentionally excluded by `.gitignore`.

## 8. Expected final result

The selected PPG-squared/VORP model achieved an in-sample R-squared of 0.654 and a leave-one-season-out validation R-squared of 0.633. In validation, it selected the actual MVP in 36 of 50 seasons.

The residual files should be interpreted as **voting discrepancies**: a positive residual means a player received more vote share than the model predicted, while a negative residual means the player received less. They do not by themselves establish voter bias.