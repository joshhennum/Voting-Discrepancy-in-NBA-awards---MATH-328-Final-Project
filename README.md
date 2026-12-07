# NBA MVP Voting Discrepancy Analysis

## MATH 328 Final Project

Joshua Hennum

## Project Goal

This project analyzes how well NBA player performance and team success predict MVP voting share. It does not attempt to prove who deserved an MVP award or prove voter bias. Instead, it identifies **statistical voting discrepancies**: player-seasons where actual MVP vote share was substantially higher or lower than the model predicted.

## Research Question

How well can player performance and team success predict NBA MVP vote share, and which player-seasons received more or less voting support than the selected-statistics model predicts?

## Data

Historical NBA data covers the 1976-77 through 2025-26 seasons.

Sources include Basketball Reference data for:

- MVP voting results
- Per-game player statistics
- Advanced player statistics
- Team records and winning percentage

The analysis dataset contains 769 MVP candidate-seasons across 50 NBA seasons. Each row represents a player who received MVP votes in a given season.

## Final Model

The selected model is a multivariate linear regression model using season-relative standardized predictors:

- Points per game
- Rebounds per game
- Assists per game
- True shooting percentage
- Win Shares
- Value Over Replacement Player (VORP)
- Team winning percentage
- PPG × team winning percentage interaction
- PPG squared term

The model uses least squares regression to estimate coefficients that minimize squared prediction error.

## Key Results

- In-sample R-squared: 0.654
- Adjusted R-squared: 0.650
- Leave-one-season-out validation R-squared: 0.633
- Actual MVP selected by the model: 36 of 50 seasons
- Final predictor-matrix rank: 9
- Condition number: 6.45

The validation result being close to the in-sample result suggests the model generalized reasonably well to seasons not used during training.

## Major Findings

The model explained a substantial portion of MVP vote-share variation, but it did not explain every voting outcome.

Examples of player-seasons that received more MVP vote share than predicted:

- Steve Nash, 2004-05
- Steve Nash, 2005-06
- Allen Iverson, 2000-01
- Derrick Rose, 2010-11

Examples of player-seasons that received less MVP vote share than predicted:

- Shaquille O'Neal, 1998-99
- Kevin Garnett, 2004-05
- Kareem Abdul-Jabbar, 1977-78

These results identify voting discrepancies rather than proving that voters were biased or that any player did not deserve an award.

## Repository Organization

```text
data/
  raw/history/          Historical Basketball Reference datasets
  processed/            Analysis-ready datasets and model outputs

src/                    Python scripts for data collection, model testing,
                        regression analysis, and validation

outputs/
  figures/              Generated visualizations
  reports/              Model summary reports

archive/
  ten_season_pipeline/  Earlier 10-season extraction and cleaning pipeline

RUN_INSTRUCTIONS.md     Instructions for running project scripts
requirements.txt        Required Python packages