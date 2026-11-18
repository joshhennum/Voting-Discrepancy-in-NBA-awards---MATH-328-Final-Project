# NBA Award Voting Discrepancy Analysis

This project analyzes NBA award voting from the 1976-77 season through the 2025-26 season. The purpose is to examine whether player statistics, team success, position, and other measurable factors are related to award voting outcomes.

## Data Source

The data are collected from [Basketball Reference](https://www.basketball-reference.com/).

The project includes:

- Player per-game statistics
- Advanced player statistics
- Shooting statistics
- Team results, including wins, losses, ratings, and playoff appearance
- Award-voting data for MVP, Defensive Player of the Year, Rookie of the Year, Sixth Man of the Year, Most Improved Player, Clutch Player of the Year, All-NBA, All-Defense, and All-Rookie teams

## Project Files

- `nba_history_scraper.py` downloads historical NBA player, team, and award-voting data.
- `extract_basketball_data.py` downloads a smaller 10-season player-statistics dataset.
- `clean_nba_data.py` cleans and merges the 10-season dataset.
- `raw_html/` stores locally cached Basketball Reference webpages. This folder is ignored by Git.

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
