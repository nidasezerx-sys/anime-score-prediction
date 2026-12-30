# Predicting Anime Scores from Metadata

ENG345 Machine Learning for Engineers term project - Fatma Nida Sezer (230107007046)

Predicts the MyAnimeList score of an anime from its metadata with ridge regression and random forest, using two feature sets: title attributes only (set A) and title attributes plus community-activity counts (set B).

## Data
Anime Recommendation Database 2020 (Kaggle), file `anime.csv`:
https://www.kaggle.com/datasets/hernan4444/anime-recommendation-database-2020

## How to run
```
pip install pandas numpy scikit-learn scipy matplotlib
python anime_score_analysis.py anime.csv out
```
The script writes the figures (`fig1_explore.png`, `fig2_results.png`) and all numbers (`results.json`) to the `out` folder.
Note: the random forest cross-validation takes several minutes.

## Tools
pandas, scikit-learn, matplotlib
