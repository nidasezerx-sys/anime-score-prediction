# Predicting Anime Scores from Metadata

ENG345 Machine Learning for Engineers term project - Fatma Nida Sezer (230107007046)

Predicts the MyAnimeList score of an anime from its metadata, using two feature sets: the anime's own attributes only (set A, 107 columns) and the same attributes plus community statistics (set B, 117 columns).

## Results (test set, 2,485 titles)

| Model | Set A RMSE | Set B RMSE |
|---|---|---|
| Ridge regression | 0.611 | 0.423 |
| Random forest (tuned) | **0.534** | 0.394 |
| Gradient boosting | 0.541 | **0.356** |

Baselines: mean score 0.891, mean score of the title's type 0.842.

## Data
Anime Recommendation Database 2020 (Kaggle), file `anime.csv` (not included here):
https://www.kaggle.com/datasets/hernan4444/anime-recommendation-database-2020

## Files
- `final_analysis.py`: cleaning, features, baselines, ridge, random forest and gradient boosting with 5-fold grid search; saves the models
- `extra_analysis.py`: permutation importance and error analysis
- `demo.py`: predicts the score of a title and compares it with the real score
- `make_slide_figs.py`: figures used in the presentation
- `figures/`, `results/`: presentation figures and all numbers
- `anime_score_analysis.py`: earlier version, used for the progress report

## How to run
```
pip install pandas numpy scikit-learn scipy matplotlib joblib
python final_analysis.py anime.csv out
python extra_analysis.py anime.csv out
python demo.py anime.csv out/final_models.joblib "Death Note"
python demo.py anime.csv out/final_models.joblib --random 5
```
`final_analysis.py` takes about half an hour or more, mostly for tuning the random forest. It creates `out/final_models.joblib`, which is too large for GitHub (about 350 MB), so run it before the demo.
