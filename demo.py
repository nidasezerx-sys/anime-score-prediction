"""ENG345 term project - demo.
Predicts the MyAnimeList score of an anime with the final models and compares it with the real score.
Usage:  python demo.py anime.csv out/final_models.joblib "Death Note"
        python demo.py anime.csv out/final_models.joblib --random 5     (random anime from the test set)
"""
import sys, re
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split


def split_genres(s):  # needed to load the saved models
    return s.split(", ") if s else []


def to_minutes(s):
    if pd.isna(s):
        return np.nan
    h = re.search(r"(\d+)\s*hr", s); m = re.search(r"(\d+)\s*min", s); sec = re.search(r"(\d+)\s*sec", s)
    t = (int(h.group(1)) * 60 if h else 0) + (int(m.group(1)) if m else 0) + (int(sec.group(1)) / 60 if sec else 0)
    return t if t > 0 else np.nan


def prepare(csv):
    """Same cleaning and features as final_analysis.py."""
    df = pd.read_csv(csv, na_values=["Unknown"]).dropna(subset=["Score"]).copy()
    df["duration_min"] = df["Duration"].map(to_minutes)
    df["year"] = pd.to_numeric(df["Aired"].str.extract(r"(\d{4})")[0], errors="coerce")
    df["Episodes"] = pd.to_numeric(df["Episodes"], errors="coerce")
    df["studio"] = df["Studios"].str.split(", ").str[0]
    df["genres_txt"] = df["Genres"].fillna("")
    df["n_genres"] = df["Genres"].fillna("").map(lambda s: len(s.split(", ")) if s else 0)
    for c in ["Members", "Favorites", "Watching", "Completed", "On-Hold", "Dropped", "Plan to Watch"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df[f"log_{c}"] = np.log1p(df[c])
    df["drop_rate"] = df["Dropped"] / df["Members"].clip(lower=1)
    df["complete_rate"] = df["Completed"] / df["Members"].clip(lower=1)
    df["fav_rate"] = df["Favorites"] / df["Members"].clip(lower=1)
    df["log_Episodes"] = np.log1p(df["Episodes"])
    df["log_duration"] = np.log1p(df["duration_min"])
    return df


def main():
    csv, model_file = sys.argv[1], sys.argv[2]
    saved = joblib.load(model_file)
    models, cols = saved["models"], saved["feature_cols"]
    df = prepare(csv)
    X = df[cols]
    _, Xte = train_test_split(X, test_size=0.2, random_state=42)   # same split as in training
    test_ids = set(Xte.index)

    if sys.argv[3] == "--random":
        rows = df.loc[Xte.sample(int(sys.argv[4]) if len(sys.argv) > 4 else 5).index]
    else:
        q = sys.argv[3].lower()
        rows = df[df["Name"].str.lower().str.contains(q, regex=False) |
                  df["English name"].fillna("").str.lower().str.contains(q, regex=False)].head(5)
        if rows.empty:
            print("No anime found with that name."); return

    for idx, r in rows.iterrows():
        x = X.loc[[idx]]
        pa = models[("RF", "A")].predict(x)[0]
        pb = models[("GB", "B")].predict(x)[0]
        where = "test set (model never saw it)" if idx in test_ids else "training set"
        print(f"\n{r['Name']}  ({r['Type']}, {r['Aired']})")
        print(f"  Genres: {r['Genres']}   Studio: {r['Studios']}   Members: {int(r['Members']):,}")
        print(f"  Real score:                         {r['Score']:.2f}")
        print(f"  Predicted, set A (title only):      {pa:.2f}")
        print(f"  Predicted, set B (+ community):     {pb:.2f}")
        print(f"  Part of the {where}")


if __name__ == "__main__":
    main()
