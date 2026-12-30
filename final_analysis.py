"""ENG345 term project - final analysis.
Predicting MyAnimeList scores from metadata (anime.csv, Anime Recommendation Database 2020).
Usage: python final_analysis.py anime.csv out
"""
import sys, re, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

CSV, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
R = {}

# ---------- 1. Load and clean ----------
raw = pd.read_csv(CSV, na_values=["Unknown"])
R["raw_shape"] = raw.shape
df = raw.dropna(subset=["Score"]).copy()
R["scored"] = len(df)

def to_minutes(s):
    if pd.isna(s):
        return np.nan
    h = re.search(r"(\d+)\s*hr", s); m = re.search(r"(\d+)\s*min", s); sec = re.search(r"(\d+)\s*sec", s)
    t = (int(h.group(1)) * 60 if h else 0) + (int(m.group(1)) if m else 0) + (int(sec.group(1)) / 60 if sec else 0)
    return t if t > 0 else np.nan

df["duration_min"] = df["Duration"].map(to_minutes)
df["year"] = pd.to_numeric(df["Aired"].str.extract(r"(\d{4})")[0], errors="coerce")
df["Episodes"] = pd.to_numeric(df["Episodes"], errors="coerce")
df["studio"] = df["Studios"].str.split(", ").str[0]
df["genres_txt"] = df["Genres"].fillna("")
df["n_genres"] = df["Genres"].fillna("").map(lambda s: len(s.split(", ")) if s else 0)
df["total_minutes"] = df["Episodes"] * df["duration_min"]
COMM = ["Members", "Favorites", "Watching", "Completed", "On-Hold", "Dropped", "Plan to Watch"]
for c in COMM:
    df[c] = pd.to_numeric(df[c], errors="coerce")
# ratios built from counts (scale-free community features)
df["drop_rate"] = df["Dropped"] / df["Members"].clip(lower=1)
df["complete_rate"] = df["Completed"] / df["Members"].clip(lower=1)
df["fav_rate"] = df["Favorites"] / df["Members"].clip(lower=1)
# number of score votes: used only to study noise, never as a feature
vote_cols = [f"Score-{i}" for i in range(1, 11)]
df["n_votes"] = df[vote_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)

# ---------- 2. Exploration ----------
R["score_desc"] = df["Score"].describe().round(3).to_dict()
R["skew"] = round(df["Score"].skew(), 3)
used = ["Type", "Source", "Rating", "Episodes", "duration_min", "year", "Genres", "Studios"] + COMM
R["missing_pct"] = (df[used].isna().mean() * 100).round(1).sort_values(ascending=False).to_dict()
R["dup_ids"] = int(df["MAL_ID"].duplicated().sum())
R["type_mean"] = df.groupby("Type")["Score"].agg(["mean", "size"]).round(2).sort_values("mean", ascending=False).reset_index().values.tolist()
R["source_mean"] = df.groupby("Source")["Score"].agg(["mean", "size"]).round(2).sort_values("mean", ascending=False).reset_index().values.tolist()
sp = {}
for c in ["Favorites", "Members", "Completed", "Plan to Watch", "Dropped", "Episodes", "duration_min", "year", "n_genres", "drop_rate", "fav_rate", "complete_rate"]:
    x = df[[c, "Score"]].dropna()
    sp[c] = round(spearmanr(x[c], x["Score"])[0], 3)
R["spearman"] = sp
gen = df["Genres"].dropna().str.split(", ").explode()
R["n_genres_distinct"] = int(gen.nunique())
R["n_studios_distinct"] = int(df["Studios"].dropna().str.split(", ").explode().nunique())
g = df[["Score", "Genres"]].dropna().assign(g=lambda d: d["Genres"].str.split(", ")).explode("g")
gm = g.groupby("g")["Score"].agg(["mean", "size"])
gm = gm[gm["size"] >= 100].sort_values("mean")
R["genre_low"] = gm.head(5).round(2).reset_index().values.tolist()
R["genre_high"] = gm.tail(5).round(2).reset_index().values.tolist()
R["members_desc"] = df["Members"].describe().round(0).to_dict()
R["year_range"] = [int(df["year"].min()), int(df["year"].max())]
R["votes_lt500"] = int((df["n_votes"] < 500).sum()); R["votes_min"] = int(df["n_votes"].min())

# Figure 1: exploration panel
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
ax[0].hist(df["Score"], bins=40, color="#3b6ea5")
ax[0].set_title("(a) Score distribution"); ax[0].set_xlabel("Score"); ax[0].set_ylabel("Titles")
tm = df.groupby("Type")["Score"].mean().sort_values()
ax[1].barh(tm.index, tm.values, color="#3b6ea5"); ax[1].set_xlim(5, 7.2)
ax[1].set_title("(b) Mean score by type"); ax[1].set_xlabel("Mean score")
ax[2].scatter(np.log10(df["Members"].clip(lower=1)), df["Score"], s=1, alpha=0.25, color="#3b6ea5")
ax[2].set_title(f"(c) Score vs members (Spearman {sp['Members']:.2f})")
ax[2].set_xlabel("log10(Members)"); ax[2].set_ylabel("Score")
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_explore.png", dpi=200); plt.close(fig)

# ---------- 3. Features ----------
TITLE_NUM = ["Episodes", "duration_min", "year", "n_genres"]
TITLE_CAT = ["Type", "Source", "Rating", "studio"]
COMM_NUM = [f"log_{c}" for c in COMM] + ["drop_rate", "complete_rate", "fav_rate"]
for c in COMM:
    df[f"log_{c}"] = np.log1p(df[c])
df["log_Episodes"] = np.log1p(df["Episodes"])
df["log_duration"] = np.log1p(df["duration_min"])
TITLE_NUM = ["log_Episodes", "log_duration", "year", "n_genres"]

def split_genres(s):
    return s.split(", ") if s else []

def make_pre(num_cols, genre="tfidf", dense=False):
    gvec = (TfidfVectorizer(tokenizer=split_genres, token_pattern=None, lowercase=False)
            if genre == "tfidf" else
            CountVectorizer(tokenizer=split_genres, token_pattern=None, lowercase=False, binary=True))
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=31))]), TITLE_CAT),
        ("gen", gvec, "genres_txt"),
    ], sparse_threshold=0 if dense else 0.3)

X = df[TITLE_NUM + TITLE_CAT + COMM_NUM + ["genres_txt"]]
y = df["Score"].values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
R["n_train"], R["n_test"] = len(Xtr), len(Xte)

def metrics(yt, yp):
    return dict(RMSE=round(float(np.sqrt(mean_squared_error(yt, yp))), 3),
                MAE=round(float(mean_absolute_error(yt, yp)), 3),
                R2=round(float(r2_score(yt, yp)), 3))

res = []
# naive baselines
res.append(("Mean score", "-", metrics(yte, np.full(len(yte), ytr.mean()))))
type_mean = pd.Series(ytr, index=Xtr.index).groupby(Xtr["Type"]).mean()
res.append(("Per-type mean", "-", metrics(yte, Xte["Type"].map(type_mean).fillna(ytr.mean()).values)))

kf = KFold(5, shuffle=True, random_state=42)
cv_rows = []
fitted = {}
sets = {"A": TITLE_NUM, "B": TITLE_NUM + COMM_NUM}
for sname, num in sets.items():
    # Ridge with alpha tuned by 5-fold CV
    pipe = Pipeline([("pre", make_pre(num)), ("m", Ridge())])
    gs = GridSearchCV(pipe, {"m__alpha": [0.1, 1, 10, 100]}, cv=kf, scoring="neg_root_mean_squared_error")
    gs.fit(Xtr, ytr)
    cv_rows.append(("Ridge", sname, gs.best_params_["m__alpha"], round(-gs.best_score_, 3)))
    res.append(("Ridge", sname, metrics(yte, gs.predict(Xte))))
    fitted[("Ridge", sname)] = gs.best_estimator_
    # Random forest, default-ish settings (tuning comes next)
    rf = Pipeline([("pre", make_pre(num)), ("m", RandomForestRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=42))])
    cvs = cross_val_score(rf, Xtr, ytr, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=1)
    cv_rows.append(("Random forest", sname, "-", round(-cvs.mean(), 3)))
    rf.fit(Xtr, ytr)
    res.append(("Random forest", sname, metrics(yte, rf.predict(Xte))))
    fitted[("RF", sname)] = rf
R["results"] = res
R["cv"] = cv_rows

# Preliminary experiment: genre encoding (multi-hot vs TF-IDF), Ridge set A, 5-fold CV RMSE
enc = {}
for genc in ["binary", "tfidf"]:
    p = Pipeline([("pre", make_pre(TITLE_NUM, genc)), ("m", Ridge(alpha=10))])
    enc[genc] = round(-cross_val_score(p, Xtr, ytr, cv=kf, scoring="neg_root_mean_squared_error").mean(), 3)
R["genre_enc"] = enc

# Preliminary experiment: noise from titles with few votes (RF set A, test RMSE split by votes)
votes_te = df.loc[Xte.index, "n_votes"].values
pA = fitted[("RF", "A")].predict(Xte); pB = fitted[("RF", "B")].predict(Xte)
lo = votes_te < 500
R["vote_split"] = dict(n_low=int(lo.sum()), n_high=int((~lo).sum()),
                       A_low=metrics(yte[lo], pA[lo])["RMSE"], A_high=metrics(yte[~lo], pA[~lo])["RMSE"],
                       B_low=metrics(yte[lo], pB[lo])["RMSE"], B_high=metrics(yte[~lo], pB[~lo])["RMSE"])

# Feature importance (RF, set B and set A)
def importances(model, num):
    pre = model.named_steps["pre"]
    names = list(pre.get_feature_names_out())
    imp = model.named_steps["m"].feature_importances_
    s = pd.Series(imp, index=[n.split("__", 1)[1] for n in names]).sort_values(ascending=False)
    return s
impA = importances(fitted[("RF", "A")], TITLE_NUM); impB = importances(fitted[("RF", "B")], TITLE_NUM + COMM_NUM)
R["impA"] = impA.head(10).round(3).to_dict(); R["impB"] = impB.head(10).round(3).to_dict()
R["n_features_A"] = len(impA); R["n_features_B"] = len(impB)

# Figure 2: results panel
fig, ax = plt.subplots(1, 3, figsize=(10, 2.9))
for a, p, t in [(ax[0], pA, "(a) RF, set A (title only)"), (ax[1], pB, "(b) RF, set B (+ community)")]:
    a.scatter(yte, p, s=2, alpha=0.3, color="#3b6ea5"); a.plot([2, 9.3], [2, 9.3], color="#c44e52", lw=1)
    a.set_xlim(2, 9.3); a.set_ylim(2, 9.3); a.set_xlabel("Actual score"); a.set_ylabel("Predicted score")
    m = metrics(yte, p); a.set_title(f"{t}\nRMSE {m['RMSE']}, R² {m['R2']}")
top = impB.head(10)[::-1]
ax[2].barh(top.index, top.values, color="#3b6ea5"); ax[2].set_title("(c) Top 10 RF importances, set B"); ax[2].set_xlabel("Impurity importance")
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_results.png", dpi=200); plt.close(fig)

# ---------- 4. Final stage: random forest tuning and gradient boosting ----------
import time
from sklearn.ensemble import HistGradientBoostingRegressor
final = []
tuned = {}
for sname, num in sets.items():
    t0 = time.time()
    rf = Pipeline([("pre", make_pre(num)), ("m", RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42))])
    gs = GridSearchCV(rf, {"m__max_features": [0.3, 0.6, 1.0], "m__min_samples_leaf": [1, 3]},
                      cv=kf, scoring="neg_root_mean_squared_error", n_jobs=1)
    gs.fit(Xtr, ytr)
    tuned[("RF", sname)] = gs.best_estimator_
    final.append(dict(model="Random forest (tuned)", set=sname, params=gs.best_params_, cv_rmse=round(-gs.best_score_, 3),
                      **metrics(yte, gs.predict(Xte)), sec=round(time.time() - t0)))
    print(final[-1], flush=True)

    t0 = time.time()
    hgb = Pipeline([("pre", make_pre(num, dense=True)),
                    ("m", HistGradientBoostingRegressor(max_iter=600, early_stopping=True, validation_fraction=0.1,
                                                        n_iter_no_change=30, random_state=42))])
    gs = GridSearchCV(hgb, {"m__learning_rate": [0.03, 0.1], "m__max_leaf_nodes": [15, 31], "m__l2_regularization": [0.0, 1.0]},
                      cv=kf, scoring="neg_root_mean_squared_error", n_jobs=1)
    gs.fit(Xtr, ytr)
    tuned[("GB", sname)] = gs.best_estimator_
    final.append(dict(model="Gradient boosting", set=sname, params=gs.best_params_, cv_rmse=round(-gs.best_score_, 3),
                      **metrics(yte, gs.predict(Xte)), sec=round(time.time() - t0)))
    print(final[-1], flush=True)
R["final"] = final

import joblib
joblib.dump({"models": tuned, "feature_cols": list(X.columns)}, f"{OUT}/final_models.joblib")

# Figure 3: test RMSE of every model, both feature sets
order = [("Mean score", None), ("Per-type mean", None), ("Ridge", "A"), ("Random forest", "A"),
         ("Random forest (tuned)", "A"), ("Gradient boosting", "A"),
         ("Ridge", "B"), ("Random forest", "B"), ("Random forest (tuned)", "B"), ("Gradient boosting", "B")]
allres = {(m, s): r["RMSE"] for m, s, r in res}
allres.update({(f["model"], f["set"]): f["RMSE"] for f in final})
labels, vals, cols = [], [], []
for m, s in order:
    v = allres[(m, "-")] if s is None else allres[(m, s)]
    labels.append(m if s is None else f"{m} [{s}]"); vals.append(v)
    cols.append("#9a9a9a" if s is None else ("#3b6ea5" if s == "A" else "#d0813b"))
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.barh(labels[::-1], vals[::-1], color=cols[::-1])
for i, v in enumerate(vals[::-1]):
    ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=7)
ax.set_xlabel("Test RMSE (lower is better)"); ax.set_title("All models on the test set (grey: baselines, blue: set A, orange: set B)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_all_models.png", dpi=200); plt.close(fig)

json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=str)
print(json.dumps(R, indent=1, default=str))
