"""ENG345 term project - extra analysis of the final models.
Permutation importance on the test set and error analysis by type and score range.
Usage: python extra_analysis.py anime.csv out
"""
import sys, json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from demo import prepare, split_genres  # same cleaning as training (split_genres is needed to load the models)

CSV, OUT = sys.argv[1], sys.argv[2]
saved = joblib.load(f"{OUT}/final_models.joblib")
models, cols = saved["models"], saved["feature_cols"]
df = prepare(CSV)
X, y = df[cols], df["Score"].values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
E = {}

best = {"A": models[("RF", "A")], "B": models[("GB", "B")]}
pred = {s: m.predict(Xte) for s, m in best.items()}

# Permutation importance on the test set (one raw column at a time; genres_txt as one block)
used = {"A": ["log_Episodes", "log_duration", "year", "n_genres", "Type", "Source", "Rating", "studio", "genres_txt"]}
used["B"] = used["A"] + ["log_Members", "log_Favorites", "log_Watching", "log_Completed", "log_On-Hold",
                         "log_Dropped", "log_Plan to Watch", "drop_rate", "complete_rate", "fav_rate"]
perm = {}
for s in ["A", "B"]:
    r = permutation_importance(best[s], Xte, yte, n_repeats=5, random_state=42,
                               scoring="neg_root_mean_squared_error", n_jobs=1)
    imp = pd.Series(r.importances_mean, index=cols)[used[s]].sort_values(ascending=False)
    perm[s] = imp.round(4)
    print(s, imp.round(4).to_dict(), flush=True)
E["perm_A"] = perm["A"].to_dict(); E["perm_B"] = perm["B"].to_dict()

# Error by type
te = df.loc[Xte.index, ["Type", "Score"]].copy()
for s in ["A", "B"]:
    te[f"err_{s}"] = np.abs(pred[s] - yte)
bt = te.groupby("Type").agg(n=("Score", "size"), MAE_A=("err_A", "mean"), MAE_B=("err_B", "mean")).round(3)
E["by_type"] = bt.reset_index().values.tolist()
# Error by score range
te["range"] = pd.cut(te["Score"], [0, 5, 6, 7, 8, 10], labels=["<5", "5-6", "6-7", "7-8", ">8"])
br = te.groupby("range", observed=True).agg(n=("Score", "size"), MAE_A=("err_A", "mean"), MAE_B=("err_B", "mean"),
                                            bias_B=("Score", lambda v: 0)).round(3)
for s in ["A", "B"]:
    te[f"res_{s}"] = pred[s] - yte
br["bias_A"] = te.groupby("range", observed=True)["res_A"].mean().round(3)
br["bias_B"] = te.groupby("range", observed=True)["res_B"].mean().round(3)
E["by_range"] = br.reset_index().values.tolist()
print(bt, br, sep="\n")

# Largest errors of the best model
te["Name"] = df.loc[Xte.index, "Name"]; te["pred_B"] = pred["B"]
worst = te.assign(ae=np.abs(te["res_B"])).sort_values("ae", ascending=False).head(5)
E["worst_B"] = worst[["Name", "Type", "Score", "pred_B"]].round(2).values.tolist()
print(worst[["Name", "Type", "Score", "pred_B"]])

# Figures
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for a, s, c, t in [(ax[0], "A", "#3b6ea5", "(a) Set A, tuned random forest"), (ax[1], "B", "#d0813b", "(b) Set B, gradient boosting")]:
    p = perm[s].head(8)[::-1]
    names = [n.replace("log_", "").replace("genres_txt", "genres").replace("_", " ") for n in p.index]
    a.barh(names, p.values, color=c); a.set_title(t); a.set_xlabel("Increase in test RMSE when shuffled")
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_permutation.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 3.2))
xs = np.arange(len(br)); w = 0.38
ax.bar(xs - w / 2, br["MAE_A"], w, color="#3b6ea5", label="Set A (RF tuned)")
ax.bar(xs + w / 2, br["MAE_B"], w, color="#d0813b", label="Set B (GB)")
ax.set_xticks(xs); ax.set_xticklabels([f"{r}\n(n={n})" for r, n in zip(br.index, br["n"])])
ax.set_xlabel("Actual score range"); ax.set_ylabel("Mean absolute error"); ax.legend(frameon=False)
ax.set_title("Error by score range (test set)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_error_range.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(4.2, 3.8))
ax.scatter(yte, pred["B"], s=3, alpha=0.3, color="#d0813b"); ax.plot([2, 9.3], [2, 9.3], color="#444", lw=1)
ax.set_xlim(2, 9.3); ax.set_ylim(2, 9.3); ax.set_xlabel("Actual score"); ax.set_ylabel("Predicted score")
ax.set_title("Gradient boosting, set B (test)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_pred_vs_actual.png", dpi=200); plt.close(fig)

json.dump(E, open(f"{OUT}/extra_results.json", "w"), indent=1, default=str)
