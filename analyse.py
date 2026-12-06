"""Summaries, rank tests, stability and leakage tables for the dimensionality-reduction benchmark."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
import dr_lib as D

HERE = D.HERE; RUNS = os.path.join(HERE, "runs")
DS = list(D.DATASETS); M = D.METHODS; CL = list(D.CLASSIFIERS)

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o): run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj

def main():
    rows, stab, meta = [], [], {}
    for d in DS:
        for m in M:
            R = json.load(open(os.path.join(RUNS, f"{d}__{m}.json")))
            meta[d] = (R["n"], R["p"], R["pos"])
            for r in R["rows"]: rows.append({"dataset": d, "method": m, **r})
            if m in D.SELECTORS:
                stab.append({"dataset": d, "method": m, "stability": D.nogueira_stability(R["selected"], R["p"]),
                             "mean_k": np.mean([len(s) for s in R["selected"]])})
    F = pd.DataFrame(rows); F.to_csv(os.path.join(HERE, "fold_results.csv"), index=False)
    rng = np.random.default_rng(0)
    def ci(x):
        b = [rng.choice(x, len(x)).mean() for _ in range(2000)]; return np.percentile(b, [2.5, 97.5])
    S = F.groupby(["dataset", "clf", "method"]).agg(auc=("auc", "mean"), bacc=("bacc", "mean"), dims=("n_dims", "mean"), fit_s=("fit_s", "median")).reset_index()
    lo, hi = [], []
    for _, r in S.iterrows():
        a, b = ci(F[(F.dataset == r.dataset) & (F.clf == r.clf) & (F.method == r.method)].auc.values); lo.append(a); hi.append(b)
    S["auc_lo"], S["auc_hi"] = lo, hi
    S.to_csv(os.path.join(HERE, "summary.csv"), index=False)
    # ranks over 18 dataset x classifier blocks (rank 1 = best AUC)
    P = S.pivot_table(index=["dataset", "clf"], columns="method", values="auc")[M]
    ranks = P.rank(axis=1, ascending=False)
    fr = friedmanchisquare(*[P[m].values for m in M])
    tests = []
    for m in M[1:]:
        st = wilcoxon(P[m].values, P["None"].values, zero_method="wilcox")
        tests.append({"method": m, "mean_rank": ranks[m].mean(), "mean_auc": P[m].mean(), "delta_vs_none": (P[m] - P["None"]).mean(),
                      "wins": int((P[m] > P["None"]).sum()), "losses": int((P[m] < P["None"]).sum()), "p": st.pvalue})
    T = pd.DataFrame(tests); T["p_holm"] = holm(T.p.values)
    T = pd.concat([pd.DataFrame([{"method": "None", "mean_rank": ranks["None"].mean(), "mean_auc": P["None"].mean()}]), T])
    T.to_csv(os.path.join(HERE, "rank_tests.csv"), index=False)
    ST = pd.DataFrame(stab); ST.to_csv(os.path.join(HERE, "stability.csv"), index=False)
    # best per dataset (across classifiers), and per-dataset method x classifier AUC table
    W = S.pivot_table(index=["dataset", "method"], columns="clf", values="auc")[CL].reset_index(); W.to_csv(os.path.join(HERE, "auc_table.csv"), index=False)
    cost = F.groupby(["dataset", "method"]).fit_s.median().unstack()[M]; cost.to_csv(os.path.join(HERE, "fit_time.csv"))
    # leakage
    L = []
    for d in DS:
        R = pd.DataFrame(json.load(open(os.path.join(RUNS, f"{d}__LEAKAGE.json"))))
        t = R[R.labels == "true"]; pm = R[R.labels != "true"]
        L.append({"dataset": d, "true_proper": t.auc_proper.mean(), "true_leaky": t.auc_leaky.mean(),
                  "perm_proper": pm.auc_proper.mean(), "perm_leaky": pm.auc_leaky.mean(),
                  "perm_proper_sd": pm.groupby("labels").auc_proper.mean().std(), "perm_leaky_sd": pm.groupby("labels").auc_leaky.mean().std(),
                  "perm_leaky_min": pm.groupby("labels").auc_leaky.mean().min(), "perm_leaky_max": pm.groupby("labels").auc_leaky.mean().max()})
    L = pd.DataFrame(L); L.to_csv(os.path.join(HERE, "leakage.csv"), index=False)
    json.dump({d: {"n": int(v[0]), "p": int(v[1]), "pos": int(v[2])} for d, v in meta.items()}, open(os.path.join(HERE, "datasets.json"), "w"))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(W.round(3).to_string(index=False)); print("Friedman chi2=%.2f p=%.2e" % (fr.statistic, fr.pvalue))
    print(T.round(4).to_string(index=False)); print(ST.pivot(index="dataset", columns="method", values="stability").round(3).to_string())
    print(ST.pivot(index="dataset", columns="method", values="mean_k").round(1).to_string())
    print(cost.round(2).to_string()); print(L.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
