"""Resumable runner: 6 datasets x 25 outer folds (5x5 repeated stratified CV) x 9 reduction methods x 3 classifiers.
One result file per (dataset, method). Also runs the leakage experiment (selection on all data before CV)."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.base import clone
import dr_lib as D

OUT = os.path.join(D.HERE, "runs"); os.makedirs(OUT, exist_ok=True)
REPEATS, FOLDS = 5, 5

def run_method(name, X, y, method):
    path = os.path.join(OUT, f"{name}__{method}.json")
    if os.path.exists(path): return
    p = X.shape[1]; k = D.k_for(p)
    cv = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=0)
    rows, sel_sets = [], []
    for f, (tr, te) in enumerate(cv.split(X, y)):
        for clf in D.CLASSIFIERS:
            pipe = D.make_pipe(method, clf, k, seed=f, n_train=len(tr))
            t0 = time.process_time(); pipe.fit(X[tr], y[tr]); t_fit = time.process_time() - t0
            s = D.scores(pipe, X[te]); pred = pipe.predict(X[te])
            rows.append({"fold": f, "clf": clf, "auc": roc_auc_score(y[te], s), "bacc": balanced_accuracy_score(y[te], pred),
                         "n_dims": int(pipe[:-1].transform(X[te[:1]]).shape[1]),
                         "fit_s": t_fit})
            if clf == "LinSVM" and method in D.SELECTORS:
                sel_sets.append(D.selected_features(pipe, p))
    json.dump({"rows": rows, "selected": sel_sets, "k": k, "p": p, "n": len(y), "pos": int(y.sum())}, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    a = np.mean([r["auc"] for r in rows]); print(f"{name:10s} {method:7s} AUC={a:.3f} ({time.time():.0f})", flush=True)

def run_leakage(name, X, y, n_perm=5):
    """ANOVA top-k + linear SVM, (a) selection inside CV, (b) selection on all data before CV;
    on the true labels and on n_perm random label permutations (where the true AUC is 0.5)."""
    path = os.path.join(OUT, f"{name}__LEAKAGE.json")
    if os.path.exists(path): return
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
    from sklearn.preprocessing import StandardScaler
    k = D.k_for(X.shape[1]); res = []
    rng = np.random.default_rng(0)
    labelsets = [("true", y)] + [(f"perm{i}", rng.permutation(y)) for i in range(n_perm)]
    for lab, yy in labelsets:
        cv = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=0)
        # leaky: selection on all samples
        pre = Pipeline([("imp", SimpleImputer(strategy="median")), ("var", VarianceThreshold(0.0)), ("sc", StandardScaler()), ("sel", SelectKBest(f_classif, k=k))])
        Xl = pre.fit_transform(X, yy)
        for f, (tr, te) in enumerate(cv.split(X, yy)):
            proper = D.make_pipe("ANOVA", "LinSVM", k, f, len(tr)).fit(X[tr], yy[tr])
            leaky = D.CLASSIFIERS["LinSVM"](f).fit(Xl[tr], yy[tr])
            res.append({"labels": lab, "fold": f, "auc_proper": roc_auc_score(yy[te], proper.decision_function(X[te])),
                        "auc_leaky": roc_auc_score(yy[te], leaky.decision_function(Xl[te]))})
    json.dump(res, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    import pandas as pd; d = pd.DataFrame(res); print(name, "LEAKAGE", d.groupby(d.labels == "true")[["auc_proper", "auc_leaky"]].mean().round(3).to_dict(), flush=True)

if __name__ == "__main__":
    names = sys.argv[1:] or list(D.DATASETS)
    order = ["None", "ANOVA", "PCA", "L1", "RF-imp", "MI", "ICA", "KPCA", "BPSO"]
    for name in names:
        X, y = D.load(name); print(name, X.shape, "pos", int(y.sum()), flush=True)
        run_leakage(name, X, y)
        for m in order: run_method(name, X, y, m)
    print("ALL DONE", flush=True)
