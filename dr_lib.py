"""Leakage-free comparison of dimensionality reduction methods on high-dimensional medical datasets.

Every reduction step is fitted inside the training part of each outer fold (sklearn Pipeline),
so no information from the test fold reaches feature selection or extraction."""
import os, time, json
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, VarianceThreshold
from sklearn.decomposition import PCA, FastICA, KernelPCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# OpenML ids; all binary
DATASETS = {
    "WDBC":       {"id": 1510,  "desc": "Breast cancer cytology (Wisconsin diagnostic)"},
    "Arrhythmia": {"id": 1017,  "desc": "ECG features, normal vs arrhythmia"},
    "Colon":      {"id": 45087, "desc": "Colon cancer gene expression"},
    "Leukemia":   {"id": 1104,  "desc": "ALL vs AML gene expression"},
    "Prostate":   {"id": 45099, "desc": "Prostate tumour vs normal gene expression"},
    "OVA_Breast": {"id": 1128,  "desc": "Breast vs other tumours gene expression"},
}

def load(name):
    p = os.path.join(DATA, name + ".npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True); return z["X"], z["y"]
    import urllib.request, io
    os.makedirs(DATA, exist_ok=True)
    did = DATASETS[name]["id"]
    meta = json.loads(urllib.request.urlopen(f"https://www.openml.org/api/v1/json/data/{did}", timeout=60).read())["data_set_description"]
    target = meta["default_target_attribute"]
    df = pd.read_parquet(io.BytesIO(urllib.request.urlopen(meta["parquet_url"], timeout=300).read()))
    for col in (meta.get("row_id_attribute"), meta.get("ignore_attribute")):
        if isinstance(col, str) and col in df: df = df.drop(columns=col)
    X = df.drop(columns=target).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y_raw = df[target].astype(str).to_numpy()
    classes, counts = np.unique(y_raw, return_counts=True)
    pos = classes[np.argmin(counts)]                       # minority class = positive
    y = (y_raw == pos).astype(int)
    np.savez_compressed(p, X=X, y=y, pos=pos); return X, y

# ------------------------------------------------------------------ BPSO selector
class BPSOSelector(BaseEstimator, TransformerMixin):
    """Binary particle swarm feature selection (sigmoid transfer), run on the M top-ANOVA features of the
    training fold. Fitness = 0.99 * inner-CV error of 5-NN (balanced accuracy) + 0.01 * share of features kept."""
    def __init__(self, pre=200, particles=20, iters=30, seed=0, alpha=0.99):
        self.pre, self.particles, self.iters, self.seed, self.alpha = pre, particles, iters, seed, alpha
    def _fit_err(self, X, y, mask):
        if mask.sum() == 0: return 1.0
        cv = StratifiedKFold(3, shuffle=True, random_state=self.seed)
        acc = cross_val_score(KNeighborsClassifier(5), X[:, mask], y, cv=cv, scoring="balanced_accuracy").mean()
        return self.alpha * (1 - acc) + (1 - self.alpha) * mask.mean()
    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        M = min(self.pre, X.shape[1])
        F, _ = f_classif(X, y); F = np.nan_to_num(F)
        self.pre_idx_ = np.argsort(-F)[:M]; Xp = X[:, self.pre_idx_]
        pos = rng.random((self.particles, M)) < 0.5; vel = rng.uniform(-1, 1, (self.particles, M))
        fit = np.array([self._fit_err(Xp, y, p) for p in pos])
        pbest, pfit = pos.copy(), fit.copy(); g = np.argmin(pfit); gbest, gfit = pbest[g].copy(), pfit[g]
        for t in range(self.iters):
            w = 0.9 - 0.5 * t / max(1, self.iters - 1)
            r1, r2 = rng.random((self.particles, M)), rng.random((self.particles, M))
            vel = np.clip(w * vel + 2 * r1 * (pbest.astype(float) - pos) + 2 * r2 * (gbest.astype(float) - pos), -6, 6)
            pos = rng.random((self.particles, M)) < 1 / (1 + np.exp(-vel))
            fit = np.array([self._fit_err(Xp, y, p) for p in pos])
            imp = fit < pfit; pbest[imp], pfit[imp] = pos[imp], fit[imp]
            g = np.argmin(pfit)
            if pfit[g] < gfit: gbest, gfit = pbest[g].copy(), pfit[g]
        if gbest.sum() == 0: gbest[0] = True
        self.support_idx_ = self.pre_idx_[gbest]; return self
    def transform(self, X): return X[:, self.support_idx_]

class TopKImportance(BaseEstimator, TransformerMixin):
    """Keep the k features with the largest importance from a fitted model (L1-logistic |coef| or RF impurity)."""
    def __init__(self, kind="l1", k=20, seed=0):
        self.kind, self.k, self.seed = kind, k, seed
    def fit(self, X, y):
        if self.kind == "l1":
            m = LogisticRegression(penalty="l1", solver="liblinear", C=0.1, max_iter=2000, class_weight="balanced").fit(X, y)
            imp = np.abs(m.coef_).ravel()
        else:
            m = RandomForestClassifier(300, n_jobs=1, random_state=self.seed, class_weight="balanced").fit(X, y)
            imp = m.feature_importances_
        self.support_idx_ = np.argsort(-imp)[:min(self.k, X.shape[1])]; return self
    def transform(self, X): return X[:, self.support_idx_]

def mi(X, y): return mutual_info_classif(X, y, random_state=0)

METHODS = ["None", "ANOVA", "MI", "L1", "RF-imp", "BPSO", "PCA", "ICA", "KPCA"]
SELECTORS = ["ANOVA", "MI", "L1", "RF-imp", "BPSO"]

def reducer(method, k, seed):
    if method == "None": return "passthrough"
    if method == "ANOVA": return SelectKBest(f_classif, k=k)
    if method == "MI": return SelectKBest(mi, k=k)
    if method == "L1": return TopKImportance("l1", k, seed)
    if method == "RF-imp": return TopKImportance("rf", k, seed)
    if method == "BPSO": return BPSOSelector(seed=seed)
    if method == "PCA": return PCA(k, random_state=seed)
    if method == "ICA": return FastICA(k, random_state=seed, max_iter=1000, whiten="unit-variance")
    if method == "KPCA": return KernelPCA(k, kernel="rbf", random_state=seed)
    raise ValueError(method)

CLASSIFIERS = {
    "LinSVM": lambda s: SVC(kernel="linear", C=1.0, probability=False, class_weight="balanced", random_state=s),
    "RBF-SVM": lambda s: SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=s),
    "RF": lambda s: RandomForestClassifier(300, n_jobs=1, random_state=s, class_weight="balanced"),
}

def make_pipe(method, clf, k, seed, n_train):
    kk = min(k, n_train - 1) if method in ("PCA", "ICA", "KPCA") else k
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("var", VarianceThreshold(0.0)),
                     ("sc", StandardScaler()), ("dr", reducer(method, kk, seed)), ("clf", CLASSIFIERS[clf](seed))])

def scores(pipe, X):
    clf = pipe
    if hasattr(clf, "decision_function"):
        try: return clf.decision_function(X)
        except Exception: pass
    return clf.predict_proba(X)[:, 1]

def k_for(p):
    return 10 if p <= 50 else 20

def selected_features(pipe, p):
    """Map the selected indices back to original feature ids (after VarianceThreshold)."""
    var_idx = np.where(pipe.named_steps["var"].get_support())[0]
    dr = pipe.named_steps["dr"]
    if hasattr(dr, "support_idx_"): idx = dr.support_idx_
    elif hasattr(dr, "get_support"): idx = np.where(dr.get_support())[0]
    else: return None
    return var_idx[idx].tolist()

def nogueira_stability(sets, p):
    """Stability of feature selection (Nogueira, Sechidis & Brown, JMLR 2018). sets: list of index lists."""
    Z = np.zeros((len(sets), p))
    for i, s in enumerate(sets): Z[i, s] = 1
    M = Z.shape[0]; kbar = Z.sum(1).mean()
    if kbar in (0, p): return np.nan
    pf = Z.mean(0); s2 = M / (M - 1) * pf * (1 - pf)
    return 1 - s2.mean() / ((kbar / p) * (1 - kbar / p))
