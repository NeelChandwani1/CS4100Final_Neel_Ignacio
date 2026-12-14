# phase2/common.py
'''
Has the shared parts for the Phase 2 stuff:
- load the full dataset
- target is the same: at_risk = 1 if G3 < 10, else 0
- seed 42, 60/20/20 stratified train/validation/test split
- For RF and BG, feature matrix from Phase 1
- disc. version of the data for the Bayes operations
- wrap the Phase 1 models
- F1 and ROC-AUC
'''

from pathlib import Path
import numpy as np
import pandas as pd

from student_project import load_data, preprocess_data, train_gb_pipeline, RandomForest

REPO_ROOT = Path(__file__).resolve().parent.parent
FULL_DATA_PATH = REPO_ROOT / "datasets" / "student-mat.csv"
RESULTS_DIR = REPO_ROOT / "phase 2" / "results"
SEED = 42
TARGET = "at_risk"
GRADE_COLUMNS = ["G1", "G2", "G3"]

# same settings used in evaluate_models() from Phase 1
RF_SETTINGS = dict(n_estimators = 25, max_depth = None, max_features = 1 / 3)

# -------__
# Data
# ---------

def load_full():
    # full data file
    return load_data(FULL_DATA_PATH)

def target(df):
    return (df["G3"] < 10).astype(int).values

def phase1_features(df):
    '''
    Preprocess data from phase 1
    '''
    proc = preprocess_data(df)
    return proc.drop(columns = [TARGET]), proc[TARGET].values

def _age_bin(age):
    return str(age) if age < 19 else "19+"

def _absence_bin(a):
    if a == 0:
        return "0"
    if a <= 5:
        return "1-5"
    if a <= 10:
        return "6-10"
    return "11+"


AGE_ORDER = ["15", "16", "17", "18", "19+"]
ABSENCE_ORDER = ["0", "1-5", "6-10", "11+"]

def discrete_frame(df):
    '''
    ervery attribute as a set of discrete vals.
    Coded 0...k-1 plus at_risk. The grades are dropped.
    Age and absences need binning.
    '''
    df = df.copy()
    drop = [c for c in GRADE_COLUMNS + [TARGET] if c in df.columns]
    y = target(df)
    X = df.drop(columns = drop)
    X["age"] = X["age"].apply(_age_bin)
    X["absences"] = X["absences"].apply(_absence_bin)

    codes = pd.DataFrame(index = X.index)
    cards, values = {}, {}
    for c in X.columns:
        if c == "age":
            order = AGE_ORDER
        elif c == "absences":
            order = ABSENCE_ORDER
        else:
            order = sorted(X[c].unique().tolist())
        lookup = {v: i for i, v in enumerate(order)}
        codes[c] = X[c].map(lookup).astype(int)
        cards[c] = len(order)
        values[c] = order
    codes[TARGET] = y
    cards[TARGET] = 2
    values[TARGET] = [0, 1]
    return codes, cards, values

def stratified_split(y, fractions = (0.6, 0.2, 0.2), seed = SEED):
    """
    Split row indices into train / validation / test so each part keeps the
    same at-risk rate.
    Fixed seed.
    Returns three sorted arrays.
    """
    rng = np.random.RandomState(seed)
    y = np.asarray(y)
    parts = [[], [], []]
    for label in np.unique(y):
        idx = np.where(y == label)[0]
        idx = idx[rng.permutation(len(idx))]
        n = len(idx)
        n_test = int(round(fractions[2] * n))
        n_val = int(round(fractions[1] * n))
        parts[2].extend(idx[:n_test])
        parts[1].extend(idx[n_test:n_test + n_val])
        parts[0].extend(idx[n_test + n_val:])
    return tuple(np.sort(np.array(p)) for p in parts)

# ----------
# Models from Phase 1
# ----------
class Phase1RF:
    '''
    Phase 1 RandomForest
    probability = prop of trees voting 1
    '''
    def __init__(self, seed = SEED):
        self.model = RandomForest(random_state = seed, **RF_SETTINGS)

    def fit(self, X, y):
        self.model.fit(np.asarray(X, dtype=float), np.asarray(y))
        return self

    def predict_proba1(self, X):
        return self.model.predict_proba(np.asarray(X, dtype = float))[:, 1]
    
class Phase1GB:
    '''
    Preprocessor and GB pipeline.
    '''

    def fit(self, X, y):
        self.model = train_gb_pipeline(pd.DataFrame(X).reset_index(drop = True), pd.Series(y))
        return self

    def predict_proba1(self, X):
        return self.model.predict_proba(pd.DataFrame(X).reset_index(drop = True))[:, 1]


# -------
# Metrics
# -------

def f1(y_true, y_pred):
    '''
    F1 for the at risk class. 2PR / (P + R).
    Is 0 when there are no true positives.
    '''
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


def roc_auc(y_true, scores):
    '''
    ROC-AUC = probability that a randomly chosen at risk student gets a higher
    score than a randomly chosen non-at risk student. Tie is one half.
    '''
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype = float)
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def log_likelihood(y, p):
    '''
    sum_j log P(y_j) when model says P(at_risk = 1) = p
    '''
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype = float), 1e-6, 1 - 1e-6)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def report(name, y_true, p1, threshold = 0.5):
    '''
    F1 at threshold and ROC-AUC for a model.
    '''
    return {
        "model": name,
        "f1": round(f1(y_true, (np.asarray(p1) >= threshold).astype(int)), 4),
        "roc_auc": round(roc_auc(y_true, p1), 4),
    }


def save_json(name, obj):
    import json
    RESULTS_DIR.mkdir(parents = True, exist_ok = True)
    path = RESULTS_DIR / name
    with open(path, "w") as f:
        json.dump(obj, f, indent = 2, default = float)
    return path
