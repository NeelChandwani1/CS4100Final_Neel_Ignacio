# phase2/stacking.py

'''
Stacking for 1 scope point

1. Split into training, validation, and test sets (60/20/20)
2. Train three base models of diff classes on the training set:
    - Randomg Forest
    - GB Pipeline
    - Naive Bayes
3. Augment each validation row w/ the base model preidctions and train meta model on validation set.
4. Score on test set.

Meta models implemented:
(1) weighted: ensemble might learn the weighted average of the base models.
    The weights are found by hill climbing (start at equal weights, move to better neighbor)
    Better = higher log likelihood of the validation labels. 
    After weights learned, base models retrained on the train and validation
    and combined with the weights for the test set.
(2) tree: the DecisionTree from Phase 1 on the validation rows original features,
    plus three predictions. 

Run: python -m phase2.stacking
'''

import itertools
import numpy as np
import pandas as pd

from student_project import DecisionTree
from phase2.common import (
    load_full, target, phase1_features, discrete_frame, stratified_split,
    Phase1RF, Phase1GB, report, save_json, log_likelihood, TARGET,
)

from phase2.naive_bayes import NaiveBayes

BASE_NAMES = ["rf", "gb", "nb"]
WEIGHT_STEP = 0.05
TREE_META_MAX_DEPTH = 3
N_SPLITS = 20

# ------
# Implemented meta models
# ------

def hill_climb_weights(P, y, step = WEIGHT_STEP):
    '''
    Hill climbing over weight vectors w
    Ulility of w = log-likelihood of y under P @ w.
    Neighbors of w: move step of weight from model i to model j.
    REturns (weights, history)
    '''
    k = P.shape[1]
    w = np.ones(k) / k
    current = log_likelihood(y, P @ w)
    history = [(w.round(4).tolist(), round(current, 4))]
    while True:
        best, best_w = current, None
        for i, j in itertools.permutations(range(k), 2):
            if w[i] >= step - 1e-9:
                n = w.copy()
                n[i] -= step
                n[j] += step
                score = log_likelihood(y, P @ n)
                # checks for better
                if score > best:
                    best, best_w = score, n
        # if no better neighbor, then stop.
        if best_w is None:
            return w, history
        w, current = best_w, best
        history.append((w.round(4).tolist(), round(current, 4)))

class ProbDecisionTree(DecisionTree):
    '''
    DecisionTree that stores each leaf fraction of at risk training rows
    Give a score for ROC-AUC
    '''
    def _build(self, X, y, depth):
        node = super()._build(X, y, depth)
        if node["leaf"]:
            node["p1"] = float(np.mean(np.asarray(y) == 1))
        return node

    def predict_proba1(self, X):
        X = np.asarray(X, dtype=float)
        out = []
        for row in X:
            node = self.tree
            while not node["leaf"]:
                node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
            out.append(node["p1"])
        return np.array(out)

# -----
# Ze stacking step
# ------
def fit_base_models(Xf, Xd, y, cards, seed):
    return {
        "rf": Phase1RF(seed=seed).fit(Xf, y),
        "gb": Phase1GB().fit(Xf, y),
        "nb": NaiveBayes(cards).fit(Xd, y),
    }

def base_predictions(models, Xf, Xd):
    '''
    One col per base model (rf, gb, nb): P(at_risk = 1)
    '''
    return np.column_stack([
        models["rf"].predict_proba1(Xf),
        models["gb"].predict_proba1(Xf),
        models["nb"].predict_proba1(Xd),
    ])

class StackedModel:
    def __init__(self, cards, meta = "weighted", seed = 42):
        if meta not in ("weighted", "tree"):
            raise ValueError("meta must be weighted or a tree")
        self.cards = cards
        self.meta = meta
        self.seed = seed
    
    def fit(self, Xf_tr, Xd_tr, y_tr, Xf_va, Xd_va, y_va):
        '''
        Xf has the one hot and scaled feats (RF, GB, tree meta)
        Xd has the discrete codes (naive bayes)
        '''
        on_train = fit_base_models(Xf_tr, Xd_tr, y_tr, self.cards, self.seed)
        P_va = base_predictions(on_train, Xf_va, Xd_va)

        if self.meta == "weighted":
            self.weights, self.history = hill_climb_weights(P_va, y_va)
            # Retrain the models on train + validation for the stack
            self.base = fit_base_models(
                pd.concat([Xf_tr, Xf_va]), pd.concat([Xd_tr, Xd_va]),
                np.concatenate([y_tr, y_va]), self.cards, self.seed)
        else:
            self.base = on_train
            meta_X = np.hstack([np.asarray(Xf_va, dtype = float), P_va])
            self.tree = ProbDecisionTree(max_depth = TREE_META_MAX_DEPTH)
            self.tree.fit(meta_X, y_va)
        return self
    
    def predict_proba1(self, Xf, Xd):
        P = base_predictions(self.base, Xf, Xd)
        if self.meta == "weighted":
            return P @ self.weights
        return self.tree.predict_proba1(np.hstack([np.asarray(Xf, dtype = float), P]))
    
# ------
# Experiment
# ------
def _data():
    df = load_full()
    y = target(df)
    Xf, _ = phase1_features(df)
    Xd_all, cards, _ = discrete_frame(df)
    return y, Xf, Xd_all.drop(columns=[TARGET]), cards

def evaluate_split(y, Xf, Xd, cards, seed):
    '''
    One split : both stacks and each base model trained on train + validation
    The realistic choice thats not stacking of picking the base model w/ best log-likelihood
    '''
    tr, va, te = stratified_split(y, seed=seed)
    trva = np.concatenate([tr, va])

    weighted = StackedModel(cards, "weighted", seed).fit(
        Xf.iloc[tr], Xd.iloc[tr], y[tr], Xf.iloc[va], Xd.iloc[va], y[va])
    tree = StackedModel(cards, "tree", seed).fit(
        Xf.iloc[tr], Xd.iloc[tr], y[tr], Xf.iloc[va], Xd.iloc[va], y[va])

    full = fit_base_models(Xf.iloc[trva], Xd.iloc[trva], y[trva], cards, seed)
    P_te = base_predictions(full, Xf.iloc[te], Xd.iloc[te])

    on_train = fit_base_models(Xf.iloc[tr], Xd.iloc[tr], y[tr], cards, seed)
    P_va = base_predictions(on_train, Xf.iloc[va], Xd.iloc[va])
    pick = int(np.argmax([log_likelihood(y[va], P_va[:, i]) for i in range(3)]))

    out = {"seed": seed, "weights_rf_gb_nb": weighted.weights.round(2).tolist(),
           "picked": BASE_NAMES[pick]}
    scores = {name: P_te[:, i] for i, name in enumerate(BASE_NAMES)}
    scores["pick_by_val"] = P_te[:, pick]
    scores["stack_weighted"] = weighted.predict_proba1(Xf.iloc[te], Xd.iloc[te])
    scores["stack_tree"] = tree.predict_proba1(Xf.iloc[te], Xd.iloc[te])
    for name, p in scores.items():
        r = report(name, y[te], p)
        out[f"{name}_f1"], out[f"{name}_auc"] = r["f1"], r["roc_auc"]
    return out, weighted

def run(n_splits = N_SPLITS, verbose = True):
    y, Xf, Xd, cards = _data()

    rows = []
    for seed in range(n_splits):
        row, model = evaluate_split(y, Xf, Xd, cards, seed)
        rows.append(row)
        if seed == 0:
            hill_climb_trace = model.history
    table = pd.DataFrame(rows)

    def wins(a, b):
        return int((table[a] > table[b]).sum())

    names = BASE_NAMES + ["pick_by_val", "stack_weighted", "stack_tree"]
    summary = {
        "n_splits": n_splits,
        "split": "stratified 60/20/20, seeds 0..n-1",
        "mean_f1": {n: round(float(table[f"{n}_f1"].mean()), 4) for n in names},
        "mean_auc": {n: round(float(table[f"{n}_auc"].mean()), 4) for n in names},
        "stack_weighted_auc_wins": {b: wins("stack_weighted_auc", f"{b}_auc") for b in BASE_NAMES + ["pick_by_val"]},
        "stack_weighted_f1_wins": {b: wins("stack_weighted_f1", f"{b}_f1") for b in BASE_NAMES + ["pick_by_val"]},
        "stack_tree_auc_wins": {b: wins("stack_tree_auc", f"{b}_auc") for b in BASE_NAMES + ["pick_by_val"]},
        "mean_weights_rf_gb_nb": np.mean(table["weights_rf_gb_nb"].tolist(), axis=0).round(3).tolist(),
    }
    save_json("stacking.json", {"summary": summary, "per_split": rows,
                                "hill_climb_trace_seed0": hill_climb_trace})

    if verbose:
        print(f"Stacking over {n_splits} stratified 60/20/20 splits, test sets of 79 students")
        print(pd.DataFrame({"mean F1": summary["mean_f1"], "mean ROC-AUC": summary["mean_auc"]}).to_string())
        print("\nweighted stack ROC-AUC beats:", summary["stack_weighted_auc_wins"], f"(out of {n_splits})")
        print("weighted stack F1 beats:     ", summary["stack_weighted_f1_wins"])
        print("tree stack ROC-AUC beats:    ", summary["stack_tree_auc_wins"])
        print("mean learned weights (rf, gb, nb):", summary["mean_weights_rf_gb_nb"])
    return summary

if __name__ == "__main__":
    run()