# phase2/bayes_net.py

'''
Learning Bayes net structure (5 pts to scope)
Model:
    P(x_1, ..., x_n) = prod_i P(x_i | parents(X_i))
Every table is discrete w/ a table for each setting of its parents.

Parameters: max-likelihood learning splits into one prob per CPT
    - Each CPT entry is the observed freq of var's value given parenst.

Search: hill climbing, starting from network w/ no links.
    - Neighbors: add or delete one link. Move to strictly best neighbor and stop when none.
No cycles: fixed var ordering given and node may only have parents earlier in ordering.

Score: max likelihood always prefers more links, so penalty subtracted:
    - score = log-likelihood - (number of free parameters / 2) * log N
A node with r values and parent configs Q has (r - 1) * Q free parameters, so
penalty grows exponentially w/ more parents.

At most 3 parents per node.

Evaluation:
- log-likelihood per student of the learned net vs a net with no links and vs
  naive bayes
- at_risk prediction (F1, ROC-AUC): P(at_risk | everything else) from the
  var's Markov blanket

Run: python -m phase2.bayes_net
'''

import numpy as np
import pandas as pd

from phase2.common import (
    load_full, target, discrete_frame, stratified_split, report, save_json,
    log_likelihood, TARGET,
)
from phase2.naive_bayes import NaiveBayes

ORDERING = [
    # demographics
    "school", "sex", "age", "address",
    # family
    "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "guardian", "famrel", "famsup",
    # school / behavior
    "reason", "traveltime", "studytime", "failures", "schoolsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic", "freetime", "goout",
    # health / alcohol
    "Dalc", "Walc", "health",
    # absences then the target
    "absences", TARGET,
]
MAX_PARENTS = 3
N_SPLITS = 20

class BayesNet:
    def __init__(self, cards, ordering = ORDERING, max_parents = MAX_PARENTS):
        self.cards = cards
        self.ordering = list(ordering)
        self.index = {v: i for i, v in enumerate(self.ordering)}
        self.max_parents = max_parents
        self.parents = {v: [] for v in self.ordering}
        self.cpts = {}
        self._cache = {}
    
    # parameters
    def _config_index(self, data, parents):
        '''
        Numbering each combo of parents.
        '''
        idx = np.zeros(len(data), dtype=int)
        for p in parents:
            idx = idx * self.cards[p] + data[p].values
        q = 1
        for p in parents:
            q *= self.cards[p]
        return idx, q
    def _counts(self, data, node, parents):
        cfg, q = self._config_index(data, parents)
        r = self.cards[node]
        joint = cfg * r + data[node].values
        return np.bincount(joint, minlength=q * r).reshape(q, r).astype(float)
    
    @staticmethod
    def _cpt_from_counts(counts):
        '''
        The observed freq's, with every count starting at 1.
        '''
        smoothed = counts + 1.0
        return smoothed / smoothed.sum(axis = 1, keepdims = True)
    
    def family_score(self, data, node, parents):
        '''
        log-likelihood of node given parents, minus MDL penalty
        '''
        key = (node, tuple(parents))
        if key not in self._cache:
            counts = self._counts(data, node, parents)
            cpt = self._cpt_from_counts(counts)
            loglik = float((counts * np.log(cpt)).sum())
            n_params = (self.cards[node] - 1) * counts.shape[0]
            penalty = 0.5 * n_params * np.log(len(data))
            self._cache[key] = (loglik - penalty, loglik, n_params)
        return self._cache[key]
    
    def fit_parameters(self, data):
        self.cpts = {v: self._cpt_from_counts(self._counts(data, v, self.parents[v]))
                     for v in self.ordering}
        return self
    
    # hill climbing
    def _neighbors(self):
        '''
        Every struct is one link away
        '''
        for v in self.ordering:
            ps = self.parents[v]
            for p in ps:
                yield v, [q for q in ps if q != p], f"delete {p} -> {v}"
            if len(ps) < self.max_parents:
                for p in self.ordering[: self.index[v]]:
                    if p not in ps:
                        new = sorted(ps + [p], key=self.index.get)
                        yield v, new, f"add {p} -> {v}"
    
    def learn_structure(self, data):
        self._cache = {}
        self.parents = {v: [] for v in self.ordering}
        self.history = [("start: no links", self.total_score(data))]
        while True:
            best_gain, best_move = 0.0, None
            for v, new_parents, label in self._neighbors():
                gain = (self.family_score(data, v, new_parents)[0]
                        - self.family_score(data, v, self.parents[v])[0])
                if gain > best_gain + 1e-9:
                    best_gain, best_move = gain, (v, new_parents, label)
            if best_move is None:
                break
            v, new_parents, label = best_move
            self.parents[v] = new_parents
            self.history.append((label, self.total_score(data)))
        return self.fit_parameters(data)
    
    def total_score(self, data):
        return float(sum(self.family_score(data, v, self.parents[v])[0] for v in self.ordering))

    def n_parameters(self):
        return int(sum(self.family_score_params(v) for v in self.ordering))

    def family_score_params(self, v):
        q = 1
        for p in self.parents[v]:
            q *= self.cards[p]
        return (self.cards[v] - 1) * q

    def edges(self):
        return [(p, v) for v in self.ordering for p in self.parents[v]]
    
    def row_log_likelihood(self, data):
        total = np.zeros(len(data))
        for v in self.ordering:
            cfg, _ = self._config_index(data, self.parents[v])
            total += np.log(self.cpts[v][cfg, data[v].values])
        return total

    def predict_proba1(self, data, node=TARGET):
        children = [c for c in self.ordering if node in self.parents[c]]
        logp = np.zeros((len(data), 2))
        for value in (0, 1):
            d = data.copy()
            d[node] = value
            for v in [node] + children:
                cfg, _ = self._config_index(d, self.parents[v])
                logp[:, value] += np.log(self.cpts[v][cfg, d[v].values])
        logp -= logp.max(axis=1, keepdims=True)
        p = np.exp(logp)
        return p[:, 1] / p.sum(axis=1)
    
def empty_net(cards):
    return BayesNet(cards)


def evaluate_split(codes, cards, seed):
    y = codes[TARGET].values
    tr, va, te = stratified_split(y, seed=seed)
    learn = codes.iloc[np.concatenate([tr, va])]
    test = codes.iloc[te]

    learned = BayesNet(cards).learn_structure(learn)
    empty = empty_net(cards).fit_parameters(learn)
    attrs = [c for c in codes.columns if c != TARGET]
    nb = NaiveBayes(cards).fit(learn[attrs], learn[TARGET].values)

    n = len(test)
    out = {
        "seed": seed,
        "n_edges": len(learned.edges()),
        "n_params_learned": learned.n_parameters(),
        "test_ll_per_student_learned": float(learned.row_log_likelihood(test).sum() / n),
        "test_ll_per_student_empty": float(empty.row_log_likelihood(test).sum() / n),
        "test_ll_per_student_naive_bayes": nb.log_likelihood(test[attrs], test[TARGET].values) / n,
    }
    y_test = test[TARGET].values
    base_rate = np.full(n, learn[TARGET].mean())
    for name, p in (("bn", learned.predict_proba1(test)), ("nb", nb.predict_proba1(test[attrs])),
                    ("base_rate", base_rate)):
        r = report(name, y_test, p)
        out[f"{name}_f1"], out[f"{name}_auc"] = r["f1"], r["roc_auc"]
        out[f"{name}_label_ll"] = log_likelihood(y_test, p) / n
    return out, learned

def run(n_splits=N_SPLITS, verbose=True):
    codes, cards, _ = discrete_frame(load_full())
    rows, nets = [], []
    for seed in range(n_splits):
        row, net = evaluate_split(codes, cards, seed)
        rows.append(row)
        nets.append(net)
    table = pd.DataFrame(rows)

    edge_counts = {}
    for net in nets:
        for p, v in net.edges():
            edge_counts[f"{p} -> {v}"] = edge_counts.get(f"{p} -> {v}", 0) + 1
    edge_counts = dict(sorted(edge_counts.items(), key=lambda kv: -kv[1]))

    first = nets[0]
    summary = {
        "n_splits": n_splits,
        "mean": table.drop(columns=["seed"]).mean().round(4).to_dict(),
        "learned_beats_empty_test_ll": int((table.test_ll_per_student_learned > table.test_ll_per_student_empty).sum()),
        "learned_beats_nb_test_ll": int((table.test_ll_per_student_learned > table.test_ll_per_student_naive_bayes).sum()),
        "bn_auc_beats_nb": int((table.bn_auc > table.nb_auc).sum()),
        "bn_f1_beats_nb": int((table.bn_f1 > table.nb_f1).sum()),
        "bn_label_ll_beats_nb": int((table.bn_label_ll > table.nb_label_ll).sum()),
        "bn_label_ll_beats_base_rate": int((table.bn_label_ll > table.base_rate_label_ll).sum()),
        "at_risk_parents_seed0": first.parents[TARGET],
        "at_risk_parent_sets_all_splits": [net.parents[TARGET] for net in nets],
    }
    save_json("bayes_net.json", {
        "summary": summary,
        "per_split": rows,
        "edge_frequency_over_splits": edge_counts,
        "seed0_edges": [f"{p} -> {v}" for p, v in first.edges()],
        "seed0_search_trace": first.history,
    })

    if verbose:
        print(f"Bayes-net structure learning (20.2.7) over {n_splits} splits (learn on 316, test on 79)")
        m = summary["mean"]
        print(f"test log-likelihood per student: learned {m['test_ll_per_student_learned']:.3f} | "
              f"no links {m['test_ll_per_student_empty']:.3f} | naive Bayes {m['test_ll_per_student_naive_bayes']:.3f}")
        print(f"learned net beats no-links on test LL in {summary['learned_beats_empty_test_ll']}/{n_splits}, "
              f"beats naive Bayes in {summary['learned_beats_nb_test_ll']}/{n_splits}")
        print(f"at_risk prediction: BN F1 {m['bn_f1']:.3f} AUC {m['bn_auc']:.3f} | NB F1 {m['nb_f1']:.3f} AUC {m['nb_auc']:.3f}")
        print(f"fit of P(at_risk) (mean log P of actual label, higher is better): BN {m['bn_label_ll']:.3f} | "
              f"NB {m['nb_label_ll']:.3f} | base rate {m['base_rate_label_ll']:.3f}; "
              f"BN beats NB in {summary['bn_label_ll_beats_nb']}/{n_splits}, "
              f"beats base rate in {summary['bn_label_ll_beats_base_rate']}/{n_splits}")
        print(f"mean links {m['n_edges']:.1f}, mean parameters {m['n_params_learned']:.0f}")
        print("parents of at_risk per split:", summary["at_risk_parent_sets_all_splits"])
        print("\nseed-0 search trace (first 10 moves):")
        for label, score in first.history[:11]:
            print(f"  {label:<32} score {score:.1f}")
        print("\nlinks learned in >= 15 of the splits:")
        for e, c in edge_counts.items():
            if c >= 15:
                print(f"  {e}  ({c})")
    return summary


if __name__ == "__main__":
    run()