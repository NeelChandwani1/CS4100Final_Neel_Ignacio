# phase2/online_learning.py
'''
Online Learning Section.
'''

import numpy as np
import pandas as pd

from phase2.common import (
    load_full, target, phase1_features, discrete_frame, Phase1RF, Phase1GB,
    f1, roc_auc, save_json, TARGET,
)
from phase2.naive_bayes import NaiveBayes
from phase2.bayes_net import BayesNet

N_BASE = 100
BETA = 0.5
N_SEEDS = 100
RELEARN_EVERY = 10
EXPERTS = ["rf", "gb", "nb_online", "bn_online"]
FROZEN_EXPERTS = ["rf", "gb", "nb", "bn"]


def expert_probabilities(df, n_base=N_BASE, seed=42):
    y = target(df)
    Xf, _ = phase1_features(df)
    codes, cards, _ = discrete_frame(df)
    attrs = [c for c in codes.columns if c != TARGET]
    base = np.arange(n_base)
    stream = np.arange(n_base, len(df))
    T = len(stream)

    p = {
        "rf": Phase1RF(seed=seed).fit(Xf.iloc[base], y[base]).predict_proba1(Xf.iloc[stream]),
        "gb": Phase1GB().fit(Xf.iloc[base], y[base]).predict_proba1(Xf.iloc[stream]),
        "nb": NaiveBayes(cards).fit(codes.iloc[base][attrs], y[base]).predict_proba1(codes.iloc[stream][attrs]),
        "bn": BayesNet(cards).learn_structure(codes.iloc[base]).predict_proba1(codes.iloc[stream]),
        "nb_online": np.zeros(T),
        "bn_online": np.zeros(T),
    }

    net = None
    at_risk_parents = []
    for t in range(T):
        seen = codes.iloc[: n_base + t]
        row = codes.iloc[[n_base + t]]
        p["nb_online"][t] = NaiveBayes(cards).fit(seen[attrs], seen[TARGET].values).predict_proba1(row[attrs])[0]
        if t % RELEARN_EVERY == 0:
            net = BayesNet(cards).learn_structure(seen)
            at_risk_parents.append((n_base + t, list(net.parents[TARGET])))
        else:
            net.fit_parameters(seen)
        p["bn_online"][t] = net.predict_proba1(row)[0]

    return p, y[stream], df["school"].values[stream], at_risk_parents


def weight_history(preds, y, beta=BETA):
    K, T = preds.shape
    w = np.ones(K) / K
    hist = np.zeros((T, K))
    for t in range(T):
        hist[t] = w
        wrong = preds[:, t] != y[t]
        w = np.where(wrong, beta * w, w)
        w = w / w.sum()
    return hist


def randomized_weighted_majority(preds, y, beta=BETA, seed=0):
    """One run of the algorithm; returns the 0/1 answers it gave."""
    rng = np.random.RandomState(seed)
    hist = weight_history(preds, y, beta)
    K, T = preds.shape
    answers = np.zeros(T, dtype=int)
    for t in range(T):
        k = rng.choice(K, p=hist[t])
        answers[t] = preds[k, t]
    return answers


def regret_bound(best_mistakes, K, beta=BETA):
    return (best_mistakes * np.log(1 / beta) + np.log(K)) / (1 - beta)


def analyze(names, probs, y, school, beta=BETA):
    preds = np.array([(probs[k] >= 0.5).astype(int) for k in names])
    K, T = preds.shape
    wrong = (preds != y[None, :]).T
    hist = weight_history(preds, y, beta)
    expected = float((hist * wrong).sum())

    runs = [randomized_weighted_majority(preds, y, beta, seed=s) for s in range(N_SEEDS)]
    sim_mistakes = np.array([(a != y).sum() for a in runs])
    sim_f1 = np.array([f1(y, a) for a in runs])

    mistakes = {k: int((preds[i] != y).sum()) for i, k in enumerate(names)}
    best = min(mistakes, key=mistakes.get)
    ms = school == "MS"

    def segment(mask):
        return {
            "n": int(mask.sum()),
            "rwm_expected_mistakes": round(float((hist[mask] * wrong[mask]).sum()), 2),
            **{f"{k}_mistakes": int((preds[i][mask] != y[mask]).sum()) for i, k in enumerate(names)},
        }

    return {
        "experts": names,
        "expert_mistakes": mistakes,
        "expert_f1": {k: round(f1(y, preds[i]), 4) for i, k in enumerate(names)},
        "expert_roc_auc": {k: round(roc_auc(y, probs[k]), 4) for k in names},
        "best_expert_in_hindsight": best,
        "average_expert_mistakes": round(float(np.mean(list(mistakes.values()))), 2),
        "rwm_expected_mistakes": round(expected, 2),
        "rwm_simulated_mistakes_mean": round(float(sim_mistakes.mean()), 2),
        "rwm_simulated_mistakes_sd": round(float(sim_mistakes.std()), 2),
        "rwm_simulated_f1_mean": round(float(sim_f1.mean()), 4),
        "regret_expected": round(expected - mistakes[best], 2),
        "regret_bound_19_8_6": round(float(regret_bound(mistakes[best], K, beta)), 2),
        "final_weights": dict(zip(names, np.round(weight_history(preds, y, beta)[-1], 4).tolist())),
        "weights_at": {str(t): dict(zip(names, np.round(hist[t], 4).tolist()))
                       for t in (0, 25, 50, 100, 150, 200, 249, 270, T - 1)},
        "segments": {"GP students in stream": segment(~ms), "MS students (arrive last)": segment(ms)},
        "beta_sensitivity_expected_mistakes": {
            str(b): round(float((weight_history(preds, y, b) * wrong).sum()), 2) for b in (0.3, 0.5, 0.7, 0.9)
        },
    }


def run(verbose=True):
    df = load_full()
    probs, y, school, at_risk_parents = expert_probabilities(df)
    T = len(y)

    main = analyze(EXPERTS, probs, y, school)
    frozen = analyze(FROZEN_EXPERTS, probs, y, school)
    always_no = int(y.sum())

    result = {
        "n_base": N_BASE, "n_stream": T, "beta": BETA, "relearn_every": RELEARN_EVERY,
        "always_not_at_risk_mistakes": always_no,
        "learning_experts": main,
        "frozen_experts_first_attempt": frozen,
        "bn_online_at_risk_parents_over_time": at_risk_parents,
    }
    save_json("online_learning.json", result)

    if verbose:
        print(f"Online learning (19.8.6): base = first {N_BASE} students, stream = {T} in file order "
              f"(last {int((school == 'MS').sum())} are MS students)")
        print(f"baseline, always 'not at risk': {always_no} mistakes, F1 0")
        for title, r in (("EXPERTS THAT KEEP LEARNING (used)", main), ("ALL EXPERTS FROZEN (first attempt)", frozen)):
            print(f"\n{title}")
            print(pd.DataFrame({"mistakes": r["expert_mistakes"], "F1": r["expert_f1"],
                                "ROC-AUC": r["expert_roc_auc"]}).T.to_string())
            print(f"randomized weighted majority (beta={BETA}): expected mistakes {r['rwm_expected_mistakes']}, "
                  f"simulated {r['rwm_simulated_mistakes_mean']} +/- {r['rwm_simulated_mistakes_sd']}, "
                  f"F1 {r['rwm_simulated_f1_mean']}")
            print(f"best expert {r['best_expert_in_hindsight']}; regret {r['regret_expected']} "
                  f"(19.8.6 bound on mistakes: M < {r['regret_bound_19_8_6']})")
            print("final weights:", r["final_weights"])
        print("\nsegments (learning experts):")
        for name, seg in main["segments"].items():
            print(f"  {name}: {seg}")
        print("beta sensitivity (learning experts, expected mistakes):", main["beta_sensitivity_expected_mistakes"])
        changes = [at_risk_parents[0]] + [b for a, b in zip(at_risk_parents, at_risk_parents[1:]) if a[1] != b[1]]
        print("bn_online: parents of at_risk when they changed:", changes)
    return result


if __name__ == "__main__":
    run()