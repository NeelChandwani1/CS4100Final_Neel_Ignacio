import json
import time
from pathlib import Path

import numpy as np

from local_env import LocalEnv
import q_agent
from q_agent import Agent, ALL_ACTIONS, cost

HERE = Path(__file__).resolve().parent
TRAIN_EPISODES = 30000
TRAIN_SEED = 1
EVAL_SEED = 2026
EVAL_EPISODES = 500


def run_episode(env, agent, learn=True):
    state = env.reset()
    total, done = 0.0, False
    while not done:
        action = agent.act(state)
        next_state, reward, done = env.step(action)
        if learn:
            agent.update(state, action, reward, next_state, done)
        state = next_state
        total += reward
    return total


def evaluate(policy_agent, episodes=EVAL_EPISODES, learn=False):
    env = LocalEnv(seed=EVAL_SEED)
    return np.array([run_episode(env, policy_agent, learn=learn) for _ in range(episodes)])


class FixedAgent:
    def __init__(self, action):
        self.a = {"tutor": action[0], "counselor": action[1], "food": action[2]}

    def act(self, state):
        return self.a

    def update(self, *args):
        pass


class RandomAgent:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.valid = [a for a in ALL_ACTIONS if cost(a) <= 50]

    def act(self, state):
        t, c, f = self.valid[self.rng.integers(len(self.valid))]
        return {"tutor": t, "counselor": c, "food": f}

    def update(self, *args):
        pass


def main(train_episodes=TRAIN_EPISODES):
    start = time.time()
    agent = Agent(explore=True, pretrained=None)
    env = LocalEnv(seed=TRAIN_SEED)
    curve = []
    for ep in range(train_episodes):
        curve.append(run_episode(env, agent, learn=True))
    print(f"trained {train_episodes} episodes in {time.time() - start:.0f}s; "
          f"mean reward of last 1000 training episodes (exploring): {np.mean(curve[-1000:]):.2f}")

    votes = {}
    for s, n in agent.N.items():
        if sum(n) == 0:
            continue
        q = agent.Q[s]
        best = max((i for i in range(len(ALL_ACTIONS)) if n[i] > 0 and cost(ALL_ACTIONS[i]) <= 50),
                   key=lambda i: q[i])
        votes[best] = votes.get(best, 0) + sum(n)
    default = ALL_ACTIONS[max(votes, key=votes.get)]

    pretrained = {
        "Q": {s: [round(v, 4) for v in q] for s, q in agent.Q.items() if sum(agent.N[s]) > 0},
        "N": {s: n for s, n in agent.N.items() if sum(n) > 0},
        "default": list(default),
    }

    greedy_frozen = evaluate(Agent(explore=False, pretrained=pretrained), learn=False)
    greedy_learning = evaluate(Agent(explore=False, pretrained=pretrained), learn=True)
    random_scores = evaluate(RandomAgent())
    fixed = {a: evaluate(FixedAgent(a), episodes=200).mean()
             for a in ALL_ACTIONS if cost(a) <= 50}
    best_fixed = max(fixed, key=fixed.get)
    best_fixed_scores = evaluate(FixedAgent(best_fixed))

    harness_env = LocalEnv(seed=42)
    harness_agent = Agent(explore=False, pretrained=pretrained)
    harness = [run_episode(harness_env, harness_agent, learn=True) for _ in range(50)]

    results = {
        "train_episodes": train_episodes,
        "states_learned": len(pretrained["Q"]),
        "default_action": list(default),
        "eval_episodes": EVAL_EPISODES,
        "q_agent_greedy_frozen_mean": round(float(greedy_frozen.mean()), 3),
        "q_agent_greedy_learning_mean": round(float(greedy_learning.mean()), 3),
        "q_agent_greedy_learning_sd": round(float(greedy_learning.std()), 3),
        "random_valid_mean": round(float(random_scores.mean()), 3),
        "best_fixed_action": list(best_fixed),
        "best_fixed_mean": round(float(best_fixed_scores.mean()), 3),
        "starter_harness_average": round(float(np.mean(harness)), 3),
        "starter_harness_last10": round(float(np.mean(harness[-10:])), 3),
    }
    print(json.dumps(results, indent=2))
    (HERE.parent / "results").mkdir(exist_ok=True)
    with open(HERE.parent / "results" / "rl_local.json", "w") as f:
        json.dump(results, f, indent=2)

    source = Path(q_agent.__file__).read_text()
    marker = "PRETRAINED = None"
    assert source.count(marker) == 1
    table = json.dumps(pretrained, separators=(",", ":"))
    source = source.replace(marker, "PRETRAINED = " + table, 1)
    out = HERE / "submission_agent.py"
    out.write_text(source)
    print(f"wrote {out.name} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else TRAIN_EPISODES)
