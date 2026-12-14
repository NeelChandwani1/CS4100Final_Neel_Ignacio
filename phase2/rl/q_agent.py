# constants
TUTOR_COST = [0, 5, 15, 30, 50]
COUNSELOR_COST = [0, 5, 10, 15, 20]
FOOD_COST = [0, 3, 6, 9, 12]
DEFAULT_BUDGET = 50

GAMMA = 1.0
ALPHA_MIN = 0.05
R_PLUS = 10.0  # optimistic estimate
N_E = 5    # try each action at least N_E times

# Bin edges: a value goes in the first bin whose edge it is below.
AT_RISK_EDGES = [8, 11, 14]
STUDY_EDGES = [2.3, 2.9] 
ABSENCE_EDGES = [3.5, 4.8]  
HEALTH_EDGES = [4.0, 4.6]
LATE_ROUND = 5

ALL_ACTIONS = [(t, c, f) for t in range(5) for c in range(5) for f in range(5)]

PRETRAINED = None   # replaced by train_q_agent.py


def cost(action):
    t, c, f = action
    return TUTOR_COST[t] + COUNSELOR_COST[c] + FOOD_COST[f]


def _bin(value, edges):
    for i, edge in enumerate(edges):
        if value < edge:
            return i
    return len(edges)


def discretize(state):
    parts = [
        _bin(state["n_at_risk"], AT_RISK_EDGES),
        _bin(state["avg_studytime"], STUDY_EDGES),
        _bin(state["avg_absences"], ABSENCE_EDGES),
        _bin(state["avg_health"], HEALTH_EDGES),
        1 if state["round"] >= LATE_ROUND else 0,
    ]
    return "-".join(str(p) for p in parts)


class Agent:
    def __init__(self, explore=False, pretrained=PRETRAINED, alpha_min=ALPHA_MIN):
        self.explore = explore
        self.alpha_min = alpha_min
        self.Q = {}
        self.N = {}
        self.default_action = (2, 2, 1)
        if pretrained:
            self.Q = {s: list(v) for s, v in pretrained["Q"].items()}
            self.N = {s: list(v) for s, v in pretrained["N"].items()}
            self.default_action = tuple(pretrained["default"])

    # helpers
    def _row(self, table, s):
        if s not in table:
            table[s] = [0.0] * len(ALL_ACTIONS)
        return table[s]

    def _allowed(self, state):
        budget = state.get("budget", DEFAULT_BUDGET)
        return [i for i, a in enumerate(ALL_ACTIONS) if cost(a) <= budget]

    @staticmethod
    def _f(u, n):
        '''
        Exploration function
        '''
        return R_PLUS if n < N_E else u

    # interface
    def act(self, state):
        s = discretize(state)
        allowed = self._allowed(state)
        q = self._row(self.Q, s)
        n = self._row(self.N, s)

        if self.explore:
            scores = {i: self._f(q[i], n[i]) for i in allowed}
        else:
            if sum(n[i] for i in allowed) == 0:
                a = self.default_action
                if cost(a) <= state.get("budget", DEFAULT_BUDGET):
                    return {"tutor": a[0], "counselor": a[1], "food": a[2]}
            scores = {i: (q[i] if n[i] > 0 else float("-inf")) for i in allowed}
        best = max(allowed, key=lambda i: scores[i])
        t, c, f = ALL_ACTIONS[best]
        return {"tutor": t, "counselor": c, "food": f}

    def update(self, state, action, reward, next_state, done):
        '''
        TD Q-learning update.
        '''
        s = discretize(state)
        a = ALL_ACTIONS.index((int(action["tutor"]), int(action["counselor"]), int(action["food"])))
        q = self._row(self.Q, s)
        n = self._row(self.N, s)
        n[a] += 1
        alpha = max(1.0 / n[a], self.alpha_min)
        if done:
            target = reward
        else:
            s2 = discretize(next_state)
            allowed = self._allowed(next_state)
            q2 = self._row(self.Q, s2)
            target = reward + GAMMA * max(q2[i] for i in allowed)
        q[a] += alpha * (target - q[a])
