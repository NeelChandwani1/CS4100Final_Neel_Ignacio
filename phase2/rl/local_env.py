"""
RL Starter Kit — Local Approximate Environment

IMPORTANT: The cost and effect functions here are APPROXIMATIONS.
The real server uses slightly different curves. Your agent should
learn to generalize, not overfit to these exact numbers.

If student-mat.csv is in the same directory, cohorts are sampled from
real data. Otherwise falls back to synthetic sampling.

Actions:
    tutor:     0-4  (expensive, high impact)
    counselor: 0-4  (medium cost, capped impact)
    food:      0-4  (cheap, conditional impact)

State:
    n_at_risk:     int   — number of at-risk students in the cohort
    avg_studytime: float — average study time level in the cohort
    avg_absences:  float — average absences in the cohort
    avg_health:    float — average health score (1-5) in the cohort
    round:         int   — current round (0-9)
    budget:        int   — budget per round (50)

Episode: 10 rounds. Goal: maximize total reward.
Reward is primarily based on reducing the at-risk count, but the environment
also rewards matching resources to the cohort's current needs instead of
blindly spending budget every round.
"""
import numpy as np
from pathlib import Path

# Try to load the real dataset; fall back to synthetic if not found.
_CSV_PATH = Path(__file__).resolve().parent / "student-mat.csv"
_STUDENT_DF = None
try:
    import pandas as pd
    if _CSV_PATH.exists():
        _STUDENT_DF = pd.read_csv(_CSV_PATH, sep=";")
except ImportError:
    pass  # pandas not installed — use synthetic


# --- Approximate cost tables (per level 0-4) ---
TUTOR_COST =     [0, 5, 15, 30, 50]
COUNSELOR_COST = [0, 5, 10, 15, 20]
FOOD_COST =      [0, 3,  6,  9, 12]

BUDGET = 50
RISK_REDUCTION_BONUS = 0.20


# --- Approximate effect functions ---
# These are close to but NOT identical to the server's real functions.

def approx_tutor_effect(level: int, cohort: dict) -> float:
    """Tutor: high impact, especially when avg_studytime is low."""
    base = [0, 3.0, 5.5, 7.5, 8.5][level]
    return base


def approx_counselor_effect(level: int, cohort: dict) -> float:
    """Counselor: moderate impact, saturates at higher levels."""
    base = [0, 2.0, 3.5, 4.2, 4.5][level]
    return base


def approx_food_effect(level: int, cohort: dict) -> float:
    """Food: cheap but conditional — more effective when health is low."""
    base = [0, 1.0, 2.0, 3.0, 4.0][level]
    health_factor = (5.0 - cohort["avg_health"]) / 5.0
    return base * health_factor


def approx_resource_needs(cohort: dict) -> dict:
    """Approximate which interventions the current cohort most needs."""
    study_pressure = np.clip((4.0 - cohort["avg_studytime"]) / 3.0, 0.0, 1.0)
    absence_pressure = np.clip(min(cohort["avg_absences"], 12.0) / 12.0, 0.0, 1.0)
    health_pressure = np.clip((5.0 - cohort["avg_health"]) / 4.0, 0.0, 1.0)
    risk_pressure = np.clip(cohort["n_at_risk"] / cohort["n_students"], 0.0, 1.0)

    return {
        "tutor": float(np.clip(
            0.18 + 0.42 * study_pressure + 0.30 * risk_pressure - 0.12 * absence_pressure,
            0.05,
            1.0,
        )),
        "counselor": float(np.clip(
            0.12 + 0.55 * absence_pressure + 0.14 * health_pressure + 0.10 * risk_pressure,
            0.05,
            1.0,
        )),
        "food": float(np.clip(
            0.10 + 0.50 * health_pressure + 0.20 * absence_pressure + 0.06 * risk_pressure,
            0.05,
            1.0,
        )),
    }


class LocalEnv:
    """
    Local approximate environment for developing your RL agent.
    Mimics the server environment but with approximate reward dynamics.
    """

    def __init__(self, seed: int = None):
        self.rng = np.random.default_rng(seed)
        self.cohort = None
        self.round = 0
        self.max_rounds = 10
        self.cumulative_reward = 0.0

    def reset(self) -> dict:
        """Start a new episode. Returns initial state."""
        n = 30
        if _STUDENT_DF is not None:
            indices = self.rng.choice(len(_STUDENT_DF), size=n, replace=True)
            sample = _STUDENT_DF.iloc[indices].reset_index(drop=True)
            studytime = sample["studytime"].values.astype(float)
            absences = sample["absences"].values.astype(float).clip(0, 40)
            health = sample["health"].values.astype(float)
            g3 = sample["G3"].values.astype(float)
            base_risk = (
                1.0 / (1.0 + np.exp(0.8 * (g3 - 10)))
                + 0.06 * (1.0 - studytime / 4.0)
                + 0.05 * (1.0 - health / 5.0)
                + 0.04 * np.minimum(absences, 20.0) / 20.0
                + self.rng.normal(0, 0.04, size=n)
            ).clip(0.05, 0.95)
        else:
            studytime = self.rng.choice([1, 2, 3, 4], size=n, p=[0.25, 0.35, 0.25, 0.15]).astype(float)
            absences = self.rng.poisson(lam=5.0, size=n).clip(0, 40).astype(float)
            health = self.rng.choice([1, 2, 3, 4, 5], size=n, p=[0.10, 0.15, 0.25, 0.30, 0.20]).astype(float)
            base_risk = (
                0.3
                + 0.15 * (4 - studytime) / 3.0
                + 0.10 * np.minimum(absences, 20) / 20.0
                + 0.10 * (5 - health) / 4.0
                + self.rng.normal(0, 0.05, size=n)
            ).clip(0.05, 0.95)

        self.cohort = {
            "n_students": n,
            "studytime": studytime,
            "base_risk": base_risk,
            "absences": absences,
            "health": health,
            "avg_studytime": float(studytime.mean()),
            "avg_absences": float(absences.mean()),
            "avg_health": float(health.mean()),
            "n_at_risk": int((base_risk > 0.5).sum()),
        }
        self.round = 0
        self.cumulative_reward = 0.0
        return self._get_state()

    def _get_state(self) -> dict:
        return {
            "n_at_risk": self.cohort["n_at_risk"],
            "avg_studytime": round(self.cohort["avg_studytime"], 2),
            "avg_absences": round(self.cohort["avg_absences"], 2),
            "avg_health": round(self.cohort["avg_health"], 2),
            "round": self.round,
            "budget": BUDGET,
        }

    def step(self, action: dict) -> tuple:
        """
        Take an action and return (next_state, reward, done).

        action: {"tutor": int 0-4, "counselor": int 0-4, "food": int 0-4}
        """
        t = max(0, min(4, int(action.get("tutor", 0))))
        c = max(0, min(4, int(action.get("counselor", 0))))
        f = max(0, min(4, int(action.get("food", 0))))

        cost = TUTOR_COST[t] + COUNSELOR_COST[c] + FOOD_COST[f]
        if cost > BUDGET:
            self.round += 1
            reward = -5.0
            self.cumulative_reward += reward
            return self._get_state(), reward, self.round >= self.max_rounds

        cohort_stats = {
            "avg_studytime": self.cohort["avg_studytime"],
            "avg_absences": self.cohort["avg_absences"],
            "avg_health": self.cohort["avg_health"],
        }
        tutor_eff = approx_tutor_effect(t, cohort_stats)
        counselor_eff = approx_counselor_effect(c, cohort_stats)
        food_eff = approx_food_effect(f, cohort_stats)

        study_need = np.clip((4.0 - self.cohort["studytime"]) / 3.0, 0.0, 1.0)
        absence_need = np.clip(np.minimum(self.cohort["absences"], 20.0) / 20.0, 0.0, 1.0)
        health_need = np.clip((5.0 - self.cohort["health"]) / 4.0, 0.0, 1.0)
        risk_load = np.clip((self.cohort["base_risk"] - 0.35) / 0.6, 0.0, 1.0)
        n_students = self.cohort["n_students"]

        needs = approx_resource_needs(self.cohort)
        target_levels = {
            resource: int(round(need * 4))
            for resource, need in needs.items()
        }

        tutor_readiness = np.clip(1.0 - 0.38 * absence_need - 0.30 * health_need, 0.20, 1.0)
        counselor_readiness = np.clip(0.60 + 0.30 * risk_load + 0.18 * health_need, 0.25, 1.20)
        food_readiness = np.clip(0.25 + 0.70 * health_need + 0.20 * absence_need, 0.0, 1.25)

        tutor_delta = 0.0088 * tutor_eff * study_need * tutor_readiness
        counselor_delta = 0.0080 * counselor_eff * absence_need * counselor_readiness
        food_delta = 0.0100 * food_eff * food_readiness
        synergy_delta = (
            0.0078 * min(t, c) * study_need * absence_need
            + 0.0092 * min(c, f) * np.maximum(absence_need, health_need)
            + 0.0048 * min(t, f) * study_need * health_need
        )

        waste_penalty = 0.0
        for resource, level in {"tutor": t, "counselor": c, "food": f}.items():
            waste_penalty += 0.0058 * max(0, level - target_levels[resource] - 1) * (1.0 - needs[resource] + 0.2)

        neglect_penalty = 0.0
        if c == 0 and needs["counselor"] > 0.55:
            neglect_penalty += 0.0072 * needs["counselor"]
        if f == 0 and needs["food"] > 0.50:
            neglect_penalty += 0.0072 * needs["food"]
        if t == 0 and needs["tutor"] > 0.65:
            neglect_penalty += 0.0055 * needs["tutor"]
        if t >= 3 and c == 0:
            neglect_penalty += 0.0055 * needs["counselor"]
        if t >= 3 and f == 0:
            neglect_penalty += 0.0055 * needs["food"]

        student_delta = tutor_delta + counselor_delta + food_delta + synergy_delta
        student_delta = student_delta - waste_penalty - neglect_penalty
        new_risk = (self.cohort["base_risk"] - student_delta).clip(0.05, 0.95)
        new_risk = (new_risk + self.rng.normal(0, 0.02, size=len(new_risk))).clip(0.05, 0.95)

        old_at_risk = self.cohort["n_at_risk"]
        old_mean_risk = float(self.cohort["base_risk"].mean())
        new_at_risk = int((new_risk > 0.5).sum())
        new_mean_risk = float(new_risk.mean())

        self.cohort["base_risk"] = new_risk
        self.cohort["n_at_risk"] = new_at_risk
        self.cohort["studytime"] = np.clip(
            self.cohort["studytime"]
            + 0.07 * t * tutor_readiness
            + 0.02 * min(c, f),
            1.0,
            4.0,
        )
        self.cohort["absences"] = np.clip(
            self.cohort["absences"]
            - 0.28 * c * (0.75 + 0.06 * f)
            + 0.08 * max(0, t - 2) * (c == 0),
            0.0,
            40.0,
        )
        self.cohort["health"] = np.clip(
            self.cohort["health"]
            + 0.18 * f * (0.80 + 0.06 * c)
            - 0.08 * max(0, t - 2) * (f == 0),
            1.0,
            5.0,
        )
        self.cohort["avg_studytime"] = float(self.cohort["studytime"].mean())
        self.cohort["avg_absences"] = float(self.cohort["absences"].mean())
        self.cohort["avg_health"] = float(self.cohort["health"].mean())

        at_risk_reduction = float(old_at_risk - new_at_risk)
        continuous_bonus = (old_mean_risk - new_mean_risk) * n_students * RISK_REDUCTION_BONUS
        reward = at_risk_reduction + continuous_bonus
        self.cumulative_reward += reward
        self.round += 1

        return self._get_state(), reward, self.round >= self.max_rounds
