"""
Stewardship layer: bundle costs, a probability cache over all bundle subsets, the LinUCB policy,
baseline policies, policy roll-out, and honest set metrics.

Post-review changes
  * SubsetProbCache: P(D | vitals + S) precomputed for all 16 subsets S -> exact, fast roll-outs.
  * rollout() returns END STATES only; set metrics are computed separately by set_metrics() with an
    explicitly supplied conformal object (fixed alpha). Online ACI is reported elsewhere, never as 'coverage'.
  * All stochastic policies take an explicit numpy Generator (no global np.random).
  * 'Myopic Cost-VoI' renamed to what it is: cheapest-first until |C| <= k.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

BUNDLE_COSTS = {1: 15.0, 2: 35.0, 3: 65.0, 4: 90.0}
BUNDLE_NAMES = {1: "Chem/Heme", 2: "Gas/Lactate", 3: "Cardiac/Hepatic", 4: "Metabolic/GI"}
ALL_SUBSETS = [frozenset(c) for r in range(5) for c in combinations([1, 2, 3, 4], r)]


class SubsetProbCache:
    """probs[S] is an (n, K) array of P(D | vitals + bundles in S) for every patient in df."""

    def __init__(self, estimator, df: pd.DataFrame):
        self.n = len(df)
        self.probs = {S: estimator.predict_proba_subset(df, S) for S in ALL_SUBSETS}

    def get(self, i: int, active) -> np.ndarray:
        return self.probs[frozenset(active)][i]

    def end_probs(self, active_bundles: list[list[int]]) -> np.ndarray:
        return np.vstack([self.probs[frozenset(a)][i] for i, a in enumerate(active_bundles)])


# --------------------------------------------------------------------------- LinUCB
class LinUCBStewardshipBandit:
    """
    Step reward     = (|C_t| - |C_{t+1}|) - lambda_cost * cost(bundle)
    Terminal reward = beta_hit * sharpness   if Y in C_T   (sharpness = 1 for a singleton, ~0 for all classes)
                      -beta_miss             if Y not in C_T  (x confident_miss_multiplier when |C_T| = 1)
    Heuristic shaping, not a proper MDP return: stated as such in the paper.
    The policy's decisions depend on (probabilities, bundles acquired) only — NOT on any conformal threshold —
    so its end states are a fixed function of the patient, which is what makes policy-consistent calibration valid.
    """

    def __init__(self, n_classes: int, lambda_cost: float = 0.003, alpha_ucb: float = 0.4,
                 beta_hit: float = 1.0, beta_miss: float = 2.0, confident_miss_multiplier: float = 2.0):
        self.n_classes, self.lambda_cost, self.alpha_ucb = n_classes, lambda_cost, alpha_ucb
        self.beta_hit, self.beta_miss, self.cmm = beta_hit, beta_miss, confident_miss_multiplier
        self.actions = [0, 1, 2, 3, 4]
        self.d = n_classes + 6
        self.A = {a: np.eye(self.d) for a in self.actions}
        self.b = {a: np.zeros(self.d) for a in self.actions}

    def _featurize(self, p, active):
        ent = -np.sum(p * np.log(np.clip(p, 1e-8, 1.0))) / np.log(self.n_classes)
        mask = np.array([1.0 if b in active else 0.0 for b in [1, 2, 3, 4]])
        return np.concatenate([p, [ent], mask, [1.0]])

    def select_action(self, p, active, explore: bool = True) -> int:
        x = self._featurize(p, active)
        best_a, best = 0, -1e18
        for a in [0] + [b for b in [1, 2, 3, 4] if b not in active]:
            A_inv = np.linalg.inv(self.A[a])
            score = float(A_inv @ self.b[a] @ x) + (self.alpha_ucb * float(np.sqrt(x @ A_inv @ x)) if explore else 0.0)
            if score > best:
                best, best_a = score, a
        return best_a

    def terminal_reward(self, ddx_set, y_true: int) -> float:
        if y_true in ddx_set:
            return self.beta_hit * (1.0 - (len(ddx_set) - 1) / max(1, self.n_classes - 1))
        return -self.beta_miss * (self.cmm if len(ddx_set) == 1 else 1.0)

    def update(self, p, active, action, reward):
        x = self._featurize(p, active)
        self.A[action] += np.outer(x, x)
        self.b[action] += reward * x


def train_bandit(cache: SubsetProbCache, y: np.ndarray, conformal, n_classes: int,
                 lambda_cost: float, seed: int = 0, alpha_ucb: float = 0.4) -> tuple[LinUCBStewardshipBandit, np.ndarray]:
    """One online pass over the training patients in a seed-dependent order."""
    rng = np.random.default_rng(seed)
    bandit = LinUCBStewardshipBandit(n_classes=n_classes, lambda_cost=lambda_cost, alpha_ucb=alpha_ucb)
    rewards = []
    for i in rng.permutation(cache.n):
        active, ep = [], 0.0
        for _ in range(4):
            p = cache.get(i, active)
            s = conformal.predict_set(p)
            a = bandit.select_action(p, active, explore=True)
            if a == 0:
                r = bandit.terminal_reward(s, int(y[i])); bandit.update(p, active, 0, r); ep += r
                break
            nxt = active + [a]
            s2 = conformal.predict_set(cache.get(i, nxt))
            r = (len(s) - len(s2)) - lambda_cost * BUNDLE_COSTS[a]
            if len(nxt) == 4:
                r += bandit.terminal_reward(s2, int(y[i]))
            bandit.update(p, active, a, r); ep += r
            active = nxt
        rewards.append(ep)
    return bandit, np.array(rewards)


# --------------------------------------------------------------------------- policies
def policy_none():
    return lambda i, p, act: 0


def policy_all():
    return lambda i, p, act: ([b for b in [1, 2, 3, 4] if b not in act] or [0])[0]


def policy_fixed(sequence):
    seq = list(sequence)
    return lambda i, p, act: next((b for b in seq if b not in act), 0)


def policy_random(rng: np.random.Generator):
    return lambda i, p, act: int(rng.choice([0] + [b for b in [1, 2, 3, 4] if b not in act]))


def policy_cheapest_first(conformal, k: int):
    """Order the cheapest remaining bundle until the (fixed-alpha) set has at most k labels."""
    def f(i, p, act):
        if len(conformal.predict_set(p)) <= k:
            return 0
        avail = [b for b in [1, 2, 3, 4] if b not in act]
        return min(avail, key=BUNDLE_COSTS.get) if avail else 0
    return f


def policy_bandit(bandit):
    return lambda i, p, act: bandit.select_action(p, act, explore=False)


def rollout(cache: SubsetProbCache, policy_fn, max_steps: int = 4) -> dict:
    """Run a policy on every patient in the cache. Returns end states, costs, and end-state probabilities."""
    active = [[] for _ in range(cache.n)]
    cost = np.zeros(cache.n)
    for i in range(cache.n):
        for _ in range(max_steps):
            a = policy_fn(i, cache.get(i, active[i]), active[i])
            if a == 0 or a in active[i]:
                break
            active[i].append(a); cost[i] += BUNDLE_COSTS[a]
    return {"active": active, "cost": cost, "probs": cache.end_probs(active),
            "n_bundles": np.array([len(a) for a in active])}


def set_metrics(probs: np.ndarray, y: np.ndarray, conformal, other_idx: int | None = None,
                n_bundles: np.ndarray | None = None) -> dict:
    """
    Fixed-alpha split-conformal metrics on end-state probabilities.
    If `conformal` is stage-aware (has predict_set_stage), n_bundles selects the stage threshold.
    """
    if n_bundles is not None and hasattr(conformal, "predict_set_stage"):
        sets = [conformal.predict_set_stage(probs[i], int(n_bundles[i])) for i in range(len(y))]
    else:
        sets = [conformal.predict_set(probs[i]) for i in range(len(y))]
    size = np.array([len(s) for s in sets])
    covered = np.array([int(y[i]) in sets[i] for i in range(len(y))])
    top3 = np.argsort(probs, axis=1)[:, -3:]
    return {
        "sets": sets, "covered": covered, "size": size,
        "top1_hit": probs.argmax(1) == y,
        "top3_hit": np.array([y[i] in top3[i] for i in range(len(y))]),
        "coverage": float(covered.mean()), "mean_set_size": float(size.mean()),
        "p_singleton": float((size == 1).mean()), "p_size_le3": float((size <= 3).mean()),
        "confident_error_rate": float(((size == 1) & ~covered).mean()),
        "other_in_set_rate": float(np.mean([other_idx in s for s in sets])) if other_idx is not None else float("nan"),
    }
