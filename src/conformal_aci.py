import numpy as np


class AdaptiveConformalDDx:
    """
    Split conformal + Adaptive Conformal Inference (ACI) for differential-diagnosis sets.

    Two DISTINCT uses, kept deliberately separate (post-review fix):
      * predict_set(p)            -> FIXED-alpha split-conformal set. This is the certificate:
                                     P(Y in C) >= 1 - alpha under exchangeability. Stateless.
      * evaluate_online_aci(P, y) -> ONLINE ACI over a labelled stream. Coverage is driven to 1-alpha
                                     by construction (it consumes the labels), so it is NOT evidence
                                     the model is calibrated — the informative outputs are the alpha_t
                                     trajectory and the set-size price. Does not mutate the object.
    """

    def __init__(self, alpha: float = 0.10, gamma: float = 0.02):
        self.alpha = alpha
        self.gamma = gamma
        self.cal_scores = None

    def calibrate(self, probs: np.ndarray, y_true: np.ndarray):
        """Non-conformity score s = 1 - P(Y_true | x) on a calibration set."""
        true_class_probs = probs[np.arange(len(y_true)), y_true]
        self.cal_scores = np.sort(1.0 - true_class_probs)
        return self

    def get_threshold(self, alpha: float | None = None) -> float:
        a = self.alpha if alpha is None else alpha
        n = len(self.cal_scores)
        k = int(np.ceil((n + 1) * (1.0 - a)))
        return float(self.cal_scores[min(max(k, 1), n) - 1])

    def predict_set(self, prob_vec: np.ndarray, alpha: float | None = None) -> list[int]:
        """Fixed-alpha conformal set. `alpha=None` means the nominal self.alpha — never a mutated state."""
        tau = self.get_threshold(alpha)
        ddx_set = np.where((1.0 - prob_vec) <= tau)[0].tolist()
        return ddx_set or [int(np.argmax(prob_vec))]

    def evaluate_online_aci(self, probs: np.ndarray, y_true: np.ndarray) -> dict:
        alpha_t = self.alpha
        coverages, set_sizes, traj = [], [], []
        for i in range(len(y_true)):
            s = self.predict_set(probs[i], alpha_t)
            err = 0.0 if int(y_true[i]) in s else 1.0
            coverages.append(1.0 - err); set_sizes.append(len(s)); traj.append(alpha_t)
            alpha_t = float(np.clip(alpha_t + self.gamma * (self.alpha - err), 0.01, 0.50))
        return {"empirical_coverage": float(np.mean(coverages)),
                "mean_ddx_set_size": float(np.mean(set_sizes)),
                "alpha_trajectory": traj}
