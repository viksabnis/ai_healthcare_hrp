import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder

BUNDLE_COLS = {
    1: ["b1_wbc", "b1_hemoglobin", "b1_platelets", "b1_sodium", "b1_potassium", "b1_creatinine", "b1_bun"],  # routine chem / heme
    2: ["b2_lactate", "b2_ph_abg", "b2_pco2"],                                                              # point-of-care gas / lactate
    3: ["b3_troponin_t", "b3_bilirubin", "b3_ast", "b3_inr"],                                               # cardiac / hepatic / coag
    4: ["b4_albumin", "b4_lipase", "b4_bicarbonate"],                                                       # metabolic / GI
}

BASELINE_COLS = ["age", "gender_num", "heart_rate", "sbp", "resp_rate", "spo2", "temp_f"]


class DropMaskingDDxEstimator:
    """
    Base Differential Diagnosis (DDx) estimator trained with random bundle drop-masking.
    Prevents the model from exploiting MIMIC-IV's informative missingness (MNAR) as a cheat code.
    """

    def __init__(self, n_augmentations: int = 4, random_state: int = 42):
        self.n_augmentations = n_augmentations
        self.rng = np.random.default_rng(random_state)
        self.label_encoder = LabelEncoder()
        self.model = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_depth=6,
            random_state=random_state,
        )
        self.feature_cols = BASELINE_COLS + [c for cols in BUNDLE_COLS.values() for c in cols]

    def _apply_bundle_mask(self, X_df: pd.DataFrame, active_bundles: list[int]) -> np.ndarray:
        """Masks out any bundle not in active_bundles with NaN."""
        X_masked = X_df[self.feature_cols].copy()
        for b_id, cols in BUNDLE_COLS.items():
            if b_id not in active_bundles:
                X_masked[cols] = np.nan
        return X_masked.to_numpy(dtype=np.float32)

    def fit(self, df: pd.DataFrame, target_col: str = "syndrome_label", sample_weight: np.ndarray | None = None):
        y_encoded = self.label_encoder.fit_transform(df[target_col])
        X_aug_list, y_aug_list = [], []

        # Include full observed data + random bundle subsets
        X_aug_list.append(df[self.feature_cols].to_numpy(dtype=np.float32))
        y_aug_list.append(y_encoded)

        for _ in range(self.n_augmentations):
            X_copy = df[self.feature_cols].copy()
            # Randomly drop each bundle independently with p=0.5 per row
            for b_id, cols in BUNDLE_COLS.items():
                drop_mask = self.rng.random(len(df)) < 0.5
                X_copy.loc[drop_mask, cols] = np.nan
            X_aug_list.append(X_copy.to_numpy(dtype=np.float32))
            y_aug_list.append(y_encoded)

        X_train = np.vstack(X_aug_list)
        y_train = np.concatenate(y_aug_list)
        # Population weights (if given) are tiled across the augmentations so the
        # estimator is trained toward the target demographic mix.
        w_train = None if sample_weight is None else np.tile(np.asarray(sample_weight), self.n_augmentations + 1)
        self.model.fit(X_train, y_train, sample_weight=w_train)
        return self

    def predict_proba_subset(self, df: pd.DataFrame, subset) -> np.ndarray:
        """Vectorised: P(D | vitals + the bundles in `subset`) for every row of df."""
        return self.model.predict_proba(self._apply_bundle_mask(df, list(subset)))

    def predict_proba_with_bundles(self, df: pd.DataFrame, active_bundles_per_row: list[list[int]]) -> np.ndarray:
        """Predicts DDx probability distribution P(D | s_t) given each row's active bundles (grouped by subset)."""
        out = np.zeros((len(df), len(self.label_encoder.classes_)))
        keys = [frozenset(b) for b in active_bundles_per_row]
        for key in set(keys):
            idx = np.array([i for i, k in enumerate(keys) if k == key])
            out[idx] = self.predict_proba_subset(df.iloc[idx], key)
        return out
