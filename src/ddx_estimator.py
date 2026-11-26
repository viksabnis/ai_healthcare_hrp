import os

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

# --------------------------------------------------------------------------- experiment B: richer features
# DDX_FEATURES=base (default, pre-registered) | rich | rich_nounit (rich without ICU type, which encodes the
# admitting team's working diagnosis). Lists are extended IN PLACE so every importer sees the same feature set.
FEATURE_SET = os.environ.get("DDX_FEATURES", "base")
ICU_TYPES = ["medical", "mixed", "cardiac", "cardiac_surgical", "surgical", "neuro"]
ADMIT_SOURCES = ["ed", "transfer", "procedure"]
FREE_EXTRA = (["hr_min", "hr_max", "sbp_min", "sbp_max", "map_min", "rr_max", "spo2_min", "temp_min", "temp_max",
               "gcs_eye_min", "gcs_verbal_min", "gcs_motor_min", "urine_6h", "n_prior_admissions",
               "hx_diabetes", "hx_heart_failure", "hx_atrial_fib", "hx_stroke", "hx_copd", "hx_ckd", "hx_liver",
               "hx_cancer", "hx_vte", "hx_gi_bleed"] + [f"admit_{a}" for a in ADMIT_SOURCES])
UNIT_EXTRA = [f"icu_{u}" for u in ICU_TYPES]
BUNDLE_EXTRA = {1: ["b1_glucose", "b1_chloride", "b1_anion_gap", "b1_hematocrit"],
                2: ["b2_po2", "b2_base_excess"],
                3: ["b3_ddimer", "b3_ntprobnp", "b3_ckmb"],
                4: ["b4_alt", "b4_alp", "b4_calcium", "b4_magnesium", "b4_phosphate"]}
if FEATURE_SET.startswith("rich"):
    BASELINE_COLS.extend(FREE_EXTRA + ([] if FEATURE_SET == "rich_nounit" else UNIT_EXTRA))
    for _b, _cols in BUNDLE_EXTRA.items():
        BUNDLE_COLS[_b].extend(_cols)


class DropMaskingDDxEstimator:
    """
    Base Differential Diagnosis (DDx) estimator trained with random bundle drop-masking.
    Prevents the model from exploiting MIMIC-IV's informative missingness (MNAR) as a cheat code.
    """

    def __init__(self, n_augmentations: int = 4, random_state: int = 42, feature_cols: list | None = None,
                 extra_drop_groups: list | None = None):
        """feature_cols: optional subset of inputs (portability experiment).
        extra_drop_groups: optional lists of NON-bundle columns, each hidden at random (p=0.5 per row) in every
        augmented copy, so the model also learns to predict without them (portability experiment).
        Defaults reproduce the pre-registered estimator exactly (same RNG sequence)."""
        self.n_augmentations = n_augmentations
        self.extra_drop_groups = extra_drop_groups or []
        self.rng = np.random.default_rng(random_state)
        self.label_encoder = LabelEncoder()
        self.model = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_depth=6,
            random_state=random_state,
        )
        self.feature_cols = feature_cols or BASELINE_COLS + [c for cols in BUNDLE_COLS.values() for c in cols]

    def _bcols(self, cols):
        return [c for c in cols if c in self.feature_cols]

    def _apply_bundle_mask(self, X_df: pd.DataFrame, active_bundles: list[int]) -> np.ndarray:
        """Masks out any bundle not in active_bundles with NaN."""
        X_masked = X_df[self.feature_cols].copy()
        for b_id, cols in BUNDLE_COLS.items():
            if b_id not in active_bundles:
                X_masked[self._bcols(cols)] = np.nan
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
                X_copy.loc[drop_mask, self._bcols(cols)] = np.nan
            for grp in self.extra_drop_groups:
                drop_mask = self.rng.random(len(df)) < 0.5
                X_copy.loc[drop_mask, self._bcols(grp)] = np.nan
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
