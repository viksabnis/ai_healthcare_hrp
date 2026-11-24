"""Headroom diagnostics (exploratory, not pre-registered): is the ceiling the model, the online-learning choice, or the data/labels?
Prints aggregates only (no row-level data)."""
import os, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.environ.get("DDX_RESULTS", os.path.join(ROOT, "results")); os.makedirs(RES, exist_ok=True)
from src.pipeline import Pipeline
from src.ddx_estimator import DropMaskingDDxEstimator
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier, Perceptron, PassiveAggressiveClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

P = Pipeline(os.path.join(ROOT, "data", "mimiciv_cohort.csv"), os.path.join(ROOT, "data", "eicu_cohort.csv"), RES)
P.step_data()
F = DropMaskingDDxEstimator().feature_cols
enc = LabelEncoder().fit(P.mimic["syndrome_label"])
K = len(enc.classes_); OTHER = list(enc.classes_).index("Other")
tr, B, te = P.train, P.B, P.test
Xtr, ytr = tr[F].to_numpy(np.float32), enc.transform(tr.syndrome_label)
XB, yB = B[F].to_numpy(np.float32), enc.transform(B.syndrome_label)
Xte, yte = te[F].to_numpy(np.float32), enc.transform(te.syndrome_label)


def conformal(pB, yB, pT, yT, alpha=0.10):
    s = np.sort(1 - pB[np.arange(len(yB)), yB]); n = len(s)
    q = s[min(int(np.ceil((n + 1) * (1 - alpha))), n) - 1]
    sets = pT >= 1 - q
    return sets[np.arange(len(yT)), yT].mean(), sets.sum(1).mean()


def metrics(name, pB, pT, secs):
    top1 = (pT.argmax(1) == yte).mean()
    top3 = (np.argsort(-pT, 1)[:, :3] == yte[:, None]).any(1).mean()
    try: auc = roc_auc_score(yte, pT, multi_class="ovr", average="macro")
    except Exception: auc = np.nan
    cov, size = conformal(pB, yB, pT, yte)
    nonO = yte != OTHER
    return dict(model=name, top1=top1, top3=top3, macro_auc=auc, coverage=cov, set_size=size,
                top1_excl_Other=(pT[nonO].argmax(1) == yte[nonO]).mean(), fit_s=round(secs, 1))


lin = lambda clf: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), clf)
models = {
    "Perceptron (online, calibrated)": lin(CalibratedClassifierCV(Perceptron(max_iter=50, random_state=0), cv=3)),
    "Passive-Aggressive (online, calibrated)": lin(CalibratedClassifierCV(PassiveAggressiveClassifier(max_iter=50, random_state=0), cv=3)),
    "Online logistic (SGD)": lin(SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=50, random_state=0)),
    "Logistic regression": lin(LogisticRegression(max_iter=2000, C=1.0)),
    "MLP (2x128)": lin(MLPClassifier(hidden_layer_sizes=(128, 128), early_stopping=True, max_iter=200, random_state=0)),
    "Random forest": lin(RandomForestClassifier(n_estimators=400, min_samples_leaf=5, n_jobs=-1, random_state=0)),
    "HGB (current settings)": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_depth=6, random_state=0),
    "HGB (tuned: 600 it, early stop)": HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                                                                     l2_regularization=1.0, early_stopping=True, random_state=0),
}
rows = []
for name, m in models.items():
    t = time.time(); m.fit(Xtr, ytr)
    rows.append(metrics(name, m.predict_proba(XB), m.predict_proba(Xte), time.time() - t)); print(rows[-1], flush=True)

# Learning curve (HGB current) — does more data help?
lc = []
rng = np.random.default_rng(0)
for frac in [0.1, 0.25, 0.5, 1.0]:
    idx = rng.permutation(len(ytr))[: int(frac * len(ytr))]
    m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_depth=6, random_state=0).fit(Xtr[idx], ytr[idx])
    r = metrics(f"HGB {int(frac*100)}% train (n={len(idx)})", m.predict_proba(XB), m.predict_proba(Xte), 0); lc.append(r); print(r, flush=True)

# Label structure: how much error is 'Other'? per-class recall for the HGB current model
m = models["HGB (current settings)"]; pT = m.predict_proba(Xte); pred = pT.argmax(1)
cls = pd.DataFrame({"class": enc.classes_, "n_test": np.bincount(yte, minlength=K),
                    "recall": [(pred[yte == k] == k).mean() if (yte == k).any() else np.nan for k in range(K)]})
err = pred != yte
other_share = ((yte[err] == OTHER) | (pred[err] == OTHER)).mean()
# Chronological online learning: stream train by period with partial_fit vs batch (SGD logistic)
imp = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()).fit(Xtr)
sgd = SGDClassifier(loss="log_loss", alpha=1e-4, random_state=0)
for g in sorted(tr.anchor_year_group.unique()):
    msk = (tr.anchor_year_group == g).to_numpy()
    for _ in range(5): sgd.partial_fit(imp.transform(Xtr[msk]), ytr[msk], classes=np.arange(K))
stream = metrics("Online logistic, streamed chronologically (partial_fit)", sgd.predict_proba(imp.transform(XB)), sgd.predict_proba(imp.transform(Xte)), 0)

out = pd.DataFrame(rows + lc + [stream]).round(3)
print("\n", out.to_string(index=False))
print("\nPer-class recall (HGB current, full bundles):\n", cls.round(3).to_string(index=False))
print(f"\nShare of top-1 errors that involve 'Other' (true or predicted): {other_share:.3f}")
print(f"Majority-class top-1: {np.bincount(yte).max()/len(yte):.3f}")
out.to_csv(os.path.join(RES, "headroom_models.csv"), index=False); cls.to_csv(os.path.join(RES, "headroom_classes.csv"), index=False)
