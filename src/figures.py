"""
Publication figures, built ONLY from aggregate tables in results/ (no patient-level data).
Sized for ACM sigconf: single column 3.33 in, full width 7.0 in. Writes PDF (for LaTeX) and PNG (for slides).

    python -m src.figures            # from the project root
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COL, FULL = 3.33, 7.0
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
C = {"blue": "#3b6fa0", "orange": "#d4793a", "green": "#4c9a5f", "grey": "#9a9a9a", "red": "#b8423a", "purple": "#7a5aa6"}


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)


def fig_disentangle(R, out):
    d = pd.read_csv(os.path.join(R, "disentangle_coverage.csv"), index_col=0)
    lin = [s for s in d.states.unique() if str(s).startswith("LinUCB")][0]
    sub = pd.concat([d.iloc[:2], d[d.states == lin]])
    labels = ["Random\nstates\ncalib.\nwindow", "Random\nstates\ntest\nwindow", "Policy\nstates\ncalib.\nwindow",
              "Policy\nstates\ntest\nwindow", "Fix:\nper-stage\ncutoff", "Fix:\npolicy\nre-check"]
    cols = [C["blue"], C["blue"], C["orange"], C["orange"], C["grey"], C["green"]]
    fig, ax = plt.subplots(figsize=(COL, 2.05))
    err = np.vstack([sub.coverage - sub.ci_lo, sub.ci_hi - sub.coverage])
    ax.bar(range(6), sub.coverage, yerr=err, capsize=2, color=cols, width=0.68, error_kw={"lw": 0.7})
    ax.axhline(0.90, ls="--", c="k", lw=0.8); ax.text(3.5, 0.904, "target (0.90)", fontsize=6, ha="center", va="bottom")
    ax.set_ylim(0.82, 0.94); ax.set_xticks(range(6)); ax.set_xticklabels(labels, fontsize=5.8)
    ax.set_ylabel("Coverage (95% CI)")
    _save(fig, out, "fig_disentangle")


def fig_frontier(R, out):
    fr = pd.read_csv(os.path.join(R, "frontier_test.csv"), index_col=0)
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    styles = {"Cheapest-first": ("s-", C["blue"], "Cheapest-first (k sweep)", {}),
              "Shapley-per-dollar": ("^--", C["green"], "Shapley-per-dollar (identical ranking)", {"mfc": "none", "ms": 5}),
              "LinUCB": ("o-", C["orange"], "LinUCB (λ sweep)", {})}
    for fam, (mk, col, lab, kw) in styles.items():
        d = fr[fr.family == fam].sort_values("cost")
        if len(d):
            ax.plot(d.cost, d.top3, mk, color=col, lw=1, label=lab, **({"ms": 3} | kw))
    seeds = fr[fr.family.astype(str).str.startswith("LinUCB seeds")]
    ax.scatter(seeds.cost, seeds.top3, marker="x", s=14, c="k", lw=0.8, label="LinUCB λ*, 5 seeds", zorder=5)
    short = {"No labs": "no labs", "Chem/Heme only": "Chem/Heme", "Chem/Heme → Gas/Lactate": "+Gas/Lactate", "All bundles": "all"}
    offs = {"No labs": (6, -3), "Chem/Heme only": (-14, 14), "Chem/Heme → Gas/Lactate": (-38, 12), "All bundles": (-14, -10)}
    for _, r in fr[fr.family == "fixed"].iterrows():
        ax.scatter(r.cost, r.top3, marker="*", s=40, c=C["purple"], zorder=6)
        kw = {"arrowprops": {"arrowstyle": "-", "lw": 0.5, "color": "#555"}} if r.param in ("Chem/Heme only", "Chem/Heme → Gas/Lactate") else {}
        ax.annotate(short.get(r.param, r.param), (r.cost, r.top3), xytext=offs.get(r.param, (4, -6)), textcoords="offset points", fontsize=6, **kw)
    ax.set_xlabel("Mean lab cost per patient ($)"); ax.set_ylabel("Top-3 recall")
    ax.legend(loc="lower right", frameon=False)
    _save(fig, out, "fig_frontier")


def fig_label_budget(R, out):
    s = pd.read_csv(os.path.join(R, "label_budget_summary.csv"), index_col=0)
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    style = {"group_balanced": (C["green"], "Group-balanced"), "random": (C["blue"], "Random"),
             "hybrid": (C["grey"], "Hybrid (invalid)"), "uncertainty": (C["red"], "Most-uncertain (invalid)")}
    for k, (col, lab) in style.items():
        d = s[s.strategy == k].sort_values("budget")
        ax.plot(d.budget, d.worst_mean, "o-", ms=3, lw=1, color=col, label=lab)
        ax.fill_between(d.budget, d.worst_p10, d.worst_p90, color=col, alpha=0.12, lw=0)
    ax.axhline(0.90, ls="--", c="k", lw=0.8)
    ax.set_xlabel("Local labelled cases at new hospital"); ax.set_ylabel("Worst-group coverage")
    ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.95, edgecolor="none", fontsize=6)
    _save(fig, out, "fig_label_budget")


def fig_bundle_shapley(R, out):
    s = pd.read_csv(os.path.join(R, "xai_bundle_shapley_summary.csv"), index_col=0)
    ins = pd.read_csv(os.path.join(R, "xai_insertion_curves.csv"), index_col=0)
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.1), gridspec_kw={"width_ratios": [1.35, 1]})
    order = ["Chem/Heme", "Gas/Lactate", "Cardiac/Hepatic", "Metabolic/GI"]
    groups = [("MIMIC test", "MIMIC test", C["blue"]), ("eICU", "eICU", C["orange"]),
              ("MIMIC test", "Black", "#7aa0c4"), ("eICU", "Black", "#e3a87c")]
    w = 0.2
    for j, (site, grp, col) in enumerate(groups):
        d = s[(s.site == site) & (s.group == grp)].set_index("bundle").reindex(order)
        lab = f"{site}" if grp == site else f"{site} — Black"
        ax[0].bar(np.arange(4) + (j - 1.5) * w, d.narrowing_per_100usd, w, color=col, label=lab)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels([f"{b}\n(${c})" for b, c in zip(order, [15, 35, 65, 90])])
    ax[0].set_ylabel("Differential narrowing\nper $100 (labels)"); ax[0].legend(frameon=False, ncol=2)
    ax[0].set_title("(a) Exact bundle Shapley: what each test buys", loc="left")
    d = ins[ins.metric == "ptrue"]
    for name, col, ls, short in [("Shapley order", C["green"], "-", "Shapley"), ("random order (mean of 24)", C["grey"], "--", "Random"), ("reverse Shapley order", C["red"], ":", "Reverse")]:
        dd = d[d.order == name]
        ax[1].plot(dd.bundles_revealed, dd.value, ls, marker="o", ms=3, lw=1.1, color=col, label=short)
    ax[1].set_xlabel("Bundles revealed (real lab values)"); ax[1].set_ylabel("P(true syndrome)")
    ax[1].set_title("(b) Faithful to data: insertion curves", loc="left")
    ax[1].set_xticks(range(5)); ax[1].legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="none", fontsize=6)
    plt.tight_layout()
    _save(fig, out, "fig_bundle_shapley")


def fig_site_shift(R, out, summary_json=None):
    t = pd.read_csv(os.path.join(R, "xai_site_shift_shapley.csv"), index_col=0)
    import json
    with open(os.path.join(R, "summary.json")) as f:
        js = json.load(f)["xai"]["site_shift"]
    rows = list(t.itertuples()) + [type("r", (), {"group": "Residual (labels / concept)", "contribution": js["residual"], "ci_lo": np.nan, "ci_hi": np.nan})()]
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    y = np.arange(len(rows))
    vals = [r.contribution for r in rows]
    cols = [C["red"] if v < 0 else C["green"] for v in vals]; cols[-1] = C["grey"]
    ax.barh(y, vals, color=cols, height=0.6)
    for i, r in enumerate(rows[:-1]):
        ax.plot([r.ci_lo, r.ci_hi], [i, i], c="k", lw=0.7)
    ax.set_yticks(y); ax.set_yticklabels([r.group for r in rows]); ax.axvline(0, c="k", lw=0.6)
    ax.set_xlabel(f"Contribution to coverage change (total {js['total_gap']:+.3f})")
    _save(fig, out, "fig_site_shift")


def fig_headroom(R, out):
    """Exploratory: (a) model family barely matters; (b) richer inputs shorten lists but travel worse."""
    hm = pd.read_csv(os.path.join(R, "headroom_models.csv"))
    keep = ["Perceptron (online, calibrated)", "Passive-Aggressive (online, calibrated)", "Online logistic (SGD)",
            "Logistic regression", "MLP (2x128)", "Random forest", "HGB (current settings)", "HGB (tuned: 600 it, early stop)"]
    short = ["Percep-\ntron", "Passive-\naggr.", "Online\nlog.", "Logistic", "Neural\nnet", "Random\nforest", "Boosted\ntrees", "Boosted\n(tuned)"]
    hm = hm.set_index("model").loc[keep]
    cmp_ = pd.read_csv(os.path.join(R, "feature_set_comparison.csv"), index_col=0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.3), gridspec_kw={"width_ratios": [1.45, 1]})
    cols = [C["grey"]] * 3 + [C["blue"]] * 5
    a.bar(range(len(keep)), hm.top1, color=cols, width=0.72)
    a.set_xticks(range(len(keep))); a.set_xticklabels(short, fontsize=5.8)
    a.set_ylim(0.3, 0.65); a.set_ylabel("Top-1 accuracy (all tests)")
    a.set_title("(a) Same inputs: the learner barely matters (grey = online)")
    for i, v in enumerate(hm.top1):
        a.text(i, v + 0.006, f"{v:.2f}", ha="center", fontsize=5.8)
    labs = ["Base", "Bedside+", "+ICU type"]
    x = np.arange(3)
    lst = cmp_.loc["list_len_all_tests"].astype(float).values
    eic = cmp_.loc["eicu_coverage_full_bundle"].astype(float).values
    b.bar(x - 0.18, lst, 0.34, color=C["blue"], label="List length, MIMIC (left)")
    b.set_ylim(0, 6.0); b.set_ylabel("Diagnoses on the list")
    for i, v in enumerate(lst):
        b.text(i - 0.18, v - 0.35, f"{v:.2f}", ha="center", va="top", color="white", fontweight="bold", fontsize=6)
    b2 = b.twinx(); b2.grid(False)
    b2.plot(x + 0.18, eic, "o-", color=C["red"], label="Coverage at eICU (right)")
    b2.axhline(0.90, ls="--", c="k", lw=0.7); b2.set_ylim(0.60, 1.0); b2.set_ylabel("Coverage at new hospital")
    b2.text(-0.45, 0.906, "target 0.90", ha="left", fontsize=6); b.set_xlim(-0.5, 2.55)
    for i, v in enumerate(eic):
        b2.text(i + 0.18, v + 0.015, f"{v:.2f}", ha="center", color=C["red"], fontsize=6)
    b2.spines["right"].set_visible(True)
    b.set_xticks(x); b.set_xticklabels(labs)
    b.set_title("(b) Richer inputs: shorter lists, worse portability")
    h1, l1 = b.get_legend_handles_labels(); h2, l2 = b2.get_legend_handles_labels()
    b.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False)
    fig.tight_layout()
    _save(fig, out, "fig_headroom")


def main(results_dir="results"):
    out = os.path.join(results_dir, "figures")
    for f in (fig_disentangle, fig_frontier, fig_label_budget, fig_bundle_shapley, fig_site_shift, fig_headroom):
        try:
            f(results_dir, out); print("wrote", f.__name__)
        except (FileNotFoundError, KeyError) as e:
            print("skipped", f.__name__, "-", e)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
