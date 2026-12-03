"""
Table 2 and the omega_early sweep from the ablation runs (validation accuracy on the restored weights).
Produces the Table 2 rows for Configs 1-6, pairwise tests (Welch t-test, Mann-Whitney U, Cohen's d), the omega sweep
(values, Welch tests against the deployed 1.5 with Holm correction, Kruskal-Wallis across the five values, figure)
and analysis/ablation_stats.json.
"""

import glob
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import sys
import matplotlib
matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.paths import results_dir  # noqa: E402
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "60/20/20"
DIR = results_dir(SPLIT, "ablation")
HERE = results_dir(SPLIT, "analysis")
FIG = os.path.join(HERE, "omega_sweep.pdf")


def load(config, omega=None, max_run_id=None):
    front, back = [], []
    for p in sorted(glob.glob(os.path.join(DIR, "*.json"))):
        if not re.fullmatch(rf"{re.escape(config)}_\d+\.json", os.path.basename(p)):
            continue
        d = json.load(open(p))
        if omega is not None and abs(d["omega_early"] - omega) > 1e-6:
            continue
        if max_run_id is not None and d["run_id"] > max_run_id:
            continue
        if d.get("validation_front_acc") is not None:
            front.append(d["validation_front_acc"] * 100)
        back.append(d["validation_back_acc"] * 100)
    return np.array(front), np.array(back)


def cat(*arrs):
    return np.concatenate([a for a in arrs if len(a)]) if any(len(a) for a in arrs) else np.array([])


def summary(a):
    return {"n": int(len(a)), "mean": float(np.mean(a)) if len(a) else None, "std": float(np.std(a)) if len(a) else None}


def compare(a, b):
    """a minus b. Welch t-test and Mann-Whitney U, both two-sided, and Cohen's d."""
    if len(a) < 2 or len(b) < 2:
        return None
    t, p = stats.ttest_ind(a, b, equal_var=False)
    u, up = stats.mannwhitneyu(a, b, alternative="two-sided")
    pooled = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return {"diff_pp": float(np.mean(a) - np.mean(b)), "welch_t": float(t), "welch_p": float(p),
            "mannwhitney_p": float(up), "cohens_d": float((np.mean(a) - np.mean(b)) / pooled) if pooled > 0 else None,
            "n_a": int(len(a)), "n_b": int(len(b))}


def fmt(a):
    if len(a) == 0:
        return "n/a"
    return f"{np.mean(a):.2f} +/- {np.std(a):.2f} (n={len(a)})"


def main():
    c1_f, c1_b = load("q")
    c2_f, c2_b = load("q_kd_logit")  # Config 2: single exit, KL of Eq. 1
    c3_f, c3_b = load("q_ee")
    sym_f, sym_b = load("kd_sym")
    om10_f, om10_b = load("omega", omega=1.0)
    c4_f, c4_b = cat(sym_f, om10_f), cat(sym_b, om10_b)
    c5_f, c5_b = load("kd_asym")
    c6_f, c6_b = load("float32")

    print("=== Table 2 rows (validation accuracy, restored best weights) ===")
    rows = {
        "Config 1 QAT": (None, c1_b), "Config 2 QAT+KD": (None, c2_b), "Config 3 QAT+EE": (c3_f, c3_b),
        "Config 4 QAT+EE+KD sym": (c4_f, c4_b), "Config 5 QAT+EE+KD asym": (c5_f, c5_b),
        "Config 6 EE+KD asym, no QAT": (c6_f, c6_b),
    }
    for name, (f, b) in rows.items():
        print(f"{name:30s} early: {fmt(f) if f is not None else 'N/A':26s} final: {fmt(b)}")

    tests = {
        "early_5_vs_4_asym_minus_sym": compare(c5_f, c4_f),
        "early_5_vs_3_asym_minus_noKD": compare(c5_f, c3_f),
        "early_4_vs_3_sym_minus_noKD": compare(c4_f, c3_f),
        "final_2_vs_1_KD_on_static": compare(c2_b, c1_b),
        "final_3_vs_1_EE_cost_without_KD": compare(c3_b, c1_b),
        "final_5_vs_4_asym_minus_sym": compare(c5_b, c4_b),
        "final_5_vs_3_asym_minus_noKD": compare(c5_b, c3_b),
        "final_4_vs_3_sym_minus_noKD": compare(c4_b, c3_b),
        "final_5_vs_1_branchy_minus_static": compare(c5_b, c1_b),
        "early_6_vs_5_noQAT_minus_QAT": compare(c6_f, c5_f),
        "final_6_vs_5_noQAT_minus_QAT": compare(c6_b, c5_b),
    }
    print("\n=== Pairwise tests (first minus second; Welch and Mann-Whitney two-sided) ===")
    for k, v in tests.items():
        if v:
            print(f"{k:38s} diff={v['diff_pp']:+.2f}pp  Welch p={v['welch_p']:.3f}  MW p={v['mannwhitney_p']:.3f}  d={v['cohens_d']:.2f}  (n={v['n_a']} vs {v['n_b']})")
        else:
            print(f"{k:38s} n/a (not enough runs yet)")

    sweep_f = {1.0: c4_f, 1.25: load("omega", omega=1.25)[0], 1.5: c5_f, 1.75: load("omega", omega=1.75)[0], 2.0: load("omega", omega=2.0)[0]}
    sweep_b = {1.0: c4_b, 1.25: load("omega", omega=1.25)[1], 1.5: c5_b, 1.75: load("omega", omega=1.75)[1], 2.0: load("omega", omega=2.0)[1]}
    print("\n=== omega_early sweep ===")
    for om in sweep_f:
        print(f"omega={om:.2f}: early {fmt(sweep_f[om])}   final {fmt(sweep_b[om])}")
    sweep_tests = {}
    print("vs deployed omega=1.5 (Welch two-sided):")
    for om in sweep_f:
        if om == 1.5:
            continue
        e, f = compare(sweep_f[om], c5_f), compare(sweep_b[om], c5_b)
        sweep_tests[om] = {"early": e, "final": f}
        if e and f:
            print(f"  omega={om:.2f}: early {e['diff_pp']:+.2f}pp (p={e['welch_p']:.3f})   final {f['diff_pp']:+.2f}pp (p={f['welch_p']:.3f})")

    # Holm correction over the four comparisons against omega = 1.5, and a Kruskal-Wallis test across all five omegas.
    for exit_ in ("early", "final"):
        ps = sorted(((sweep_tests[o][exit_]["welch_p"], o) for o in sweep_tests
                     if not isinstance(o, str) and sweep_tests[o][exit_]), key=lambda x: x[0])
        m = len(ps)
        running = 0.0
        for k, (pv, o) in enumerate(ps):
            running = max(running, min(1.0, (m - k) * pv))
            sweep_tests[o][exit_]["welch_p_holm"] = running
        groups = [sweep_f[o] if exit_ == "early" else sweep_b[o] for o in sweep_f if len(sweep_f[o]) > 1]
        kw = stats.kruskal(*groups)
        sweep_tests[f"kruskal_{exit_}"] = {"H": float(kw.statistic), "p": float(kw.pvalue)}
        print(f"Kruskal-Wallis across omegas ({exit_}): H={kw.statistic:.2f} p={kw.pvalue:.3f}; Holm p vs 1.5: "
              + ", ".join(f"{o}: {sweep_tests[o][exit_]['welch_p_holm']:.3f}" for _, o in ps))
    vals = [om for om in sweep_f if len(sweep_f[om])]
    if vals:
        mf = [np.mean(sweep_f[o]) for o in vals]; sf = [np.std(sweep_f[o]) for o in vals]
        mb = [np.mean(sweep_b[o]) for o in vals]; sb = [np.std(sweep_b[o]) for o in vals]
        plt.rcParams.update({"font.size": 11, "font.family": "sans-serif"})
        fig, ax1 = plt.subplots(figsize=(7, 5))
        ce, cf = "#1f77b4", "#2ca02c"
        ax1.errorbar(vals, mf, yerr=sf, marker="o", capsize=4, color=ce, linewidth=2, label="Early-exit accuracy")
        ax1.set_xlabel(r"$\omega_{early}$", weight="bold")
        ax1.set_ylabel("Early-exit validation accuracy (%)", color=ce, weight="bold")
        ax1.tick_params(axis="y", labelcolor=ce)
        ax2 = ax1.twinx()
        ax2.errorbar(vals, mb, yerr=sb, marker="s", capsize=4, color=cf, linewidth=2, linestyle="--", label="Final-exit accuracy")
        ax2.set_ylabel("Final-exit validation accuracy (%)", color=cf, weight="bold")
        ax2.tick_params(axis="y", labelcolor=cf)
        ax1.axvline(1.5, color="#d62728", linestyle=":", alpha=0.7)
        h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="lower center", frameon=True, edgecolor="black")
        ax1.set_title(r"Sensitivity to Asymmetric Weight $\omega_{early}$", fontsize=13, weight="bold")
        ax1.grid(True, linestyle=":", alpha=0.6)
        fig.tight_layout()
        plt.savefig(FIG)
        print(f"\nSaved {FIG}")

    out = {
        "table2": {k: {"early": summary(f) if f is not None else None, "final": summary(b)} for k, (f, b) in rows.items()},
        "tests": tests,
        "omega_sweep": {str(o): {"early": summary(sweep_f[o]), "final": summary(sweep_b[o])} for o in sweep_f},
        "omega_sweep_vs_deployed_1_5": {str(o): v for o, v in sweep_tests.items()},
    }
    with open(os.path.join(HERE, "ablation_stats.json"), "w") as fp:
        json.dump(out, fp, indent=2)
    print("ANALYSIS ablation stats saved to", os.path.join(HERE, "ablation_stats.json"))


if __name__ == "__main__":
    main()
