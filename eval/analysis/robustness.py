"""
Section 4.4 analyses on the deployed model (selected topology, run 5) and the held-out test split:

  ECE                10 equal-width bins over the (optionally calibrated) max softmax of the early exit
  signal-power proxy mean squared I/Q amplitude per sample, quintiles over the five protocol classes (Noise excluded)
  OOD                A: Gaussian degradation at 0, 0.25, 0.5, 1, 2, 4 x signal std on the real classes
                     (rng default_rng(0)); B: 2,000 uniform-noise inputs, share with confidence >= 0.7
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common.data import CLASSES, load_split  # noqa: E402
from common.export import load_interpreter, predict_tflite  # noqa: E402
from common.paths import results_dir  # noqa: E402

NOISE_CLASS_IDX = 5


CAL_T = 1.0


def ee_probs(front_interp, X):
    outputs = predict_tflite(front_interp, X, 32)
    p = outputs[0] if outputs[0].ndim == 2 and outputs[0].shape[1] < 100 else outputs[1]
    if CAL_T != 1.0:
        z = np.log(p.astype(np.float64) + 1e-7) / CAL_T
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        p = (e / e.sum(1, keepdims=True)).astype(np.float32)
    return p


def expected_calibration_error(confidences, correct, n_bins=10):
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_stats = []
    n = len(confidences)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(np.sum(mask))
        if count == 0:
            bin_stats.append({"lo": float(lo), "hi": float(hi), "count": 0, "avg_confidence": None, "accuracy": None})
            continue
        avg_conf = float(np.mean(confidences[mask]))
        acc = float(np.mean(correct[mask]))
        ece += (count / n) * abs(avg_conf - acc)
        bin_stats.append({"lo": float(lo), "hi": float(hi), "count": count, "avg_confidence": avg_conf, "accuracy": acc})
    return float(ece), bin_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="60/20/20")
    ap.add_argument("--run", type=int, default=5)
    ap.add_argument("--kd", choices=["logit"], default="logit", help="KL of Eq. 1 (file tag)")
    ap.add_argument("--calibrate", action="store_true",
                    help="apply the run's validation-fitted early-exit temperature (analysis/per_run_threshold.py --calibrate)")
    args = ap.parse_args()
    tag = args.kd + ("_ts" if args.calibrate else "")
    out_dir = results_dir(args.split, "analysis")
    topo = json.load(open(os.path.join(out_dir, f"topology_selection_{args.kd}.json")))["winner"]
    d = results_dir(args.split, "topologies", topo, str(args.run))
    front_interp = load_interpreter(f"{d}/front_model.tflite")
    t_c = 1.0
    if args.calibrate:
        t_c = json.load(open(os.path.join(out_dir, f"threshold_per_run_{tag}.json")))["runs"][str(args.run)]["temperature"]
    global CAL_T
    CAL_T = t_c
    _, _, _, _, X_test, X_test_label = load_split(args.split)
    true_idx_all = np.argmax(X_test_label, axis=1)

    # ---------------- ECE
    front_probs = ee_probs(front_interp, X_test)
    confidences_all = np.max(front_probs, axis=1)
    correct_all = (np.argmax(front_probs, axis=1) == true_idx_all)
    ece, bin_stats = expected_calibration_error(confidences_all, correct_all.astype(np.float64), n_bins=10)
    calib = {"n_test": int(len(X_test)), "overall_accuracy_pct": float(np.mean(correct_all)) * 100, "ece": ece,
             "ece_pct_points": ece * 100, "bins": bin_stats}

    # ---------------- signal-power proxy
    power_proxy_all = np.mean(X_test.astype(np.float64) ** 2, axis=(1, 2))
    real = true_idx_all != NOISE_CLASS_IDX
    power_proxy, confidences, correct = power_proxy_all[real], confidences_all[real], correct_all[real]
    n_bins = 5
    quantile_edges = np.quantile(power_proxy, np.linspace(0, 1, n_bins + 1))
    bin_idx = np.digitize(power_proxy, quantile_edges[1:-1])
    quint = []
    for b in range(n_bins):
        mask = bin_idx == b
        quint.append({"quintile": b + 1, "power_lo": float(quantile_edges[b]), "power_hi": float(quantile_edges[b + 1]),
                      "n": int(np.sum(mask)), "ee_accuracy_pct": float(np.mean(correct[mask])) * 100,
                      "mean_confidence_pct": float(np.mean(confidences[mask])) * 100})

    # ---------------- OOD
    X_real = X_test[real]
    true_idx_real = true_idx_all[real]
    sample_power = np.mean(X_real.astype(np.float64) ** 2)
    base_noise_std = float(np.sqrt(sample_power))
    rng = np.random.default_rng(0)
    degradation_rows = []
    for level in [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]:
        if level == 0.0:
            X_perturbed = X_real
        else:
            noise = rng.normal(0, level * base_noise_std, size=X_real.shape).astype(np.float32)
            X_perturbed = (X_real + noise).astype(np.float32)
        probs = ee_probs(front_interp, X_perturbed)
        degradation_rows.append({"noise_level_x_signal_std": level,
                                 "ee_accuracy_pct": float(np.mean(np.argmax(probs, axis=1) == true_idx_real)) * 100,
                                 "mean_confidence_pct": float(np.mean(np.max(probs, axis=1))) * 100})
    amp = float(np.max(np.abs(X_real)))
    X_ood = rng.uniform(-amp, amp, size=(2000,) + X_real.shape[1:]).astype(np.float32)
    probs_ood = ee_probs(front_interp, X_ood)
    conf_ood = np.max(probs_ood, axis=1)
    ood = {"probe_a_degradation": degradation_rows,
           "probe_b_structurally_ood": {"n_samples": 2000, "mean_confidence_pct": float(np.mean(conf_ood)) * 100,
                                        "pct_would_early_exit_at_tau_0.7": float(np.mean(conf_ood >= 0.7)) * 100,
                                        "predicted_class_distribution": dict(zip(CLASSES, np.bincount(np.argmax(probs_ood, 1), minlength=6).tolist()))}}

    res = {"split": args.split, "kd": args.kd, "calibrated": args.calibrate, "temperature": t_c, "topology": topo, "run": args.run, "calibration": calib,
           "signal_power_proxy": {"note": "signal-power proxy, not SNR; Noise class excluded", "quintiles": quint}, "ood": ood}
    with open(os.path.join(out_dir, f"robustness_{tag}.json"), "w") as f:
        json.dump(res, f, indent=2)

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    xs = [(b["lo"] + b["hi"]) / 2 for b in bin_stats if b["count"]]
    axs[0].plot([0, 1], [0, 1], "--", color="gray")
    axs[0].bar(xs, [b["accuracy"] for b in bin_stats if b["count"]], width=0.08, edgecolor="black")
    axs[0].set_title(f"Reliability (ECE = {ece*100:.2f} pp)")
    axs[1].plot([q["quintile"] for q in quint], [q["ee_accuracy_pct"] for q in quint], "o-", label="EE accuracy")
    axs[1].plot([q["quintile"] for q in quint], [q["mean_confidence_pct"] for q in quint], "s--", label="EE confidence")
    axs[1].set_title("Signal-power proxy quintiles"); axs[1].legend()
    lv = [r["noise_level_x_signal_std"] for r in degradation_rows]
    axs[2].plot(lv, [r["ee_accuracy_pct"] for r in degradation_rows], "o-", label="EE accuracy")
    axs[2].plot(lv, [r["mean_confidence_pct"] for r in degradation_rows], "s--", label="EE confidence")
    axs[2].axhline(ood["probe_b_structurally_ood"]["mean_confidence_pct"], color="gray", ls=":", label="uniform-noise confidence")
    axs[2].set_title("Gaussian degradation"); axs[2].legend()
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"robustness_{tag}.pdf"))

    print(f"ANALYSIS robustness {tag} T_c={t_c:.3f} ({topo} run {args.run}): ECE {ece*100:.2f} pp | quintile EE acc "
          f"{[round(q['ee_accuracy_pct'], 1) for q in quint]} conf {[round(q['mean_confidence_pct'], 1) for q in quint]} | "
          f"degradation acc {[round(r['ee_accuracy_pct'], 1) for r in degradation_rows]} conf "
          f"{[round(r['mean_confidence_pct'], 1) for r in degradation_rows]} | uniform noise conf "
          f"{ood['probe_b_structurally_ood']['mean_confidence_pct']:.1f}% early-exit {ood['probe_b_structurally_ood']['pct_would_early_exit_at_tau_0.7']:.1f}%",
          flush=True)


if __name__ == "__main__":
    main()
