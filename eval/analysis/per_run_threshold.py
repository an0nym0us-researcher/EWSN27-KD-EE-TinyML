"""
Threshold selection and dynamic (early-exit) accuracy for every run of the selected topology (Section 4.4-4.5).
Decision rules fixed before looking at any result:

  * per run r, sweep tau in {0.50, 0.55, ..., 0.90} on ITS OWN validation predictions (INT8 TFLite front/back);
  * tau*_r = smallest tau with validation system accuracy >= 90% (== minimum expected latency, because the
    final-exit share is non-decreasing in tau); if no tau reaches 90%, tau = 0.90 and the run is flagged;
  * accuracy-matched tau_r = grid tau whose validation system accuracy is closest to the run's own STATIC validation
    accuracy (every sample through the final exit), using no test data;
  * the test split is evaluated once per run, at tau*_r, at the matched tau_r, and statically;
  * weighted latency/energy reuse the per-path hardware measurements of the deployed Topology D
    (hardware/per_path_measurements.json: EE 47.64 ms / 1.67 mJ, final 86.26 ms / 3.00 mJ, static 74.60 ms / 2.59 mJ):
    they depend on the graph, not on the weights, so they are only valid if Topology D is the selected topology
    (checked and recorded below).
Calibration (--calibrate, the configuration reported in the paper): for each run, a single
temperature T_c is fitted on THAT run's validation early-exit outputs by minimising the negative log-likelihood over the
grid T_c in logspace(-0.5, 1.5, 400) (0.32 to 31.6); the early-exit logits are recovered from the INT8 TFLite softmax
output as log(p + 1e-7) (softmax is shift-invariant, so these are valid logits up to quantisation); the calibrated
confidence softmax(log(p + 1e-7) / T_c) replaces the raw one in the routing rule, for validation and test alike.
Predictions (argmax) are unchanged. Everything else, including the tau rule, is identical.
The deployed model is run 5 (fixed before training). Its full validation
sweep is also saved for Fig. 4.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np  # noqa: E402

from common.data import load_split  # noqa: E402
from common.export import front_back_probs, load_interpreter  # noqa: E402
from common.paths import results_dir  # noqa: E402

THRESHOLDS = [round(0.5 + 0.05 * k, 2) for k in range(9)]
FLOOR = 90.0
_PP = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hardware",
                                   "per_path_measurements.json")))["paths"]
HW = {k: (_PP[v]["latency_ms"], _PP[v]["energy_mJ"])
      for k, v in (("ee", "early_exit_path"), ("final", "final_exit_path"), ("static", "static"))}
DEPLOYED_RUN = 5


def fit_temperature(probs, y):
    logits = np.log(probs.astype(np.float64) + 1e-7)
    best = None
    for t in np.logspace(-0.5, 1.5, 400):
        z = logits / t
        z = z - z.max(1, keepdims=True)
        nll = -np.mean(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1)))
        if best is None or nll < best[1]:
            best = (float(t), nll)
    return best[0]


def apply_temperature(probs, t):
    if t == 1.0:
        return probs
    z = np.log(probs.astype(np.float64) + 1e-7) / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(1, keepdims=True)).astype(np.float32)


def ece_pct(probs, y, n_bins=10):
    conf, correct = probs.max(1), (probs.argmax(1) == y)
    edges, ece = np.linspace(0, 1, n_bins + 1), 0.0
    for i in range(n_bins):
        m = (conf >= edges[i]) & ((conf <= edges[i + 1]) if i == n_bins - 1 else (conf < edges[i + 1]))
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece * 100)


def system(front, back, y, tau):
    conf = front.max(1)
    pred = np.where(conf >= tau, front.argmax(1), back.argmax(1))
    share_final = float(np.mean(conf < tau) * 100)
    acc = float(np.mean(pred == y) * 100)
    lat = (1 - share_final / 100) * HW["ee"][0] + share_final / 100 * HW["final"][0]
    en = (1 - share_final / 100) * HW["ee"][1] + share_final / 100 * HW["final"][1]
    correct_ee = float(np.mean((conf >= tau) & (front.argmax(1) == y)) * 100)
    wrong_ee = float(np.mean((conf >= tau) & (front.argmax(1) != y)) * 100)
    correct_final = float(np.mean((conf < tau) & (back.argmax(1) == y)) * 100)
    wrong_final = float(np.mean((conf < tau) & (back.argmax(1) != y)) * 100)
    return {"acc": acc, "final_share": share_final, "lat_ms": lat, "energy_mJ": en,
            "speedup": HW["static"][0] / lat, "energy_red": HW["static"][1] / en,
            "dispatch": {"ee_ok": correct_ee, "ee_wrong": wrong_ee, "final_ok": correct_final, "final_wrong": wrong_final}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="60/20/20")
    ap.add_argument("--topology", default=None, help="default: the winner of analysis/select_topology.py")
    ap.add_argument("--kd", choices=["logit"], default="logit", help="KL of Eq. 1 (file tag)")
    ap.add_argument("--calibrate", action="store_true", help="temperature-scale the early exit (fitted on validation)")
    ap.add_argument("--max-runs", type=int, default=0, help="use runs 1..N only (default: every finished run)")
    args = ap.parse_args()
    tag = args.kd + ("_ts" if args.calibrate else "")
    tdir = "topologies"
    sel = json.load(open(os.path.join(results_dir(args.split, "analysis"), f"topology_selection_{args.kd}.json")))
    topo = args.topology or sel["winner"]
    _, _, Xv, Yv, Xt, Yt = load_split(args.split)
    yv, yt = Yv.argmax(1), Yt.argmax(1)
    runs = {}
    import glob
    run_ids = sorted(int(os.path.basename(os.path.dirname(f))) for f in glob.glob(os.path.join(results_dir(args.split, tdir, topo), "*", "result.json")))
    if args.max_runs:
        run_ids = [r for r in run_ids if r <= args.max_runs]
    for r in run_ids:
        d = results_dir(args.split, tdir, topo, str(r))
        fi, bi = load_interpreter(f"{d}/front_model.tflite"), load_interpreter(f"{d}/back_model.tflite")
        fv, bv = front_back_probs(fi, bi, Xv)
        t_c = fit_temperature(fv, yv) if args.calibrate else 1.0
        fv = apply_temperature(fv, t_c)
        static_val = float(np.mean(bv.argmax(1) == yv) * 100)
        sweep = [system(fv, bv, yv, t) for t in THRESHOLDS]
        ok = [t for t, s in zip(THRESHOLDS, sweep) if s["acc"] >= FLOOR]
        tau_star = min(ok) if ok else THRESHOLDS[-1]
        tau_match = min(zip(THRESHOLDS, sweep), key=lambda p: abs(p[1]["acc"] - static_val))[0]
        ft, bt = front_back_probs(fi, bi, Xt)  # single test pass per run
        ft = apply_temperature(ft, t_c)
        runs[str(r)] = {
            "temperature": t_c, "val_ece_pct": ece_pct(fv, yv), "test_ece_pct": ece_pct(ft, yt),
            "val_static_acc": static_val, "val_ee_only_acc": float(np.mean(fv.argmax(1) == yv) * 100),
            "val_sweep": dict(zip([str(t) for t in THRESHOLDS], sweep)),
            "tau_star": tau_star, "tau_star_reached_floor": bool(ok), "tau_matched": tau_match,
            "test_static_acc": float(np.mean(bt.argmax(1) == yt) * 100),
            "test_ee_only_acc": float(np.mean(ft.argmax(1) == yt) * 100),
            "test_at_tau_star": system(ft, bt, yt, tau_star),
            "test_at_tau_matched": system(ft, bt, yt, tau_match),
            "test_sweep": dict(zip([str(t) for t in THRESHOLDS], [system(ft, bt, yt, t) for t in THRESHOLDS])),
        }
        x = runs[str(r)]
        print(f"run {r}: tau*={tau_star} (floor {bool(ok)}) test dyn={x['test_at_tau_star']['acc']:.2f} "
              f"static={x['test_static_acc']:.2f} EE-only={x['test_ee_only_acc']:.2f} "
              f"final share={x['test_at_tau_star']['final_share']:.2f} matched tau={tau_match} "
              f"-> {x['test_at_tau_matched']['acc']:.2f}", flush=True)

    def ms(vals):
        a = np.array(vals, dtype=float)
        return {"mean": float(a.mean()), "std_ddof0": float(a.std()), "std_ddof1": float(a.std(ddof=1)), "values": a.tolist()}
    summary = {k: ms([runs[r][k] for r in runs]) for k in ("test_static_acc", "test_ee_only_acc", "val_static_acc", "val_ee_only_acc")}
    summary["tau_star"] = [runs[r]["tau_star"] for r in runs]
    summary["tau_matched"] = [runs[r]["tau_matched"] for r in runs]
    for key in ("test_at_tau_star", "test_at_tau_matched"):
        for m in ("acc", "final_share", "lat_ms", "energy_mJ", "speedup", "energy_red"):
            summary[f"{key}.{m}"] = ms([runs[r][key][m] for r in runs])
    out = {"split": args.split, "kd": args.kd, "calibrated": args.calibrate, "topology": topo, "hardware_numbers_valid": topo == "D", "deployed_run": DEPLOYED_RUN,
           "rules": __doc__, "runs": runs, "summary": summary}
    with open(os.path.join(results_dir(args.split, "analysis"), f"threshold_per_run_{tag}.json"), "w") as f:
        json.dump(out, f, indent=2)
    s = summary
    print(f"THRESHOLD {tag} T_c={[round(runs[r]['temperature'], 3) for r in runs]} test ECE "
          f"{[round(runs[r]['test_ece_pct'], 2) for r in runs]} topology {topo}: tau* {s['tau_star']} dyn test {s['test_at_tau_star.acc']['mean']:.2f} ± "
          f"{s['test_at_tau_star.acc']['std_ddof0']:.2f} static {s['test_static_acc']['mean']:.2f} ± {s['test_static_acc']['std_ddof0']:.2f} "
          f"speedup {s['test_at_tau_star.speedup']['mean']:.3f}x energy {s['test_at_tau_star.energy_red']['mean']:.3f}x "
          f"| matched {s['test_at_tau_matched.acc']['mean']:.2f} ({s['test_at_tau_matched.speedup']['mean']:.3f}x/"
          f"{s['test_at_tau_matched.energy_red']['mean']:.3f}x)", flush=True)


if __name__ == "__main__":
    main()
