"""
Topology selection and Table 1: rank the four topologies by mean VALIDATION early-exit accuracy over their runs and
report the test accuracy of all candidates without using it for the decision. Mean and std use numpy defaults (ddof=0).
Flash = front + back INT8 TFLite model size, peak RAM = the larger of the two per-model arena estimates.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.paths import results_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="60/20/20")
    ap.add_argument("--kd", choices=["logit"], default="logit", help="KL of Eq. 1 (file tag)")
    args = ap.parse_args()
    tdir = "topologies"
    base = results_dir(args.split, tdir)
    rows = []
    for t in "ABCD":
        runs = [json.load(open(f)) for f in sorted(glob.glob(f"{base}/{t}/*/result.json"))]
        if not runs:
            continue
        r = {"topology": t, "n_runs": len(runs), "params": runs[0]["params"],
             "flash_kb": float(np.mean([(x["memory"]["front_model"]["flash_bytes"] + x["memory"]["back_model"]["flash_bytes"]) / 1024 for x in runs])),
             "peak_ram_kb": float(np.mean([max(x["memory"]["front_model"]["ram_bytes"], x["memory"]["back_model"]["ram_bytes"]) / 1024 for x in runs]))}
        for split in ("train", "val", "test"):
            for exit_ in ("front", "back"):
                v = np.array([x[f"{split}_{exit_}_acc"] for x in runs]) * 100
                r[f"{split}_{exit_}_mean"], r[f"{split}_{exit_}_std"] = float(v.mean()), float(v.std())
                r[f"{split}_{exit_}_values"] = v.tolist()
        rows.append(r)
    winner = max(rows, key=lambda r: r["val_front_mean"])
    print(f"{'Topology':<9}{'n':>3}{'Params':>8}{'Flash KB':>10}{'RAM KB':>8}  {'Val EE':>14}  {'Val final':>14}  {'Test EE':>14}  {'Test final':>14}")
    for r in rows:
        print(f"{r['topology']:<9}{r['n_runs']:>3}{r['params']:>8}{r['flash_kb']:>10.1f}{r['peak_ram_kb']:>8.1f}  "
              f"{r['val_front_mean']:6.2f} ± {r['val_front_std']:4.2f}  {r['val_back_mean']:6.2f} ± {r['val_back_std']:4.2f}  "
              f"{r['test_front_mean']:6.2f} ± {r['test_front_std']:4.2f}  {r['test_back_mean']:6.2f} ± {r['test_back_std']:4.2f}")
    print(f"ANALYSIS topology selection: winner {winner['topology']} (highest validation EE accuracy "
          f"{winner['val_front_mean']:.2f} ± {winner['val_front_std']:.2f})")
    out = {"split": args.split, "selection_criterion": "max mean validation early-exit accuracy", "winner": winner["topology"],
           "candidates": rows}
    out["kd"] = args.kd
    with open(os.path.join(results_dir(args.split, "analysis"), f"topology_selection_{args.kd}.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
