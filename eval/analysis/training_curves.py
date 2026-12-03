"""
Final-exit training curves of the two-exit ablation runs (Section 4.6), parsed from the per-epoch validation
accuracy printed by Keras in the training logs (results/<split>/logs/ablation/*.log).

For every run: the best epoch of the final exit ("peak"), the final-exit accuracy at the epoch restored by early
stopping ("selected", the best early-exit epoch, i.e. the value reported in Table 2), the drop between both, and
whether the final exit falls below 90% after epoch 20. Writes analysis/training_curves.json.
usage: python analysis/training_curves.py [split]
"""
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.paths import results_dir  # noqa: E402

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "60/20/20"
LOGS = results_dir(SPLIT, "logs", "ablation")
ABL = results_dir(SPLIT, "ablation")
CMD = re.compile(r"train_ablation\.py --config (\S+) --run-id (\d+)(?: --omega-early (\S+))?")
NAMES = {"q_ee": "Config 3 (QAT+EE)", "kd_sym": "Config 4 (omega 1.0)", "kd_asym": "Config 5 (omega 1.5)",
         "float32": "Config 6 (no QAT)"}


def parse(path):
    txt = open(path, errors="replace").read()
    m = CMD.search(txt)
    if not m:
        return None
    epochs = [{k: float(v) for k, v in re.findall(r"(\w+): ([\d.e+-]+)", line)}
              for line in txt.splitlines() if " - val_" in line and "loss" in line]
    if not epochs or "val_back_model_accuracy" not in epochs[0]:
        return None
    return m.group(1), int(m.group(2)), m.group(3), epochs


def main():
    runs = {}
    for f in sorted(glob.glob(os.path.join(LOGS, "*.log"))):
        r = parse(f)
        if r is None:
            continue
        cfg, rid, om, ep = r
        res = os.path.join(ABL, f"{cfg}_{rid}.json")
        if not os.path.exists(res):
            continue
        if (cfg, rid) in runs and len(runs[(cfg, rid)]["epochs"]) >= len(ep):
            continue  # keep the complete log if a run was retried
        omega = json.load(open(res))["omega_early"]
        name = "Config 4 (omega 1.0)" if cfg == "omega" and abs(omega - 1.0) < 1e-6 else \
            f"omega {omega}" if cfg == "omega" else NAMES[cfg]
        runs[(cfg, rid)] = {"group": name, "epochs": ep, "reported_final": json.load(open(res))["validation_back_acc"] * 100}

    groups = {}
    per_run = []
    for (cfg, rid), r in runs.items():
        vf = [e["val_front_model_accuracy"] * 100 for e in r["epochs"]]
        vb = [e["val_back_model_accuracy"] * 100 for e in r["epochs"]]
        sel = int(np.argmax(vf))  # epoch restored by EarlyStopping(restore_best_weights) on the early exit
        pk = int(np.argmax(vb))
        row = {"config": cfg, "run_id": rid, "group": r["group"], "epochs": len(vb), "peak_final": vb[pk], "peak_epoch": pk + 1,
               "selected_epoch": sel + 1, "selected_final_log": vb[sel], "reported_final": r["reported_final"],
               "last_final": vb[-1], "dip_below_90_after_ep20": bool(len(vb) > 20 and min(vb[20:]) < 90)}
        per_run.append(row)
        groups.setdefault(r["group"], []).append(row)

    order = ["Config 3 (QAT+EE)", "Config 4 (omega 1.0)", "Config 5 (omega 1.5)", "omega 1.25", "omega 1.75", "omega 2.0",
             "Config 6 (no QAT)"]
    summary = {}
    for g in order:
        rs = groups.get(g, [])
        if not rs:
            continue
        summary[g] = {"n": len(rs),
                      "peak_final_mean": float(np.mean([x["peak_final"] for x in rs])),
                      "peak_epoch_median": float(np.median([x["peak_epoch"] for x in rs])),
                      "selected_final_mean": float(np.mean([x["reported_final"] for x in rs])),
                      "selected_final_median": float(np.median([x["reported_final"] for x in rs])),
                      "mean_drop_peak_to_selected": float(np.mean([x["peak_final"] - x["reported_final"] for x in rs])),
                      "runs_drop_gt_0_3": int(sum(x["peak_final"] - x["reported_final"] > 0.3 for x in rs)),
                      "runs_dip_below_90_after_ep20": int(sum(x["dip_below_90_after_ep20"] for x in rs)),
                      "runs_final_below_91": int(sum(x["reported_final"] < 91 for x in rs))}
        v = summary[g]
        print(f"{g:22s} n={v['n']:3d} peak {v['peak_final_mean']:.2f} (epoch {v['peak_epoch_median']:.0f}) selected "
              f"{v['selected_final_mean']:.2f} (median {v['selected_final_median']:.2f}) drop>0.3: {v['runs_drop_gt_0_3']} "
              f"dip<90: {v['runs_dip_below_90_after_ep20']} final<91: {v['runs_final_below_91']}")
    with open(os.path.join(results_dir(SPLIT, "analysis"), "training_curves.json"), "w") as f:
        json.dump({"configs": summary, "runs": sorted(per_run, key=lambda x: (x["config"], x["run_id"]))}, f, indent=1)


if __name__ == "__main__":
    main()
