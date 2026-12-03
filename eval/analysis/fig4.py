"""
Fig. 4: accuracy-latency trade-off and dispatch distribution across tau on the VALIDATION split, deployed run.
The latency curve is the expected on-device latency from the per-path Arduino measurements weighted by the routing
share. Data come from analysis/threshold_per_run_<tag>.json.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common.paths import results_dir  # noqa: E402

split = sys.argv[1] if len(sys.argv) > 1 else "60/20/20"
kd = sys.argv[2] if len(sys.argv) > 2 else "logit"
d = results_dir(split, "analysis")
tr = json.load(open(os.path.join(d, f"threshold_per_run_{kd}.json")))
run = tr["runs"][str(tr["deployed_run"])]
taus = sorted(float(t) for t in run["val_sweep"])
sw = [run["val_sweep"][str(t)] for t in taus]
thresholds = np.array(taus)
results_accuracy = [s["acc"] for s in sw]
results_latency = [s["lat_ms"] for s in sw]
pct_f_ok = np.array([s["dispatch"]["ee_ok"] for s in sw])
pct_f_bad = np.array([s["dispatch"]["ee_wrong"] for s in sw])
pct_b_ok = np.array([s["dispatch"]["final_ok"] for s in sw])
pct_b_bad = np.array([s["dispatch"]["final_wrong"] for s in sw])

plt.rcParams.update({'font.size': 11, 'font.family': 'sans-serif'})
fig, (ax1, ax3) = plt.subplots(2, 1, figsize=(9, 8), sharex=True, gridspec_kw={'height_ratios': [1, 1.2]})
ax1.set_ylabel('System Accuracy (%)', color='black', weight='medium')
line1 = ax1.plot(thresholds, results_accuracy, color='#1f77b4', marker='o', linestyle='-', linewidth=2, label='Accuracy')
ax1.grid(True, linestyle=':', alpha=0.7)
ax2 = ax1.twinx()
ax2.set_ylabel('Expected latency on device (ms)', color='black', weight='medium')
line2 = ax2.plot(thresholds, results_latency, color='#d62728', marker='s', linestyle='--', linewidth=2, label='Latency')
ax1.set_title('Early Exit System Performance Analysis (Validation Sweep)', fontsize=14, weight='bold', pad=15)
lines = line1 + line2
ax1.legend(lines, [l.get_label() for l in lines], loc='upper left', frameon=True, edgecolor='black', framealpha=0.9)
bar_width = (thresholds[-1] - thresholds[0]) / (len(thresholds) * 1.5)
ax3.bar(thresholds, pct_f_ok, bar_width, label='EE OK', color='#31a354', edgecolor='black', linewidth=0.5)
ax3.bar(thresholds, pct_f_bad, bar_width, bottom=pct_f_ok, label='EE Incorrect', color='#de2d26', edgecolor='black', linewidth=0.5)
ax3.bar(thresholds, pct_b_ok, bar_width, bottom=pct_f_ok + pct_f_bad, label='Final Exit OK', color='#a1d99b', edgecolor='black', linewidth=0.5)
ax3.bar(thresholds, pct_b_bad, bar_width, bottom=pct_f_ok + pct_f_bad + pct_b_ok, label='Final Exit Incorrect', color='#fc9272', edgecolor='black', linewidth=0.5)
ax3.set_ylabel('Proportion of Samples (%)', weight='medium')
ax3.set_xlabel('Confidence Threshold', weight='medium')
ax3.set_xticks(thresholds)
ax3.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=False)
ax3.grid(True, axis='y', linestyle=':', alpha=0.7)
plt.tight_layout()
plt.savefig(os.path.join(d, f"early_exit_performance_analysis_{kd}.pdf"), bbox_inches='tight')
print("ANALYSIS fig4 saved", os.path.join(d, f"early_exit_performance_analysis_{kd}.pdf"))
