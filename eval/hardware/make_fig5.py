"""
Fig. 5 of the paper from the traces: supply current of one representative inference window per path (the
window whose length is the median of its path), shifted by the measured sync lag, for the static model and the
early-exit and final-exit paths. Same style as the published figure.
usage: python hardware/make_fig5.py [out.pdf]   (needs measurements.json from analyze_traces.py)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analyze_traces import DT, load, require_traces  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = [("static_d", "static", "Baseline Model", "#3a87c0"),
          ("ee_maxpool_final", "final_exit_path", "Hierarchical Model - Final Exit", "#7cc243"),
          ("ee_maxpool_early", "early_exit_path", "Hierarchical Model - Early Exit", "#f5b335")]


def main():
    require_traces([fw for fw, *_ in SERIES])
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "fig5_energy.pdf")
    m = json.load(open(os.path.join(HERE, "measurements.json")))["firmwares"]
    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(figsize=(8.6, 4.1))
    for fw, path, label, color in SERIES:
        r = m[fw]
        w = r["paths"][path]["median_window"]
        lag = r["lag_samples"]
        _, _, current = load(fw)
        seg = current[w["start"] - lag:w["end"] - lag] * 1e3
        t = np.arange(len(seg)) * DT * 1e3
        ax.plot(t, seg, color=color, lw=2.2, label=label, alpha=0.95)
    ax.set_title("Current Consumption Over Time", fontweight="bold")
    ax.set_xlabel("Time (ms)", fontweight="bold")
    ax.set_ylabel("Current (mA)", fontweight="bold")
    ax.set_ylim(8, 12.6)
    ax.set_xticks(np.arange(0, ax.get_xlim()[1], 10))
    ax.grid(True, alpha=0.35)
    for s in ax.spines.values():
        s.set_color("#cccccc")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
