"""
Per-path latency and energy on the Arduino Nano 33 BLE from the raw Keysight N6705B traces (Sections 4.2, 4.5, 4.7,
Table 3). Inference windows are the HIGH intervals of the sync channel (threshold 1.2 V), latency is the window length,
and the energy integrates the supply power over the window shifted back by the sync-channel lag, estimated per trace as
the median distance between the falling sync edge and the last active power sample (the sync channel of the analyzer
lags the power channels by a constant ~9.5 ms). Uncorrected energies are reported as well.

Rules fixed before the session (2026-11-27):
  * the first window of every recording is discarded (start-up);
  * windows are assigned to a path by their length, with the ranges of RANGES (expected latency, wide margins); windows outside every range are counted and reported, not used;
  * at least 90 windows per path; a path with fewer is reported as such;
  * ee_maxpool_calib (the real policy, tau* = 0.6 with temperature scaling) is not used for the per-path values; it is
    an end-to-end check: its early-exit share, mean latency and mean energy per inference are compared with the values
    predicted from the per-path measurements and the exit share of the same 50 test samples (from its serial log if
    recorded, otherwise from the window lengths).

Firmwares: firmware/<name>/ (early-exit head with MAX_POOL_2D, see maxpool/). Traces: traces/<firmware>.csv.gz,
raw N6705B exports (preamble lines, then "Sample", "Volt avg 1", "Curr avg 1", "Volt avg 2"; 61.44 us, 300 s, 360 s for
baseline_medium). Outputs: measurements.json (all firmwares) and per_path_measurements.json (static,
early_exit_path, final_exit_path: the per-path costs read by analysis/per_run_threshold.py).
usage: python hardware/analyze_traces.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 6.144e-05
SYNC_THRESHOLD = 1.2
ACTIVE_W = 0.020
MIN_WINDOWS = 90
# firmware -> list of (path label, min ms, max ms)
RANGES = {
    "static_d": [("static", 60, 90)],
    "ee_maxpool_early": [("early_exit_path", 35, 62)],
    "ee_maxpool_final": [("final_exit_path", 70, 110)],
    "ee_maxpool_calib": [("calib_early", 35, 62), ("calib_final", 70, 110)],
    "baseline_small": [("baseline_small", 90, 135)],
    "baseline_medium": [("baseline_medium", 300, 440)],
}


def windows(sync):
    hi = (sync > SYNC_THRESHOLD).astype(int)
    t = np.diff(hi, prepend=hi[0])
    st, en = np.where(t == 1)[0], np.where(t == -1)[0]
    if len(en) and len(st) and en[0] < st[0]:
        en = en[1:]
    n = min(len(st), len(en))
    return st[:n], en[:n]


def require_traces(fws):
    """Stops before anything is written if a trace is missing (they are published as a release asset, not in git)."""
    missing = [fw for fw in fws if not glob.glob(os.path.join(HERE, "traces", f"{fw}.csv*"))]
    if missing:
        sys.exit(f"missing traces: {', '.join(missing)}. Download hardware-traces.zip from the release of this repository "
                 "and unzip it at the repository root (see hardware/README.md).")


def load(fw):
    paths = glob.glob(os.path.join(HERE, "traces", f"{fw}.csv*"))
    if not paths:
        return None
    # raw N6705B exports start with a few preamble lines ("N6705B exported datalog", sample interval, date) before
    # the column header; the paper's traces had them stripped. Skip everything before the "Sample" header.
    import gzip
    opener = gzip.open if paths[0].endswith(".gz") else open
    with opener(paths[0], "rt") as fh:
        skip = next(i for i, line in enumerate(fh) if line.startswith("Sample"))
    d = pd.read_csv(paths[0], skiprows=skip, usecols=["Volt avg 1", "Curr avg 1", "Volt avg 2"]).to_numpy(np.float64)
    return d[:, 0] * d[:, 1], d[:, 2], d[:, 1]


def analyze(fw):
    data = load(fw)
    if data is None:
        return None
    power, sync, current = data
    st, en = windows(sync)
    st, en = st[1:], en[1:]  # first window = start-up
    lags = []
    for a, b in zip(st, en):
        active = np.where(power[a:b + 1000] > ACTIVE_W)[0]
        if len(active):
            lags.append(b - (a + active[-1] + 1))
    lag = int(np.median(lags))
    rows = [{"latency_ms": (b - a) * DT * 1e3, "energy_mJ": power[a - lag:b - lag].sum() * DT * 1e3,
             "energy_mJ_uncorrected": power[a:b].sum() * DT * 1e3, "start": int(a), "end": int(b)} for a, b in zip(st, en)]
    res = {"windows": len(rows), "lag_samples": lag, "lag_ms": lag * DT * 1e3,
           "lag_p5_p95": [float(np.percentile(lags, 5)), float(np.percentile(lags, 95))], "paths": {}}
    used = np.zeros(len(rows), bool)
    for label, lo, hi in RANGES[fw]:
        sel = [r for r in rows if lo < r["latency_ms"] < hi]
        used |= np.array([lo < r["latency_ms"] < hi for r in rows])
        if not sel:
            res["paths"][label] = {"n": 0}
            continue
        res["paths"][label] = {
            "n": len(sel), "enough": len(sel) >= MIN_WINDOWS,
            **{k: float(np.mean([r[k] for r in sel])) for k in ("latency_ms", "energy_mJ", "energy_mJ_uncorrected")},
            "latency_ms_std": float(np.std([r["latency_ms"] for r in sel])),
            "energy_mJ_std": float(np.std([r["energy_mJ"] for r in sel])),
            "power_mW": float(np.mean([r["energy_mJ"] / r["latency_ms"] * 1e3 for r in sel])),
            "median_window": min(sel, key=lambda r: abs(r["latency_ms"] - np.median([x["latency_ms"] for x in sel])))}
    res["unassigned_windows"] = int((~used).sum())
    return res


def main():
    require_traces(RANGES)
    out = {"sampling_period_s": DT, "firmwares": {}}
    for fw in RANGES:
        r = analyze(fw)
        if r is None:
            print(f"{fw}: no trace in traces/")
            continue
        out["firmwares"][fw] = r
        print(f"{fw}: {r['windows']} windows (first discarded), lag {r['lag_samples']} samples ({r['lag_ms']:.2f} ms), "
              f"unassigned {r['unassigned_windows']}")
        for label, v in r["paths"].items():
            if v["n"]:
                flag = "" if v["enough"] else f"  (< {MIN_WINDOWS} windows)"
                print(f"  {label}: n={v['n']} {v['latency_ms']:.2f} ms, {v['energy_mJ']:.3f} mJ "
                      f"(uncorrected {v['energy_mJ_uncorrected']:.3f}), {v['power_mW']:.2f} mW{flag}")
    p = {k: v for fw in out["firmwares"].values() for k, v in fw["paths"].items() if v.get("n")}
    if all(k in p for k in ("calib_early", "early_exit_path", "final_exit_path")):
        ne, nf = p["calib_early"]["n"], p.get("calib_final", {"n": 0})["n"]
        share_f = nf / (ne + nf)
        pred_lat = (1 - share_f) * p["early_exit_path"]["latency_ms"] + share_f * p["final_exit_path"]["latency_ms"]
        pred_en = (1 - share_f) * p["early_exit_path"]["energy_mJ"] + share_f * p["final_exit_path"]["energy_mJ"]
        meas = [r for r in ("calib_early", "calib_final") if r in p]
        meas_lat = sum(p[r]["latency_ms"] * p[r]["n"] for r in meas) / (ne + nf)
        meas_en = sum(p[r]["energy_mJ"] * p[r]["n"] for r in meas) / (ne + nf)
        out["end_to_end_check"] = {"final_share_on_device": share_f, "latency_ms_measured": meas_lat,
                                   "latency_ms_predicted": pred_lat, "energy_mJ_measured": meas_en,
                                   "energy_mJ_predicted": pred_en}
        print(f"end-to-end (calibrated policy): {100 * share_f:.1f}% final exit on device, latency {meas_lat:.2f} ms "
              f"(predicted {pred_lat:.2f}), energy {meas_en:.3f} mJ (predicted {pred_en:.3f})")
    json.dump(out, open(os.path.join(HERE, "measurements.json"), "w"), indent=1)
    paths = {}
    for fw, label in (("static_d", "static"), ("ee_maxpool_early", "early_exit_path"), ("ee_maxpool_final", "final_exit_path")):
        x = dict(out["firmwares"][fw]["paths"][label]); x.pop("median_window", None); x.pop("enough", None)
        paths[label] = x
    lag = int(np.median([out["firmwares"][f]["lag_samples"] for f in ("static_d", "ee_maxpool_early", "ee_maxpool_final")]))
    json.dump({"sampling_period_s": DT, "note": "early-exit head exported with MAX_POOL_2D",
               "paths": paths, "lag_samples": lag, "lag_ms": lag * DT * 1e3},
              open(os.path.join(HERE, "per_path_measurements.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
