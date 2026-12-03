"""
Writes RESULTS.md with every result of the paper: raw per-run values and mean ± std (numpy std, ddof=0).
usage: python analysis/report.py [split] > results/RESULTS.md
"""
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.paths import results_dir  # noqa: E402

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "60/20/20"
R = results_dir(SPLIT)


def pct(x):
    return "" if x is None else f"{x * 100:.2f}"


def ms(vals, scale=100):
    v = np.array([x for x in vals if x is not None], dtype=float) * scale
    if len(v) == 0:
        return "n/a"
    return f"{v.mean():.2f} ± {v.std():.2f} (n={len(v)})"


def load(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(R, pattern)))]


def jload(*parts):
    f = os.path.join(R, *parts)
    return json.load(open(f)) if os.path.exists(f) else None


out = []
p = out.append
p(f"# Results, split {SPLIT}\n")
p("Raw values are per run; summaries are mean ± std over runs (numpy std, ddof=0). Accuracies in %. "
  "All distillation uses the KL of Eq. 1 (log-probabilities over T = 3). File tags: `logit` = early exit without "
  "calibration, `logit_ts` = early exit with temperature scaling fitted on validation (the configuration of the paper).\n")

# ---------------------------------------------------------------- split and teacher
s = jload("split.json")
if s:
    p(f"## Split\n\ntrain / val / test = {s['sizes'][0]:,} / {s['sizes'][1]:,} / {s['sizes'][2]:,} samples, stratified "
      f"({s['class_counts']['train'][0]:,} / {s['class_counts']['val'][0]:,} / {s['class_counts']['test'][0]:,} per class).\n")
t = jload("teacher", "teacher.json")
if t:
    p("## Teacher (Section 3.2)\n\n| Params | Train | Val | Test | Epochs (best) |\n|---|---|---|---|---|")
    p(f"| {t['params']:,} | {pct(t['train_acc'])} | {pct(t['val_acc'])} | {pct(t['test_acc'])} | {t['epochs_run']} ({t['best_epoch']}) |\n")

# ---------------------------------------------------------------- Table 1
p("## Table 1: topology comparison\n")
p("Selection rule: highest mean validation early-exit accuracy. Test values are shown but not used for the decision.\n")
p("| Topology | Runs | Params | Flash (KB) | Peak RAM (KB) | Val EE | Val final | Test EE | Test final |")
p("|---|---|---|---|---|---|---|---|---|")
topo = {k: [json.load(open(f)) for f in sorted(glob.glob(os.path.join(R, "topologies", k, "*", "result.json")))] for k in "ABCD"}
best = None
for k, runs in topo.items():
    if not runs:
        continue
    vf = np.mean([r["val_front_acc"] for r in runs])
    if best is None or vf > best[1]:
        best = (k, vf)
    flash = np.mean([(r["memory"]["front_model"]["flash_bytes"] + r["memory"]["back_model"]["flash_bytes"]) / 1024 for r in runs])
    ram = np.mean([max(r["memory"]["front_model"]["ram_bytes"], r["memory"]["back_model"]["ram_bytes"]) / 1024 for r in runs])
    p(f"| {k} | {len(runs)} | {runs[0]['params']:,} | {flash:.1f} | {ram:.1f} | {ms([r['val_front_acc'] for r in runs])} | "
      f"{ms([r['val_back_acc'] for r in runs])} | {ms([r['test_front_acc'] for r in runs])} | {ms([r['test_back_acc'] for r in runs])} |")
if best:
    p(f"\nSelected: **Topology {best[0]}**. Flash here is the size of the two TFLite files in KiB "
      "(the paper uses kB) and RAM an analytical estimate (largest per-op input+output + 1 KB); the RAM in Table 1 of "
      "the paper is the tensor arena measured on the board (hardware/ram_bench/).\n")
p("<details><summary>Raw runs</summary>\n\n| Topology | Run | Seed | Epochs | Train EE | Train final | Val EE | Val final | Test EE | Test final |")
p("|---|---|---|---|---|---|---|---|---|---|")
for k, runs in topo.items():
    for r in runs:
        p(f"| {k} | {r['run']} | {r['seed']} | {r['epochs_run']} | {pct(r['train_front_acc'])} | {pct(r['train_back_acc'])} | "
          f"{pct(r['val_front_acc'])} | {pct(r['val_back_acc'])} | {pct(r['test_front_acc'])} | {pct(r['test_back_acc'])} |")
p("\n</details>\n")


# ---------------------------------------------------------------- threshold, dynamic system, Section 4.4
def threshold_section(tag, title):
    t = jload("analysis", f"threshold_per_run_{tag}.json")
    if not t:
        return
    s = t["summary"]
    p(f"## {title}\n")
    floor = sum(r["tau_star_reached_floor"] for r in t["runs"].values())
    p(f"Topology {t['topology']}, {len(t['runs'])} runs; the 90% validation floor is reached in {floor} of them. "
      f"Deployed run: {t['deployed_run']}.\n")
    f = lambda k: f"{s[k]['mean']:.2f} ± {s[k]['std_ddof0']:.2f}"
    g = lambda k: f"{s[k]['mean']:.3f} ± {s[k]['std_ddof0']:.3f}"
    p("| | Mean ± std over runs |\n|---|---|")
    p(f"| Test static accuracy | {f('test_static_acc')} |\n| Test early-exit-only accuracy | {f('test_ee_only_acc')} |")
    p(f"| Test dynamic accuracy at tau* | {f('test_at_tau_star.acc')} |\n| Final-exit share at tau* (%) | {f('test_at_tau_star.final_share')} |")
    p(f"| Latency speed-up at tau* | {g('test_at_tau_star.speedup')} |\n| Energy reduction at tau* | {g('test_at_tau_star.energy_red')} |")
    p(f"| Test accuracy at matched tau | {f('test_at_tau_matched.acc')} |\n| Speed-up at matched tau | {g('test_at_tau_matched.speedup')} |")
    p(f"| Energy reduction at matched tau | {g('test_at_tau_matched.energy_red')} |\n")
    d = t["runs"][str(t["deployed_run"])]
    a, m = d["test_at_tau_star"], d["test_at_tau_matched"]
    p(f"Deployed run: T_c = {d.get('temperature', 1.0):.3f}, tau* = {d['tau_star']} (validation {d['val_sweep'][str(d['tau_star'])]['acc']:.2f}%, "
      f"final-exit share {d['val_sweep'][str(d['tau_star'])]['final_share']:.2f}%); test static {d['test_static_acc']:.2f}%, "
      f"early exit {d['test_ee_only_acc']:.2f}%, dynamic {a['acc']:.2f}% with {a['final_share']:.2f}% to the final exit, "
      f"{a['lat_ms']:.2f} ms / {a['energy_mJ']:.2f} mJ ({a['speedup']:.3f}x / {a['energy_red']:.3f}x); matched tau = "
      f"{d['tau_matched']}: {m['acc']:.2f}%, {m['final_share']:.2f}% to the final exit, {m['lat_ms']:.2f} ms / "
      f"{m['energy_mJ']:.2f} mJ ({m['speedup']:.3f}x / {m['energy_red']:.3f}x); test ECE {d.get('test_ece_pct', float('nan')):.2f} pp.\n")
    p("<details><summary>Per run</summary>\n\n| Run | T_c | tau* | Val acc at tau* | Test static | Test EE only | Test dynamic | "
      "Final-exit share | Speed-up | Energy red. | Matched tau | Test at matched | Speed-up | Energy red. | Test ECE (pp) |")
    p("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rid, r in t["runs"].items():
        a, m = r["test_at_tau_star"], r["test_at_tau_matched"]
        p(f"| {rid}{' (deployed)' if int(rid) == t['deployed_run'] else ''} | {r.get('temperature', 1.0):.3f} | {r['tau_star']} | "
          f"{r['val_sweep'][str(r['tau_star'])]['acc']:.2f} | {r['test_static_acc']:.2f} | {r['test_ee_only_acc']:.2f} | {a['acc']:.2f} | "
          f"{a['final_share']:.2f} | {a['speedup']:.3f} | {a['energy_red']:.3f} | {r['tau_matched']} | {m['acc']:.2f} | "
          f"{m['speedup']:.3f} | {m['energy_red']:.3f} | {r.get('test_ece_pct', float('nan')):.2f} |")
    p("\n</details>\n")


def robustness_section(tag, title):
    r = jload("analysis", f"robustness_{tag}.json")
    if not r:
        return
    p(f"## {title}\n")
    p(f"ECE: {r['calibration']['ece_pct_points']:.2f} pp (early-exit test accuracy {r['calibration']['overall_accuracy_pct']:.2f}%"
      + (f", T_c = {r['temperature']:.3f}" if r.get("temperature") else "") + ").\n")
    p("| Power quintile | n | EE accuracy | Mean EE confidence |\n|---|---|---|---|")
    for q in r["signal_power_proxy"]["quintiles"]:
        p(f"| Q{q['quintile']} | {q['n']} | {q['ee_accuracy_pct']:.2f} | {q['mean_confidence_pct']:.2f} |")
    p("\n| Gaussian degradation (x signal std) | EE accuracy | Mean EE confidence |\n|---|---|---|")
    for d in r["ood"]["probe_a_degradation"]:
        p(f"| {d['noise_level_x_signal_std']} | {d['ee_accuracy_pct']:.2f} | {d['mean_confidence_pct']:.2f} |")
    o = r["ood"]["probe_b_structurally_ood"]
    p(f"\nUniform-noise inputs: mean confidence {o['mean_confidence_pct']:.2f}%, {o['pct_would_early_exit_at_tau_0.7']:.2f}% "
      f"would exit early at tau = 0.7; predicted classes {o['predicted_class_distribution']}.\n")


threshold_section("logit_ts", "Threshold and dynamic system, calibrated early exit (Sections 4.4-4.5)")
robustness_section("logit_ts", "Section 4.4 analyses, calibrated early exit (deployed run, test split)")
threshold_section("logit", "Reference: threshold and dynamic system without calibration")
robustness_section("logit", "Reference: Section 4.4 analyses without calibration")

# ---------------------------------------------------------------- Table 2
p("## Table 2: ablation (validation split only)\n")
abl = load("ablation/*.json")


def sel(cfg, omega=None):
    o = [a for a in abl if a["config"] == cfg]
    if omega is not None:
        o = [a for a in o if a.get("omega_early") is not None and abs(a["omega_early"] - omega) < 1e-6]
    return o


groups = [("Config 1", "QAT", sel("q")), ("Config 2", "QAT + KD", sel("q_kd_logit")), ("Config 3", "QAT + EE", sel("q_ee")),
          ("Config 4", "QAT + EE + KD, omega 1.0", sel("kd_sym") + sel("omega", 1.0)),
          ("Config 5", "QAT + EE + KD, omega 1.5 (proposed)", sel("kd_asym")), ("Config 6", "EE + KD, omega 1.5, no QAT", sel("float32"))]
p("| Config | Components | Runs | Val EE | Val final | Val final median |\n|---|---|---|---|---|---|")
for name, comp, rs in groups:
    p(f"| {name} | {comp} | {len(rs)} | {ms([r['validation_front_acc'] for r in rs])} | {ms([r['validation_back_acc'] for r in rs])} | "
      f"{np.median([r['validation_back_acc'] for r in rs]) * 100:.2f} |")
p("\nConfig 4 pools kd_sym and the omega = 1.0 runs of the sweep.\n")
p("### omega_early sweep\n\n| omega_early | Runs | Val EE | Val final |\n|---|---|---|---|")
for om in (1.0, 1.25, 1.5, 1.75, 2.0):
    rs = sel("kd_sym") + sel("omega", 1.0) if om == 1.0 else sel("kd_asym") if om == 1.5 else sel("omega", om)
    p(f"| {om} | {len(rs)} | {ms([r['validation_front_acc'] for r in rs])} | {ms([r['validation_back_acc'] for r in rs])} |")
st = jload("analysis", "ablation_stats.json")
if st:
    p("\n### Tests (first minus second, two-sided)\n\n| Comparison | Diff (pp) | Welch p | Mann-Whitney p | Cohen's d | n |\n|---|---|---|---|---|---|")
    for k, v in st["tests"].items():
        if v:
            p(f"| {k} | {v['diff_pp']:+.2f} | {v['welch_p']:.3f} | {v['mannwhitney_p']:.3f} | {v['cohens_d']:.2f} | {v['n_a']} vs {v['n_b']} |")
    sw = st["omega_sweep_vs_deployed_1_5"]
    p("\n| omega vs 1.5 | EE diff | EE Welch p (Holm) | Final diff | Final Welch p (Holm) |\n|---|---|---|---|---|")
    for o, v in sw.items():
        if o.startswith("kruskal"):
            continue
        e, f = v["early"], v["final"]
        p(f"| {o} | {e['diff_pp']:+.2f} | {e['welch_p']:.3f} ({e['welch_p_holm']:.3f}) | {f['diff_pp']:+.2f} | {f['welch_p']:.3f} ({f['welch_p_holm']:.3f}) |")
    p(f"\nKruskal-Wallis across the five omegas: early exit p = {sw['kruskal_early']['p']:.3f}, final exit p = {sw['kruskal_final']['p']:.3f}.\n")
tc = jload("analysis", "training_curves.json")
if tc:
    p("### Final-exit training curves (Section 4.6)\n\nFrom the per-epoch validation accuracy in the training logs. Peak = best "
      "epoch of the final exit; selected = epoch restored by early stopping (best early-exit epoch).\n")
    p("| Config | Runs | Peak final (mean) | Epoch of peak (median) | Selected final (mean) | Runs with drop > 0.3 pp | "
      "Runs below 90% after epoch 20 | Final below 91% |\n|---|---|---|---|---|---|---|---|")
    for c, v in tc["configs"].items():
        p(f"| {c} | {v['n']} | {v['peak_final_mean']:.2f} | {v['peak_epoch_median']:.0f} | {v['selected_final_mean']:.2f} | "
          f"{v['runs_drop_gt_0_3']} | {v['runs_dip_below_90_after_ep20']} | {v['runs_final_below_91']} |")
    p("")
p("<details><summary>Raw runs</summary>\n\n| Config | omega | Run id | Epochs | Val EE | Val final |\n|---|---|---|---|---|---|")
for a in sorted(abl, key=lambda a: (a["config"], a.get("omega_early") or 0, a["run_id"])):
    p(f"| {a['config']} | {a.get('omega_early') or ''} | {a['run_id']} | {a['epochs_run']} | {pct(a['validation_front_acc'])} | {pct(a['validation_back_acc'])} |")
p("\n</details>\n")

# ---------------------------------------------------------------- Table 3
p("## Table 3: compact non-branching baselines\n")
bl = load("baselines/*.json")
p("| Model | Runs | Params | TFLite size (KB) | Val | Test |\n|---|---|---|---|---|---|")
for cap in ("small", "medium"):
    rs = [b for b in bl if b["capacity"] == cap]
    if rs:
        p(f"| Baseline, {cap} | {len(rs)} | {rs[0]['param_count']:,} | {np.mean([b['tflite_bytes'] for b in rs]) / 1024:.1f} | "
          f"{ms([b['validation_acc'] for b in rs])} | {ms([b['test_acc'] for b in rs])} |")
sm = [b["test_acc"] * 100 for b in bl if b["capacity"] == "small"]
md = [b["test_acc"] * 100 for b in bl if b["capacity"] == "medium"]
if len(sm) > 1 and len(md) > 1:
    p(f"\nSmall minus medium (test): {np.mean(sm) - np.mean(md):+.2f} pp, Welch p = {stats.ttest_ind(sm, md, equal_var=False).pvalue:.2g}, "
      f"Mann-Whitney p = {stats.mannwhitneyu(sm, md, alternative='two-sided').pvalue:.2g}.\n")
p("<details><summary>Raw runs</summary>\n\n| Model | Run id | Epochs | Val | Test | TFLite size (KB) |\n|---|---|---|---|---|---|")
for b in sorted(bl, key=lambda b: (b["capacity"], b["run_id"])):
    p(f"| {b['capacity']} | {b['run_id']} | {b['epochs_run']} | {pct(b['validation_acc'])} | {pct(b['test_acc'])} | {b['tflite_bytes'] / 1024:.1f} |")
p("\n</details>\n")

# ---------------------------------------------------------------- hardware
hw = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hardware", "per_path_measurements.json")
if os.path.exists(hw):
    h = json.load(open(hw))
    p("## On-device measurements (Section 4.5)\n")
    p(f"Sync-channel lag estimated from the traces: {h['lag_ms']:.2f} ms ({h['lag_samples']} samples). Means over repetitions.\n")
    p("| Path | Repetitions | Latency (ms) | Energy (mJ) | Energy without lag correction (mJ) |\n|---|---|---|---|---|")
    for k, v in h["paths"].items():
        p(f"| {k} | {v['n']} | {v['latency_ms']:.2f} | {v['energy_mJ']:.3f} | {v['energy_mJ_uncorrected']:.3f} |")
    mj = os.path.join(os.path.dirname(hw), "measurements.json")
    if os.path.exists(mj):
        fw = json.load(open(mj))["firmwares"]
        for k in ("baseline_small", "baseline_medium"):
            v = fw[k]["paths"][k]
            p(f"| {k} (Table 3) | {v['n']} | {v['latency_ms']:.2f} | {v['energy_mJ']:.3f} | {v['energy_mJ_uncorrected']:.3f} |")
        e = json.load(open(mj)).get("end_to_end_check")
        if e:
            p(f"\nEnd-to-end run of the calibrated policy on the board: {100 * e['final_share_on_device']:.1f}% final exit, "
              f"{e['latency_ms_measured']:.2f} ms and {e['energy_mJ_measured']:.3f} mJ per inference, against "
              f"{e['latency_ms_predicted']:.2f} ms and {e['energy_mJ_predicted']:.3f} mJ predicted from the per-path costs.")
    p("")
print("\n".join(out))
