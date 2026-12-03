# eval

Code, trained models, raw results and hardware measurements of the EWSN 2027 paper. Every number, table and figure of the evaluation (Section 4) can be traced to a file in `results/` or `hardware/` and regenerated with the scripts below. Paths and commands in this file are relative to `eval/`. The notebooks in which the method was developed are in [`../concept`](../concept).

## Contents

```
common/        dataset loading and split, model builders, distillers, INT8 TFLite export, process setup
training/
  teacher/     teacher training (Section 3.2)
  topologies/  candidate early-exit topologies A-D (Table 1)
  ablation/    ablation configurations 1-6 and the omega_early sweep (Table 2)
  baselines/   compact non-branching baselines (Table 3)
analysis/      temperature scaling, threshold selection, dynamic accuracy, latency/energy per run (Sections 4.4-4.5, per_run_threshold.py), topology selection, Fig. 4, Section 4.4 robustness analyses, ablation statistics, training curves, report
hardware/      measured Arduino firmware (models only; the input samples are generated locally), raw power traces (release asset, see hardware/traces/README.md), latency/energy (Sections 4.2, 4.5, 4.7, Table 3, Fig. 5), RAM (Table 1) and MAX_POOL_2D check (4.1)
infra/
  jobs/        exact list of runs (command line and seed) of every experiment
  cluster/     Kubernetes Indexed Job templates used to run the jobs on GPUs
results/       all results of the paper (see results/README.md); results/RESULTS.md summarises them
data/          where to place the dataset (not redistributed)
```

## Where each result of the paper comes from

| Paper | File | Script |
|---|---|---|
| Split (Section 4.1) | `results/60-20-20/split.json`, `split_indices.npz` | `common/check_split.py` |
| Teacher, 94.27% test (Section 3.2) | `results/60-20-20/teacher/` | `training/teacher/train_teacher.py` |
| Table 1 | `results/60-20-20/topologies/<T>/<run>/result.json`, `tables/table1_runs.csv` | `training/topologies/train_topology.py`, `analysis/select_topology.py` |
| Firmware with the paper's configuration (T_c, tau* = 0.6) and cost of the temperature scaling (Section 3.3) | `hardware/firmware/ee_maxpool_calib/`, `hardware/ts_bench/ts_bench_raw.txt` | `hardware/firmware/make_calibration.py`, `make_firmware.py` |
| Early-exit global max pooling exported as MAX_POOL_2D, identical outputs (Section 4.1) | `hardware/maxpool/accuracy_check.json`, `results/60-20-20/topologies/D/5/front_model_maxpool.tflite` | `hardware/maxpool/check_maxpool.py` |
| Table 1, RAM measured on the board | `hardware/ram_bench/ram_bench_raw.txt` (models: `results/60-20-20/topologies/<T>/1/`) | `hardware/ram_bench/make_ram_bench.py` |
| Temperature, tau*, dynamic accuracy, speed-up and energy (Sections 4.4-4.5) | `results/60-20-20/analysis/threshold_per_run_logit_ts.json`, `tables/threshold_runs_logit_ts.csv` | `analysis/per_run_threshold.py --calibrate` |
| Uncalibrated reference (ECE 9.28 pp, floor not reached in 28 of 50 runs) | `results/60-20-20/analysis/threshold_per_run_logit.json` | `analysis/per_run_threshold.py` |
| Fig. 4 | `results/60-20-20/analysis/early_exit_performance_analysis_logit_ts.pdf` | `analysis/fig4.py 60/20/20 logit_ts` |
| ECE, signal-power quintiles, degradation, uniform noise (Section 4.4) | `results/60-20-20/analysis/robustness_logit_ts.json` | `analysis/robustness.py --calibrate` |
| Per-path latency and energy, end-to-end check of the calibrated policy (Sections 4.2, 4.5) | `hardware/per_path_measurements.json`, `hardware/measurements.json`, raw `hardware/traces/` | `hardware/analyze_traces.py` |
| Fig. 5 | `hardware/fig5_energy.pdf`, raw `hardware/traces/` | `hardware/make_fig5.py` |
| Table 2, tests, omega sweep | `results/60-20-20/ablation/*.json`, `analysis/ablation_stats.json`, `analysis/omega_sweep.pdf` | `training/ablation/train_ablation.py`, `analysis/ablation_stats.py` |
| Training curves of the final exit (Section 4.6) | `results/60-20-20/analysis/training_curves.json`, `logs/ablation/` | `analysis/training_curves.py` |
| Table 3 | `results/60-20-20/baselines/*.json`, `tables/table3_runs.csv` | `training/baselines/train_baseline.py` |
| Table 3, MACs, latency and energy | `hardware/measurements.json` (baselines measured with the analyzer) | `hardware/analyze_traces.py`, `hardware/count_macs.py` |
| Deployed model (Topology D, run 5) | `results/60-20-20/topologies/D/5/` (Keras, INT8 TFLite and C arrays) | |

## Environment

Python 3.11.11 with the exact package versions in `pyproject.toml` / `uv.lock` (TensorFlow 2.15.0, TensorFlow Model Optimization 0.7.5):

```bash
uv sync --frozen        # from the repository root
```

## Data

No sample of the dataset is included in this repository. The protocol classes are available on IEEE Dataport (https://doi.org/10.21227/72qq-z464); the white-noise class must be requested from the dataset authors. See `data/README.md`. All scripts read and write under `$KDEE_DATA` (default `/data`): the dataset in `$KDEE_DATA/raw/`, results in `$KDEE_DATA/results/60-20-20/`.

## Reproducing the results

Each training script runs one seeded run. The full list of runs is in `infra/jobs/*.json` (1 teacher, 200 topology runs, 450 ablation runs, 100 baseline runs), each entry being the exact command line. Run them in this order:

```bash
export KDEE_DATA=/path/to/data
python common/check_split.py                                                # split indices and class counts
python training/teacher/train_teacher.py                                    # teacher (needed by every distilled student)
python training/topologies/train_topology.py --topology D --run 5           # ... every entry of infra/jobs/topologies.json
python training/ablation/train_ablation.py --config kd_asym --run-id 2000   # ... every entry of infra/jobs/ablation.json
python training/baselines/train_baseline.py --capacity small --run-id 0     # ... every entry of infra/jobs/baselines.json

python analysis/select_topology.py                                          # Table 1, selects Topology D
python analysis/per_run_threshold.py                                        # uncalibrated reference
python analysis/per_run_threshold.py --calibrate                            # configuration of the paper
python analysis/fig4.py 60/20/20 logit_ts                                   # Fig. 4
python analysis/robustness.py --calibrate                                   # Section 4.4
python analysis/ablation_stats.py                                           # Table 2 statistics and omega sweep
python analysis/training_curves.py                                          # final-exit training curves (needs the training logs)
python analysis/report.py > results/RESULTS.md
python hardware/analyze_traces.py                                           # latency and energy of every measured firmware
python hardware/make_fig5.py                                                # Fig. 5
```

`infra/cluster/` contains the Kubernetes templates used to run the 751 training jobs in parallel (see `infra/cluster/README.md`). The analysis scripts that do not need the dataset (`select_topology`, `fig4`, `ablation_stats`, `training_curves`, `report`, `hardware/analyze_traces.py`, `hardware/make_fig5.py`) run directly on the published results: `export KDEE_DATA=$PWD` from `eval/`. The two hardware scripts also need the raw traces, published as a release asset (see `hardware/traces/README.md`). The published figures were generated with `SOURCE_DATE_EPOCH=0`, which makes the PDFs byte-identical across runs.

## Decision rules (fixed before looking at the results)

* Topology: highest mean validation early-exit accuracy over all runs. The test split is not used for any decision.
* Temperature: one scalar T_c per run, fitted on that run's validation early-exit outputs by minimising the negative log-likelihood over a log-spaced grid (0.32 to 31.6). Predictions are unchanged; only the routing confidence changes.
* tau*: per run, the smallest tau in {0.50, 0.55, ..., 0.90} with validation system accuracy >= 90%, which is the minimum-latency threshold. Accuracy-matched tau: the grid point whose validation accuracy is closest to the run's static validation accuracy. The test split is evaluated once per run.
* omega_early = 1.5 is fixed a priori; the sweep over {1.0, 1.25, 1.5, 1.75, 2.0} studies its effect.
* Deployed model: run 5 of the selected topology.
* The ablation (Table 2) is scored on the validation split only.

## Notes

* Latency and energy depend on the executed graph and not on the trained weights, so the per-path measurements of Topology D (`hardware/`) apply to every trained run of Topology D. The per-path values come from firmwares that force every input through the early or the final exit; `hardware/firmware/ee_maxpool_calib/` runs the real calibrated policy end to end and its mean cost matches the weighted per-path prediction.
* The power traces are published as recorded. The sync channel of the analyzer lags the supply channels by a constant ~9.5 ms (155 samples), estimated from the traces themselves; `hardware/analyze_traces.py` documents and applies the alignment and also reports the unaligned energies.
* Early stopping restores the epoch with the best validation early-exit accuracy for the two-exit models; the per-epoch logs in `results/60-20-20/logs/` contain the full training curves.
* Means and standard deviations use numpy defaults (population std, ddof = 0).

## License

The source code is released under the MIT License (`../LICENSE`). The generated artifacts (results, trained models, logs, figures, power traces and per-path measurements) are released under CC BY 4.0 (`../LICENSE-DATA`). The dataset is not included and is not covered by either license (see `data/README.md`).
