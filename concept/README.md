# concept

The notebooks and Arduino sketches in which the method was developed: data preparation, teacher, candidate topologies, ablation, threshold analysis and energy measurements on the Arduino Nano 33 BLE. The automated pipeline that produced the numbers of the paper (50 runs per configuration, calibration, statistics) is in [`../eval`](../eval).

## Contents

| Folder | Content | Paper |
|---|---|---|
| `utils/utils.py` | teacher model, distillers, confusion matrix, Flash/RAM estimate from a TFLite file | 3.1, 3.2 |
| `1_data/ParseData.ipynb` | loads the `.mat` files, builds the six classes and the split, exports test samples as `test_dataset.h` for the board | 4.1 |
| `2_teacher/` | teacher training | 3.2 |
| `3_topologies/ExportArchs.ipynb` | the candidate architectures v1 to v5, saved as `.h5` to inspect them | Table 1 |
| `3_topologies/{A,B,C,D}/` | QAT + KD training of each topology (5 runs), INT8 TFLite export and C arrays | Table 1 |
| `4_ablation/<config>/` | ablation configurations | Table 2 |
| `4_ablation/BranchyTest_QAT_EEPlot.ipynb` | threshold sweep of the deployed model on TFLite: accuracy, exit rate, latency | Fig. 4 |
| `5_energy/` | latency and energy per inference from the power analyzer traces | 4.2, 4.5 |
| `arduino/` | sketches for the Nano 33 BLE | 4.2, 4.5 |

Topologies A, B, C and D are v1, v3, v4 and v5 of `ExportArchs.ipynb` (v2 is not part of the paper). Topology D (v5) is the selected one.

| Notebook | Table 2 |
|---|---|
| `V5_Q` | Config 1, QAT |
| `V5_Q_KD` | Config 2, QAT + KD |
| `V5_Q_EE` | Config 3, QAT + EE |
| `V5_Q_EE_KD-std` | Config 4, QAT + EE + KD, omega_early = 1.0 |
| `V5_Q_EE_KD-asyn` | Config 5, QAT + EE + KD, omega_early = 1.5 (proposed, run 5 is the deployed model) |

## Running the notebooks

1. Put `dataset_noise_added.mat` and `noise.mat` in `concept/data/` (see [`../eval/data/README.md`](../eval/data/README.md)).
2. Start Jupyter from the repository root: `uv run --with jupyter --with loguru --with plotly jupyter lab`.
3. Run `2_teacher/` first. It writes `models/0_LargeBaseline/TechRecognition.h5`, which every student loads.
4. Run any training notebook from its own folder. Each one writes its models to `results/models/<run>/` next to it.

The energy notebooks read the raw traces in `eval/hardware/traces/`, which are published as a release asset (see [`../eval/hardware/traces/README.md`](../eval/hardware/traces/README.md)).

## Arduino sketches

`TwoSplits` runs the front model and, if the confidence is below the threshold, the back model. `Baseline` runs a single model. `WithSerial` prints the result and time of each branch. `WithoutSerial` is the version used with the power analyzer: it only keeps pin D2 HIGH during the inference. Each sketch needs, in its folder, the model headers written by the notebooks (`front_model.h` and `back_model.h`, or `baseline_model.h`) and `test_dataset.h` from `1_data/ParseData.ipynb`. Library: Arduino_TensorFlowLite 2.4.0-ALPHA.

## What is only in eval/

* 50 seeded runs per configuration (the notebooks run 5), Config 6 (float32) and the omega_early sweep.
* The compact baselines of Table 3.
* Early-exit temperature scaling and the per-run threshold tau* (the sketches use a fixed 75% threshold).
* Robustness analyses of Section 4.4.
* The firmwares measured for the paper (calibrated policy, early-exit head exported as MAX_POOL_2D) and the alignment of the sync channel of the analyzer, which lags the supply channels by about 9.5 ms. Without it, the energies computed by `5_energy/` are slightly lower than the ones in the paper (see `eval/hardware/README.md`).
