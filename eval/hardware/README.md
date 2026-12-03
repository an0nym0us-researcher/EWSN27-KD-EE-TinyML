# Hardware measurements (Sections 3.3, 4.1, 4.2, 4.5, 4.7, Tables 1 and 3, Fig. 5)

Board: Arduino Nano 33 BLE (nRF52840, Cortex-M4F), Arduino_TensorFlowLite 2.4.0-ALPHA, board package arduino:mbed_nano 4.5.0. Instrument: Keysight N6705B DC power analyzer.

```
traces/                     raw power traces of the six measured firmwares (gz), published as the release asset hardware-traces.zip (see traces/README.md)
analyze_traces.py           latency and energy of every firmware -> measurements.json, per_path_measurements.json
make_fig5.py                Fig. 5 from the traces (fig5_energy.pdf)
count_macs.py               MACs per inference (Table 3)
firmware/<name>/            the measured firmwares (sketch + models.h; test_dataset.h is generated locally)
firmware/make_firmware.py   generates them; make_calibration.py writes ee_maxpool_calib/calibration.h; make_test_dataset.py writes the test_dataset.h of every firmware from the local dataset
maxpool/                    the early-exit head exported with MAX_POOL_2D gives identical outputs (Section 4.1)
ram_bench/                  RAM (tensor arenas) of Topologies A-D measured on the board (Table 1)
ts_bench/                   cost of the early-exit temperature scaling on the board (Section 3.3)
```

## Measured firmwares

Every firmware does one inference on a random test sample from `test_dataset.h`, keeps the sync pin D2 HIGH from input quantization to the exit decision, and waits 3 s. The measured builds have no Serial output and no timing calls (`-DVERIFY` adds both, for checking only). `test_dataset.h` holds raw samples of the dataset, which cannot be redistributed: generate it with `firmware/make_test_dataset.py` (50 test samples, seed 0; see `data/README.md`).

| Firmware | What it measures |
|---|---|
| `static_d` | Topology D with early-exit routing disabled (single-exit graph) |
| `ee_maxpool_early` | Topology D, run 5, every input forced through the early exit |
| `ee_maxpool_final` | Topology D, run 5, every input forced through the final exit (front + back) |
| `ee_maxpool_calib` | the policy of the paper: temperature T_c = 2.90 and tau* = 0.6 (`calibration.h`) |
| `baseline_small`, `baseline_medium` | the compact baselines of Table 3 (run 0) |

The global max pooling of the early exit is exported as a `MAX_POOL_2D` over the whole time axis instead of `REDUCE_MAX`. `maxpool/check_maxpool.py` edits the INT8 graph of run 5 (same weights) and checks on the full validation and test splits that the outputs are identical (`maxpool/accuracy_check.json`: early-exit probabilities differ by 0.0, 100% agreement of predictions and routing decisions). The edited model is `results/60-20-20/topologies/D/5/front_model_maxpool.tflite`. Latency and energy depend on the graph, not on the trained weights, so the per-path values apply to every trained run of Topology D.

## Recording and analysis

Wiring: channel 1 powers the board at 3.3 V (Output + to 3V3, Output - to GND) and records voltage and current; channel 2 records only the voltage of the sync pin (Sense +S to D2, -S to GND, common ground); USB disconnected. Data logger: sample period 61.44 us, 300 s per recording (360 s for `baseline_medium`), ranges 20 V / 100 mA on channel 1. The traces are the raw exports (a few preamble lines, then `Sample`, `Volt avg 1`, `Curr avg 1`, `Volt avg 2`).

`analyze_traces.py` takes the HIGH intervals of the sync channel (threshold 1.2 V) as inference windows (latency = window length), discards the first window of each recording, assigns windows to paths by their length and requires at least 90 per path. The sync channel lags the power channels by a constant delay of 155 samples (9.52 ms), the same in every trace: the supply power rises to its active level that much before the pin goes HIGH. The script estimates the lag per trace and integrates the power over the window shifted back by it; unshifted energies are reported as `energy_mJ_uncorrected`.

| Firmware | Windows | Latency (ms) | Energy (mJ) | Mean power (mW) |
|---|---|---|---|---|
| `static_d` | 96 | 74.60 | 2.589 | 34.70 |
| `ee_maxpool_early` | 116 | 47.64 | 1.670 | 35.06 |
| `ee_maxpool_final` | 96 | 86.26 | 2.998 | 34.76 |
| `baseline_small` | 95 | 108.86 | 3.922 | 36.03 |
| `baseline_medium` | 105 | 367.13 | 13.639 | 37.15 |

The system-level figures of the paper weight the early-exit and final-exit costs by the share of test inputs that each run routes to each exit (`analysis/per_run_threshold.py`, which reads `per_path_measurements.json`). `ee_maxpool_calib` checks this end to end: over 97 inferences on the board, 11.3% of them reach the final exit (the 50 samples of `test_dataset.h` are easier than the full test split), each path costs the same as in the forced firmwares, and the mean cost per inference, 52.02 ms and 1.822 mJ, equals the weighted prediction (52.02 ms, 1.821 mJ).

## RAM of Topologies A-D (Table 1)

The RAM column of Table 1 is the TensorFlow Lite Micro tensor arena (`arena_used_bytes()` after `AllocateTensors()`) measured on the board. As in the early-exit firmware, the front and back models get separate arenas and both stay allocated, so the RAM of a topology is the sum of the two. `ram_bench/make_ram_bench.py` generates the two measurement firmwares (run 1 of each topology; the arena does not depend on the weights) and `ram_bench/ram_bench_raw.txt` is their serial output. The front models of these runs contain `REDUCE_MAX`, which Arduino_TensorFlowLite 2.4.0-ALPHA rejects (it requires equal input and output zero points); they were built against a copy of the library with `ram_bench/reduce_max_timing.patch`, which only removes that check. The Flash column is the size of the two INT8 TFLite models (kB = 1000 bytes).

| Topology | Front (B) | Back (B) | Total (KB) |
|---|---|---|---|
| A | 55,832 | 7,908 | 63.7 |
| B | 15,528 | 12,132 | 27.7 |
| C | 15,816 | 12,132 | 27.9 |
| D | 15,832 | 12,132 | 28.0 |

With the MAX_POOL_2D head the early-exit arena of Topology D is 15,848 B (same 15.8 KB).

## Cost of the temperature scaling (Section 3.3)

Since the early exit outputs an 8-bit softmax, the calibrated confidence max_c softmax(log(p_c)/T_c) is computed with the 256-entry table of `firmware/ee_maxpool_calib/calibration.h` (generated from the quantization of the model output). `ts_bench/ts_bench.ino` times it over 10,000 decisions on random 8-bit outputs (`ts_bench/ts_bench_raw.txt`):

| Decision | us per inference |
|---|---|
| uncalibrated 8-bit max | 1.3 |
| calibrated, table of `calibration.h` | 2.3 |
| calibrated, computed directly (6 log + 6 exp) | 227 |

The table adds about 1 us per inference and agrees with the direct computation within 4e-7.

## MACs (Table 3)

`count_macs.py` counts the multiply-accumulate operations of CONV_2D, DEPTHWISE_CONV_2D and FULLY_CONNECTED in the INT8 models: Topology D static 0.51 M, early-exit front 0.20 M, back 0.37 M (expected 0.30 M for the dynamic system at the mean final-exit share), small baseline 0.82 M, medium baseline 3.85 M.
