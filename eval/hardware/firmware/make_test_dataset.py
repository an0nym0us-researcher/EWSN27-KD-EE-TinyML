"""
Writes hardware/firmware/<firmware>/test_dataset.h, the input samples the firmware draws from at
random during the measurements. The dataset is not redistributed (see data/README.md), so the header is generated
locally from it: NUM_SAMPLES samples of the held-out test split, drawn with a fixed seed, as raw I/Q values
(the firmware quantizes them with the scale and zero point of the model input).

The header used in the measurements of the paper held 50 test samples in this same format. Per-path latency and
energy do not depend on which samples are used, because the models have a fixed graph and fixed input size.
usage: KDEE_DATA=/path/to/data python hardware/firmware/make_test_dataset.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from common.data import load_dataset, split_indices  # noqa: E402

NUM_SAMPLES = 50
SEED = 0


def main():
    X, Y = load_dataset()
    _, _, test = split_indices(Y, "60/20/20")
    idx = np.random.default_rng(SEED).choice(test, size=NUM_SAMPLES, replace=False)
    rows = []
    for i in idx:
        chans = ",\n".join("        {" + ", ".join(f"{v:.6f}f" for v in X[i, c]) + "}" for c in range(2))
        rows.append("    {\n" + chans + "\n    }")
    labels = ", ".join(str(int(np.argmax(Y[i]))) for i in idx)
    text = (f"#ifndef TEST_DATASET_H\n#define TEST_DATASET_H\n\n#define NUM_TEST_SAMPLES {NUM_SAMPLES}\n#define SAMPLE_ROWS 2\n"
            f"#define SAMPLE_COLS 880\n\nstatic const float test_data[NUM_TEST_SAMPLES][2][880] = {{\n" + ",\n".join(rows) +
            f"\n}};\n\nstatic const int test_labels[NUM_TEST_SAMPLES] = {{\n    {labels}\n}};\n\n#endif // TEST_DATASET_H\n")
    for d in ("static_d", "ee_maxpool_early", "ee_maxpool_final", "ee_maxpool_calib", "baseline_small", "baseline_medium"):
        with open(os.path.join(ROOT, "hardware", "firmware", d, "test_dataset.h"), "w") as f:
            f.write(text)
    print("wrote test_dataset.h with", NUM_SAMPLES, "test samples")


if __name__ == "__main__":
    main()
