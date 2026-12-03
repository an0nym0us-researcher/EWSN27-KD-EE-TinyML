"""
Verifies that common.data.split_indices reproduces the array-based split exactly and saves the indices and class
counts to <KDEE_DATA>/results/60-20-20/split_indices.npz and split.json.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from common.data import SPLITS, SPLIT_SEED, load_dataset, split_indices  # noqa: E402
from common.paths import results_dir  # noqa: E402

X, Y = load_dataset()
print("dataset", X.shape, X.dtype, Y.shape, "per class", Y.sum(0).astype(int).tolist(), flush=True)
for scheme, (t1, t2) in SPLITS.items():
    tr, va, te = split_indices(Y, scheme)
    # the array-based split, applied to a light proxy of X (row index) to avoid copying 1.5 GB three times
    rows = np.arange(len(X)).reshape(-1, 1)
    a_tr, a_vt, y_tr, y_vt = train_test_split(rows, Y, test_size=t1, random_state=SPLIT_SEED, stratify=Y)
    a_va, a_te, y_va, y_te = train_test_split(a_vt, y_vt, test_size=t2, random_state=SPLIT_SEED, stratify=y_vt)
    same = (np.array_equal(a_tr.ravel(), tr) and np.array_equal(a_va.ravel(), va) and np.array_equal(a_te.ravel(), te))
    # and on the real arrays for one block, to be sure the row proxy behaves like X itself
    Xa_tr, _, _, _ = train_test_split(X, Y, test_size=t1, random_state=SPLIT_SEED, stratify=Y)
    same_x = np.array_equal(Xa_tr, X[tr])
    disjoint = len(set(tr) & set(va)) == 0 and len(set(tr) & set(te)) == 0 and len(set(va) & set(te)) == 0
    info = {"scheme": scheme, "sizes": [len(tr), len(va), len(te)], "identical_to_array_split": bool(same and same_x),
            "disjoint": disjoint,
            "class_counts": {k: Y[i].sum(0).astype(int).tolist() for k, i in (("train", tr), ("val", va), ("test", te))}}
    d = results_dir(scheme)
    np.savez(os.path.join(d, "split_indices.npz"), train=tr, val=va, test=te)
    json.dump(info, open(os.path.join(d, "split.json"), "w"), indent=1)
    print(json.dumps(info), flush=True)
    assert info["identical_to_array_split"] and disjoint
print("SPLIT CHECK OK")
