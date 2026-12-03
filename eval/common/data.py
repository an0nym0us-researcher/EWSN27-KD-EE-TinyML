"""
Dataset loading and train/validation/test split, shared by every experiment.

load_dataset() reads dataset_noise_added.mat and noise.mat (see data/README.md) and builds the 111,000-sample,
6-class dataset: the five protocol classes plus 18,500 white-noise samples drawn with np.random.seed(42).
The split is a stratified two-stage train_test_split with random_state=33 (60/20/20: test_size=0.4, then 0.5).
Split indices are computed by splitting np.arange(n) with the same arguments, which yields exactly the same partition
as splitting the arrays themselves; common/check_split.py verifies this and saves the indices.
"""
import os

import numpy as np

IN_DIM = [2, 880]
NUM_CLASSES = 6
CLASSES = ["CV2X", "ITSG5", "LTE", "5G", "WiFi", "Noise"]

DATA_ROOT = os.environ.get("KDEE_DATA", "/data")
RAW_MAIN = os.path.join(DATA_ROOT, "raw", "dataset_noise_added.mat")
RAW_NOISE = os.path.join(DATA_ROOT, "raw", "noise.mat")
CACHE = os.path.join(DATA_ROOT, "cache")

SPLITS = {"60/20/20": (0.4, 0.5)}
SPLIT_SEED = 33


def to_categorical(y, num_classes=NUM_CLASSES):
    """Same output as tf.keras.utils.to_categorical for integer labels (float32 one-hot)."""
    y = np.asarray(y, dtype="int64").ravel()
    out = np.zeros((y.shape[0], num_classes), dtype="float32")
    out[np.arange(y.shape[0]), y] = 1.0
    return out


def _load_from_mat():
    import hdf5storage
    data_main = hdf5storage.loadmat(RAW_MAIN)
    X_main = data_main["X"]
    X_label_main = to_categorical(data_main["X_label"].flatten(), NUM_CLASSES)
    r1, c1 = X_main.shape
    X_main = np.reshape(X_main, (r1, IN_DIM[0], IN_DIM[1]))

    data_noise = hdf5storage.loadmat(RAW_NOISE)
    X_noise = data_noise["noise"]
    r2, c2 = X_noise.shape
    X_noise = np.reshape(X_noise, (r2, IN_DIM[0], IN_DIM[1]))
    X_label_noise = to_categorical(np.full((r2,), 5), NUM_CLASSES)

    np.random.seed(42)
    noise_indices = np.random.choice(r2, size=18500, replace=False)
    X_noise = X_noise[noise_indices]
    X_label_noise = X_label_noise[noise_indices]

    X = np.concatenate((X_main, X_noise), axis=0)
    X_labeld = np.concatenate((X_label_main, X_label_noise), axis=0)
    return X, X_labeld


def load_dataset(use_cache=True):
    """Return (X, X_labeld): X float array [111000, 2, 880] (dtype as stored in the .mat), one-hot labels."""
    fx, fy = os.path.join(CACHE, "X.npy"), os.path.join(CACHE, "Y.npy")
    if use_cache and os.path.exists(fx) and os.path.exists(fy):
        return np.load(fx), np.load(fy)
    X, Y = _load_from_mat()
    if use_cache:
        os.makedirs(CACHE, exist_ok=True)
        tmpx, tmpy = fx + f".tmp{os.getpid()}.npy", fy + f".tmp{os.getpid()}.npy"
        np.save(tmpx, X), np.save(tmpy, Y)
        os.replace(tmpx, fx), os.replace(tmpy, fy)
    return X, Y


def split_indices(X_labeld, scheme="60/20/20"):
    """Indices (train, val, test) of the stratified two-stage split with random_state=33."""
    from sklearn.model_selection import train_test_split
    t1, t2 = SPLITS[scheme]
    idx = np.arange(len(X_labeld))
    tr, vt, _, y_vt = train_test_split(idx, X_labeld, test_size=t1, random_state=SPLIT_SEED, stratify=X_labeld)
    va, te, _, _ = train_test_split(vt, y_vt, test_size=t2, random_state=SPLIT_SEED, stratify=y_vt)
    return tr, va, te


def load_split(scheme="60/20/20"):
    """(X_train, Y_train, X_val, Y_val, X_test, Y_test), train, validation, test."""
    X, Y = load_dataset()
    tr, va, te = split_indices(Y, scheme)
    # float32: Keras casts the float64 input to the layers' float32 compute dtype anyway, so training and inference are
    # unchanged, while host and GPU memory per process are halved (many runs share one GPU)
    X = X.astype(np.float32)
    return X[tr], Y[tr], X[va], Y[va], X[te], Y[te]
