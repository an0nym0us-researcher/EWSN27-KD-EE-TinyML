"""Process setup shared by all training/evaluation scripts: GPU choice, memory growth, seeds, JSON output."""
import json
import os
import random
import subprocess


def _claim_gpu():
    """Pick the GPU of this node with the fewest processes, counting both the processes nvidia-smi already sees and
    the claims made by processes that started in the last 3 minutes (their CUDA context is not visible yet). The choice is
    made under a lock directory on the shared volume keyed by the node's GPU UUIDs, so simultaneous starts on the same
    node are serialised. Up to 4 processes of ~7.3 GB fit on one 32 GB V100."""
    import time
    q = lambda a: subprocess.run(["nvidia-smi", a, "--format=csv,noheader"], capture_output=True, text=True,
                                 timeout=30).stdout.split()
    try:
        uuids = q("--query-gpu=uuid")
    except Exception:
        return 0
    if not uuids:
        return 0
    base = os.path.join(os.environ.get("KDEE_DATA", "/data"), "locks", uuids[0])
    os.makedirs(base, exist_ok=True)
    lock = os.path.join(base, "lock")
    t0 = time.time()
    while True:
        try:
            os.mkdir(lock)
            break
        except FileExistsError:
            if time.time() - os.path.getmtime(lock) > 120:  # stale lock of a crashed process
                try:
                    os.rmdir(lock)
                except OSError:
                    pass
            time.sleep(random.uniform(0.5, 2.0))
            if time.time() - t0 > 600:
                break
    try:
        apps = q("--query-compute-apps=gpu_uuid")
        now = time.time()
        counts = []
        for i, u in enumerate(uuids):
            recent = 0
            d = os.path.join(base, f"gpu{i}")
            os.makedirs(d, exist_ok=True)
            for f in os.listdir(d):
                fp = os.path.join(d, f)
                if now - os.path.getmtime(fp) < 180:
                    recent += 1
                else:
                    os.remove(fp)
            counts.append(sum(1 for x in apps if x == u) + recent)
        cand = [i for i, c in enumerate(counts) if c == min(counts)]
        gpu = random.SystemRandom().choice(cand)
        open(os.path.join(base, f"gpu{gpu}", f"{os.uname().nodename}_{os.getpid()}"), "w").close()
    finally:
        try:
            os.rmdir(lock)
        except OSError:
            pass
    return gpu


def setup(seed, gpu=None):
    """Pin this process to one GPU (the least used one if gpu is None), enable memory growth, seed everything.
    Must be called before any TensorFlow op runs."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    if gpu is None:
        gpu = _claim_gpu()
    import numpy as np
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        chosen = gpus[gpu % len(gpus)]
        tf.config.set_visible_devices([chosen], "GPU")
        # hard cap instead of memory growth, so that 4 processes always fit on one GPU (growth let some grow to 8.5 GB)
        limit = int(os.environ.get("KDEE_GPU_MEM_MB", "7000"))
        tf.config.set_logical_device_configuration(chosen, [tf.config.LogicalDeviceConfiguration(memory_limit=limit)])
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    return gpu


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def argmax_acc(pred, y_onehot):
    import numpy as np
    return float(np.mean(np.argmax(pred, axis=1) == np.argmax(y_onehot, axis=1)))
