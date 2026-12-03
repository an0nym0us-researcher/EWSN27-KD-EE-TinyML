"""Writes a Kubernetes Indexed Job manifest that runs every entry of infra/jobs/<name>.json as one pod
(see infra/cluster/README.md).
usage: python infra/cluster/make_job.py <name> <n_jobs> <parallelism> [gpu_units] [mem_gi] > job.yaml
Environment: NAMESPACE (default "default"), IMAGE (any image with CUDA 12 drivers; the Python environment itself lives
on the volume, see setup_env.sh), PVC (default "kdee-data"), GPU_RESOURCE (default "nvidia.com/gpu"),
RUNTIME_CLASS (optional, e.g. "nvidia"), NODES (optional comma-separated node names)."""
import os
import sys

name, n, par = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
gpu = sys.argv[4] if len(sys.argv) > 4 else "1"
mem = sys.argv[5] if len(sys.argv) > 5 else "24"
safe = name.replace("_", "-").lower()
ns = os.environ.get("NAMESPACE", "default")
image = os.environ.get("IMAGE", "nvidia/cuda:12.2.2-cudnn8-runtime-ubuntu22.04")
pvc = os.environ.get("PVC", "kdee-data")
gres = os.environ.get("GPU_RESOURCE", "nvidia.com/gpu")
runtime = os.environ.get("RUNTIME_CLASS")
nodes = os.environ.get("NODES")
affinity = f"""      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
            - matchExpressions:
              - {{key: kubernetes.io/hostname, operator: In, values: [{nodes}]}}
""" if nodes else ""
print(f"""apiVersion: batch/v1
kind: Job
metadata:
  name: kdee-{safe}
  namespace: {ns}
  labels: {{app: kdee, stage: {safe}}}
spec:
  completionMode: Indexed
  completions: {n}
  parallelism: {par}
  backoffLimitPerIndex: 3
  maxFailedIndexes: {n}
  template:
    metadata:
      labels: {{app: kdee, stage: {safe}}}
    spec:
      restartPolicy: Never
{f"      runtimeClassName: {runtime}" + chr(10) if runtime else ""}{affinity}      containers:
      - name: run
        image: {image}
        command: ["/data/env/.venv/bin/python", "/data/code/infra/cluster/run_index.py", "{name}"]
        env:
        - {{name: TF_CPP_MIN_LOG_LEVEL, value: "2"}}
        - {{name: PYTHONUNBUFFERED, value: "1"}}
        - {{name: KDEE_DATA, value: /data}}
        resources:
          requests: {{cpu: "3", memory: {mem}Gi, {gres}: "{gpu}"}}
          limits: {{cpu: "6", memory: {int(mem) + 8}Gi, {gres}: "{gpu}"}}
        volumeMounts:
        - {{name: data, mountPath: /data}}
      volumes:
      - name: data
        persistentVolumeClaim: {{claimName: {pvc}}}
""")
