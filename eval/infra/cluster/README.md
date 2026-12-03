# Running the jobs on Kubernetes

All 751 training runs were executed as Kubernetes Indexed Jobs (one pod per entry of `infra/jobs/<name>.json`) sharing one ReadWriteMany volume mounted at `/data` that holds the code (`/data/code`), the Python environment (`/data/env`), the dataset (`/data/raw`) and the results (`/data/results`).

1. Create the volume (`pvc.yaml`, set your storage class) and a helper pod that mounts it.
2. Copy `pyproject.toml` and `uv.lock` (repository root) to `/data/env` and run `setup_env.sh` inside the helper pod.
3. Copy the dataset to `/data/raw` and the code with `NAMESPACE=<ns> POD=<helper pod> infra/cluster/sync_code.sh`.
4. Generate and apply one Job per stage, e.g.

   ```bash
   NAMESPACE=<ns> RUNTIME_CLASS=nvidia python infra/cluster/make_job.py ablation 450 20 > job-ablation.yaml
   kubectl apply -f job-ablation.yaml
   ```

`run_index.py` runs entry `$JOB_COMPLETION_INDEX` of the job list and skips it if its output already exists, so a Job can be re-applied to resume. Each process caps its GPU memory at 7,000 MB (`KDEE_GPU_MEM_MB`) and chooses the least loaded GPU of its node under a lock on the shared volume (`common/runtime.py`), so several runs share one GPU. Order: teacher, then topologies, ablation and baselines (all three need the teacher), then the analyses.
