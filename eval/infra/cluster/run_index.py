"""Entry point of every pod of an Indexed Job: picks job number $JOB_COMPLETION_INDEX from
/data/code/infra/jobs/<name>.json and runs it, unless its declared output already exists (so a re-applied Job resumes
instead of redoing work).
Each job is {"cmd": [argv...], "out": "<file that exists when the job is done>"}."""
import json
import os
import subprocess
import sys

name = sys.argv[1]
jobs = json.load(open(f"/data/code/infra/jobs/{name}.json"))
i = int(os.environ["JOB_COMPLETION_INDEX"])
job = jobs[i]
print(f"[{name} #{i}] {' '.join(job['cmd'])}", flush=True)
if job.get("out") and os.path.exists(job["out"]):
    print(f"[{name} #{i}] output exists, skipping: {job['out']}", flush=True)
    sys.exit(0)
sys.exit(subprocess.call([sys.executable] + job["cmd"], cwd="/data/code"))
