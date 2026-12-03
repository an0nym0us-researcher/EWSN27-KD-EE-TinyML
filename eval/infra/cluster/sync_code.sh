#!/bin/bash
# Copy this repository (without results) to /data/code on the shared volume through a running helper pod
# that mounts it at /data. usage: NAMESPACE=<ns> POD=<pod> infra/cluster/sync_code.sh
set -euo pipefail
NAMESPACE=${NAMESPACE:-default}; POD=${POD:?set POD to a running pod that mounts the volume at /data}
cd "$(dirname "$0")/../.."
COPYFILE_DISABLE=1 tar cf - --exclude=results --exclude=hardware --exclude=.venv --exclude=__pycache__ --exclude='*.pyc' --exclude=.git . \
  | kubectl exec -i -n "$NAMESPACE" "$POD" -- bash -c 'mkdir -p /data/code && tar xf - -C /data/code'
kubectl exec -n "$NAMESPACE" "$POD" -- bash -c 'ls /data/code'
