#!/bin/bash
# Install uv and the locked environment on the shared volume (run once, inside a pod that mounts it at /data;
# pyproject.toml and uv.lock must be copied to /data/env first)
set -euo pipefail
export UV_INSTALL_DIR=/data/tools/uv UV_PYTHON_INSTALL_DIR=/data/tools/python UV_CACHE_DIR=/data/tools/uv-cache
export UV_PROJECT_ENVIRONMENT=/data/env/.venv
if [ ! -x /data/tools/uv/uv ]; then curl -LsSf https://astral.sh/uv/0.9.22/install.sh | env INSTALLER_NO_MODIFY_PATH=1 sh; fi
/data/tools/uv/uv --version
/data/tools/uv/uv python install 3.11.11
cd /data/env && /data/tools/uv/uv sync --frozen
/data/env/.venv/bin/python -c "import tensorflow as tf, tensorflow_model_optimization as t, sklearn, numpy, hdf5storage; print('TF', tf.__version__, 'tfmot', t.__version__, 'sklearn', sklearn.__version__, 'numpy', numpy.__version__); print('GPUs', tf.config.list_physical_devices('GPU'))"
