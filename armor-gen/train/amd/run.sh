#!/bin/bash
# run.sh PYTHON-ARGS: this folder's Python with the settings its card needs. Keeps every cache in this folder.
here=$(cd "$(dirname "$0")" && pwd)
[ "$(cat "$here/chip")" = gfx1030 ] && export HSA_OVERRIDE_GFX_VERSION=10.3.0
export HSA_ENABLE_SDMA=0 PYTORCH_CUDA_ALLOC_CONF= XDG_CACHE_HOME=$here/cache YOLO_CONFIG_DIR=$here/cache/yolo MPLCONFIGDIR=$here/cache/mpl
export MIOPEN_USER_DB_PATH=$here/cache/miopen/db MIOPEN_CUSTOM_CACHE_DIR=$here/cache/miopen/kernels
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$YOLO_CONFIG_DIR"
exec "$here/env/bin/python" "$@"
