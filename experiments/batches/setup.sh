#!/bin/bash
# One virtual environment for all batches: bash batches/setup.sh DIR. Prints a fingerprint of the data,
# which must be the same on every machine.
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
command -v uv >/dev/null || pip install -q uv
[ -d "$1" ] || uv venv -q --python 3.13 "$1"
VIRTUAL_ENV="$1" uv pip install -q numpy==2.5.5 numba==0.68.1 scipy requests matplotlib mnist1d==0.0.2.post1 scikit-learn==1.10.0
cd "$here" && PYTHONDONTWRITEBYTECODE=1 "$1/bin/python" -c "
import hashlib
from scaling import mnist1d
for s in (7, 50):
    print('data', s, hashlib.sha256(b''.join(x.tobytes() for x in mnist1d(4000, 8, s))).hexdigest()[:16])"
