# bash run.sh WORLDS LONGWORLDS OUT : scored runs, 4 at once. Every line of OUT is one run; a repeat continues
cd "$(dirname "$0")"; sha256sum -c SHA256 || exit 1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR=$PWD/nb PY=../venv/bin/python; mkdir -p $3
$PY bench.py 0 1 1-1 3 0 1 true $3/warm.txt
for a in 0 1 2 3; do ($PY bench.py $a 4 $1 3,10 0 20 Estrict $3/a$a.txt; $PY bench.py $a 4 $1 3,10 0,.01,.03 20 true+E+EP+Ebits+E0 $3/a$a.txt; $PY bench.py $a 4 $1 3,10 0,.01,.03 20 P+Prand+Pbits+P3free+true $3/b$a.txt; $PY nbench.py $a 4 $1 3,10 0,.01,.03 20 n:gate=1 $3/n$a.txt; $PY nbench.py $a 4 $2 10 0 200 n:gate=1 $3/long$a.txt) & done; wait; echo done > $3/done
