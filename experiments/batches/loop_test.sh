# Frozen test. Finished runs are skipped. ARM find: as frozen; plain: no changes proposed (one reader, one table to the end). Usage: loop_test.sh ARM DATA...
S=/tmp/claude-0/s/445433209926/scratchpad; cd $S/F/experiments; arm=$1; shift
export PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR=$S/nc5 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
extra=; [ $arm = plain ] && extra="--rivals 0"
for d in "$@"; do for w in sum10 alternate three mirror; do f=$S/T1/${arm}_${w}_$d.txt; grep -q DONE $f 2>/dev/null || echo "$w $d $f"; done; done |
xargs -P 4 -L 1 sh -c '$0 loop_circuit.py learn --world $2 --data $3 --seed 1 '"$extra"' > $4.part 2>&1 && echo DONE >> $4.part && mv $4.part $4' $S/ENV/bin/python x
