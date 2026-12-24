"""
Run a list of experiments, some at a time, and collect their result lines.

  python batches/run.py batches/NAME.txt LOG [--jobs 4] [--minutes 110]

Every line of the file is a command without `python`. Lines that are already in the log are
skipped, so the same command continues after a stop. After --minutes no new run is started.
"""
import argparse
import os
import subprocess
import sys
import threading
import time

p = argparse.ArgumentParser()
p.add_argument('batch')
p.add_argument('log')
p.add_argument('--jobs', type=int, default=4)
p.add_argument('--minutes', type=float, default=110.)
a = p.parse_args()
one = {k: '1' for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS')}
env = {**os.environ, **one, 'PYTHONDONTWRITEBYTECODE': '1', 'NUMBA_CACHE_DIR': os.path.abspath(a.log) + '.cache'}
done = {x.split(' || ')[0] for x in open(a.log)} if os.path.exists(a.log) else set()
lines = [x.split('#')[0].strip() for x in open(a.batch)]
todo, lock, start = [x for x in lines if x and x not in done], threading.Lock(), time.time()
print(len(todo), 'to do,', len(done), 'done before', flush=True)


def work():
    while True:
        with lock:
            if not todo or time.time() - start > 60 * a.minutes:
                return
            line = todo.pop(0)
        r = subprocess.run([sys.executable, *line.split()], env=env, capture_output=True, text=True)
        out = ' / '.join(r.stdout.strip().splitlines()) if r.returncode == 0 else None
        with lock:
            if out is None:  # not in the log, so that it is tried again
                print('FAILED', line, r.stderr[-800:], flush=True)
                continue
            with open(a.log, 'a') as f:
                f.write(f'{line} || {out}\n')
            print(f'{(time.time() - start) / 60:.0f} min |', line, '||', out, flush=True)


threads = [threading.Thread(target=work) for _ in range(a.jobs)]
[t.start() for t in threads]
[t.join() for t in threads]
print('left:', len(todo))
