"""The test of the local rule: python local_test.py CELLS_FROM CELLS_TO; worlds 6 to 10 of every seed. One line per world, cell, order and setting"""
import sys
from shared_local import *
SEEDS = [int(x) for x in (sys.argv[3].split(',') if len(sys.argv) > 3 else '206,207,208,209,210,211'.split(','))]; WS = [1000 * s + w for s in SEEDS for w in range(6, 11)]
BASE = (5, 8, 'local'); CELLS = []
for T, E in ((20, 100), (20, 300), (20, 1000), (5, 1200), (40, 150), (40, 500)): CELLS.append((T, E, False, [BASE]))
for E in (300, 1000): CELLS.append((20, E, True, [BASE]))
CELLS.append((20, 1000, False, [(4, 4, 'local'), (6, 16, 'local'), (6, 30, 'local'), (8, 64, 'local'), (5, 8, 'exact')])); CELLS.append((20, 300, False, [(5, 8, 'exact')])); CELLS.append((20, 1000, True, [(8, 64, 'local'), (5, 8, 'exact')]))
for T, E, split, sets in CELLS[int(sys.argv[1]):int(sys.argv[2])]:
    for s in WS:
        w, fs, ts = make(T, E, s, split=split); true = ts.loss(w.S, w.g, w.K); vis = same_partition(w.visible(fs), w.g); runs = []
        if sets[0] == BASE: x, g = ts.table(w.S, w.K, 'sum', 6, s); runs.append(('exact sum', 'stored', g, 0))
        for b, th, rd in sets:
            for o in ('mixed', 100, 'blocks'): g, f = setting(ts, w, orders(o, T, E, np.random.default_rng([s, 1])), s, b, th, reader=rd, leak=.99); runs.append((f'{rd} {b} bits {th}', o, g, f))
        for name, o, g, f in runs:
            a, b = compare(w.S, g, w.S, w.g); x = (ts.loss(w.S, g, w.K) - true) / E; print(json.dumps(dict(T=T, E=E, split=split, world=s, rule=name, order=o, right=bool(a), entries=round(float(b), 3), lost_first=round(float(x[:T // 2].mean()), 4), lost_second=round(float(x[T // 2:].mean()), 4), flips=int(f), visible=vis)), flush=True)
