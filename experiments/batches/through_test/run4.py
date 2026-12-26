"""python run4.py SEED START SECONDS FOLDER [tied|own|constant]"""
import sys, time, pickle, numpy as np, compose as C, blocks_unknown as B, after_task as task
s, i, seconds, out = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]; way = sys.argv[5] if len(sys.argv) > 5 else 'tied'; C.warm(); A = C.full_adder()
X, Y, Z, W = task.data(s, i); tr = task.after(task.block(s, 5, 8, 2), 12, 5, 0, s); true = [(set(r[1] for r in a), c) for c, (_, a) in enumerate(tr[2][1][:5])]
b = B.Unknown(A, X[:, :60], Y[:, :60], 0, way=way); b.search(time.time() + 1, 2)  # compile
place = lambda c: {(2 * c) % 5, (2 * c + 1) % 5}
hits = lambda f: sum(any(set(l) == t and {x // 2, y // 2} == place(c) for t, c in true) for l, x, y in f['calls'])  # for the log only
def log(kind, t, a, b_, F): events.append((kind, t, a, b_, [hits(f) for f in F])); print(" ", *events[-1][:3], str(b_)[:60], 'right calls', events[-1][4][:12], flush=True)
events = []; t0 = time.time(); u = B.Unknown(A, X, Y, i, log=log, way=way); f, done = u.search(t0 + seconds); found = time.time() - t0
p = u.program(f, seed=i) if way != 'own' else [[5, [], []]]; total = time.time() - t0; run = lambda X: np.array(C.run_plain(p, 2, list(X))) if way != 'own' else u.answers(f, X); num = lambda A: (A.astype(int) * (1 << np.arange(12))[:, None]).sum(0)
every = np.array(C.bits_of(np.arange(4096), 12)); un = every[:, ~np.isin(np.arange(4096), num(X))]; truth = lambda X: np.array(C.run_plain(tr, 2, list(X)))
w = [100 * float((run(q) != truth(q)).any(0).mean()) for q in (X, Z, un)]
print(f'after {s} {way} start {i} | {"RIGHT" if w[2] == 0 else "wrong"} | wrong shown {w[0]:.1f} test {w[1]:.1f} not shown {w[2]:.1f} % | right calls {hits(f)} | found {found:.0f} s, as gates {total:.0f} s | gates of S {len(p[0][1])}', flush=True)
pickle.dump(dict(s=s, way=way, i=i, w=w, found=found, total=total, done=done, hits=hits(f), events=events, p=p), open(f'{out}/{s}_{way}_{i}.pkl', 'wb'))
