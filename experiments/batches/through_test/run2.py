import sys, time, glob, pickle, numpy as np, compose as C, through, constant
from shapes import block, after
way, s, i, seconds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), 60.
C.warm()
def one(r):
    b = list(r)
    while any(k >= 16 for k, _ in b[-1][1]): b = C.inline(b, len(b) - 1, {j for j, (k, _) in enumerate(b[-1][1]) if k >= 16})
    return b[-1]
get = lambda q: one(pickle.load(open(glob.glob(f'../pair/out*/alone_{q}_plain_0.pkl')[0], 'rb'))[0][-1])
S, A = get(f'beside_{s}'), get('A_0'); true = block(s, 5, 8, 2); z = list(C.bits_of(np.arange(32), 5))
Kind = dict(through=through.Through, constant=constant.Constant).get(way)
assert (np.array(C.run_plain([S], 0, z)) == np.array(C.run_plain([true], 0, z))).all()
truth = after(true, 12, 5, 0, s); f = lambda p, X: np.array(C.run_plain(p, len(p) - 1, list(X)))
rng = np.random.default_rng([s, 11, i]); X = rng.integers(0, 2, (12, 500)); Z = rng.integers(0, 2, (12, 4000)); Y, YZ = f(truth, X), f(truth, Z)
D = C.make_data(X.astype(np.uint8), Y.astype(np.uint8)); known = C.score([S, A, truth[-1]], D, 2)[0]; wrong = lambda p, X, Y: 100 * (f(p, X) != Y).any(0).mean()
if Kind:  # compile before the clock starts
    q = np.random.default_rng(0).integers(0, 2, (6, 60)); w = Kind([C.full_adder()], q, f([C.full_adder(), C.adder(2, 2)][:1] + [[4, *C.adder(2, 2)[1:]]], q[:4]), 0); w.search(time.time() + 1)
t = time.time(); start, note, mid = [S, A, [12, [], [C.ZERO] * 6]], None, None
if Kind:
    start, note = Kind([S, A], X, Y, i).search(t + .75 * seconds); mid = wrong(start, Z, YZ)
found = time.time() - t
r, total, _ = C.learn(D, 12, 6, seconds - found, 3000 + i, 'nested', start, lib=2, heat=1. if Kind else 4.)
# where it fails: the chain, the first call, a later call, or the last part
real = {tuple(r[1] for r in a) for _, a in truth[-1][1][:5]}; stage = None
if Kind:
    calls = [tuple(r[1] for r in a) for k, a in start[-1][1] if k == 16 and all(r[0] == 1 for r in a)]; right = [c in real for c in calls]
    ch = [k for k, a in start[-1][1] if any(r[0] != 1 for r in a)]
    stage = 'right before (c)' if mid == 0 else 'chain' if (note['chain'][0], *note['chain'][2:6]) != (1, 1, 0, 1, 1) else 'first call' if not right or not right[0] else 'later call'
u = len({k for k, _ in r[-1][1] if k >= 16}); e = wrong(r, Z, YZ)
print(f'after {s} {way} start {i} | total {total:.1f} known {known:.1f} | new wrong {e:.2f}% | used {u} main {len(r[-1][1])} | search {found:.1f} s, wrong after it {mid} | {stage} {right if Kind else ''} | {time.time() - t:.0f} s | {note}', flush=True)
pickle.dump((s, way, i, total, known, e, u, found, mid, note, r, stage, start), open(f'res/{s}_{way}_{i}.pkl', 'wb'))
