"""Round 7: the demand move on a stuck circuit, every used slot, judged on the common set (real loss).
python demand_on_stuck.py circuit.npz NAME seed beam"""
import sys, numpy as np, root_data as rdat
from wide_descent import Wide
import demand_module as dm
path, name, seed, beam = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
z = np.load(path); c = [np.atleast_2d(z[k]).astype(np.int64).copy() for k in 'ABT']; K = c[0].shape[1]
w = Wide(name, rdat.draw(name, 6, 512, np.random.default_rng(seed + 10 ** 6)), K, int(z['votes']))
L0 = w.loss(c); lv = w.live(c); use = lv[w.d:].reshape(w.M, K); used = use.any(0); rng = np.random.default_rng(0)
print(f'{path}: loss {L0:.1f}, wrong {100 * w.wrong(c)[0]:.1f}%')
res = []
for k in np.flatnonzero(used):
    rows = np.flatnonzero(use[:, k]).astype(np.int64); w.loss(c); q, _ = w.flips(c, w.d + rows * K + k); w.loss(c)
    c0 = [x.copy() for x in c]; d, k2, nu = dm.make_room(w, c, used, int(k)); assert abs(w.loss(d) - L0) < 1e-6, "relabel changed the loss"
    for q_ in range(3): c[q_][:] = d[q_]
    lv2 = w.live(c); use2 = lv2[w.d:].reshape(w.M, K); used2 = use2.any(0); rows = np.flatnonzero(use2[:, k2]).astype(np.int64); w.loss(c); q, _ = w.flips(c, w.d + rows * K + k2); w.loss(c)
    r = dm.module_move(w, c, rng, int(k2), q, rows, used2, "demand", beam, 3)
    if r is None: print(f"  slot {k}: no positive gain"); [c[q_].__setitem__(slice(None), c0[q_]) for q_ in range(3)]; continue
    writes, size, g, spec = r; old = [(j, *(int(c[q_][0, j]) for q_ in range(3))) for j, *_ in writes]
    for j, a, b, t in writes: c[0][0, j], c[1][0, j], c[2][0, j] = a, b, t
    L = w.loss(c); wr = w.wrong(c)[0]
    for q_ in range(3): c[q_][:] = c0[q_]
    res.append((L - L0, int(k), size, spec[0], g, wr))
    print(f'  slot {k}: module {spec[0]} size {size}, first-order gain {g:.1f}, real change {L - L0:+.1f}, wrong after {100 * wr:.1f}%', flush=True)
res.sort(); print('best real change:', res[:3])
