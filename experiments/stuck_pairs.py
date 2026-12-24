"""
What keeps a circuit stuck: every single change of a used slot (wire A, wire B or table), and pairs of changes,
judged exactly on the common set of wide_grow.py (loss, numbers wrong). Pairs: the best `top` single changes
of different slots with each other, and every "new gate into an unused slot j + one used slot reads j" with the
new gate's wires drawn from `draws` random pairs of signals and all 16 tables, the reader's best table.
  python stuck_pairs.py NAME circuit.npz seed=902 top=60 draws=100
"""
import sys, time, itertools
import numpy as np
import root_data as rdat
from wide_descent import Wide
O = dict(seed=900, top=60, draws=100, cper=512, tops=6, rand=0)


def main(name, path, p):
    z = np.load(path); votes = int(z['votes']); c = [np.atleast_2d(z[k]).astype(np.int64).copy() for k in 'ABT']; K = c[0].shape[1]
    common = rdat.draw(name, p['tops'], p['cper'], np.random.default_rng(p['seed'] + 10 ** 6))
    s = Wide(name, common, K, votes)
    L0 = s.loss(c); w0 = s.wrong(c); up = s.used(c)[0]; used = np.flatnonzero(up); free = np.flatnonzero(~up)
    print(f'{path}: loss {L0:.1f}, {100 * w0[0]:.1f}% numbers {100 * w0[1]:.2f}% bits wrong, {len(used)} slots used of {K}', flush=True)

    def try_(ch):
        old = [(q, k, c[q][0, k]) for q, k, v in ch]
        for q, k, v in ch: c[q][0, k] = v
        L = s.loss(c)
        for q, k, v in old: c[q][0, k] = v
        return L
    t = time.time(); singles = []
    for k in used:
        for q in (0, 1):
            for v in range(s.own + k):
                if v != c[q][0, k]: singles.append((try_([(q, k, v)]), q, k, v))
        for v in range(16):
            if v != c[2][0, k]: singles.append((try_([(2, k, v)]), 2, k, v))
    singles.sort()
    print(f'  {len(singles)} single changes in {time.time() - t:.0f}s; best: ' + ', '.join(f'{L - L0:+.1f} ({"ABT"[q]}{k}={v})' for L, q, k, v in singles[:5]), flush=True)
    # pairs among the best singles of different slots
    t = time.time(); best = []
    top = singles[:p['top']]
    for (L1, q1, k1, v1), (L2, q2, k2, v2) in itertools.combinations(top, 2):
        if k1 == k2 and q1 == q2: continue
        L = try_([(q1, k1, v1), (q2, k2, v2)]); best.append((L, f'{"ABT"[q1]}{k1}={v1} + {"ABT"[q2]}{k2}={v2}'))
    best.sort()
    print(f'  {len(best)} pairs of good singles in {time.time() - t:.0f}s; best: ' + ', '.join(f'{L - L0:+.1f} ({d})' for L, d in best[:3]), flush=True)
    # a new gate in an unused slot j, read by one used slot k > j (wire A or B), all tables of both
    t = time.time(); rng = np.random.default_rng(1); best2 = []
    for k in used:
        js = free[free < k]
        if not len(js): continue
        j = int(js[0]); saved = [w[0, j] for w in c]
        for _ in range(p['draws'] // max(1, len(used)) + 1):
            a, b = rng.integers(0, s.own + j, 2)
            for tj in range(1, 15):
                c[0][0, j], c[1][0, j], c[2][0, j] = a, b, tj
                for q in (0, 1):
                    for tk in range(16):
                        L = try_([(q, k, s.own + j), (2, k, tk)]); best2.append((L, f'gate{j}=T{tj}({a},{b}) read by {"AB"[q]}{k} T{tk}'))
        c[0][0, j], c[1][0, j], c[2][0, j] = saved
    best2.sort()
    if p['rand']:  # random pairs of any two single changes, and both wires of one slot at once (any table)
        t = time.time(); r3 = []; ch = [(q, k, v) for _, q, k, v in singles]
        for _ in range(p['rand']):
            if rng.random() < .5:
                x, y = rng.choice(len(ch), 2, replace=False); a, b = ch[x], ch[y]
                if a[:2] == b[:2]: continue
                r3.append((try_([a, b]), f'{"ABT"[a[0]]}{a[1]}={a[2]} + {"ABT"[b[0]]}{b[1]}={b[2]}'))
            else:
                k = int(rng.choice(used)); a, b = rng.integers(0, s.own + k, 2); tk = int(rng.integers(16))
                r3.append((try_([(0, k, a), (1, k, b), (2, k, tk)]), f'slot{k}=T{tk}({a},{b})'))
        r3.sort(); better = sum(L < L0 - 1e-6 for L, _ in r3)
        print(f'  {len(r3)} random pairs in {time.time() - t:.0f}s, {better} lower the loss; best: ' + ', '.join(f'{L - L0:+.1f} ({d})' for L, d in r3[:3]), flush=True)
    print(f'  {len(best2)} new-gate pairs in {time.time() - t:.0f}s; best: ' + ', '.join(f'{L - L0:+.1f} ({d})' for L, d in best2[:3]), flush=True)
    return L0, singles[0][0], best[0][0] if best else None, best2[0][0] if best2 else None


if __name__ == '__main__':
    for x in sys.argv[3:]: k, v = x.split('='); O[k] = type(O[k])(v)
    main(sys.argv[1], sys.argv[2], O)
