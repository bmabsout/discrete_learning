"""The `after` task: python after_task.py prints hashes. Needs compose.py (0e2a85b51cc3eb91...) beside it"""
import hashlib
import numpy as np
import compose as C
from compose import Body, XOR, ZERO


def block(seed, k, g, m):
    rng = np.random.default_rng([seed, k, g, m])
    z = [v for v in C.bits_of(np.arange(1 << k), k)]
    while True:
        b = Body(k); s = [b.p[i] for i in rng.permutation(k)]
        for j in range(g // 2):
            i, a, c = rng.choice(len(s[-(k):]), 3, replace=False); t = s[-k:]
            s.append(b.gate(XOR, t[i], b.gate(int(rng.choice([8, 14, 2, 4, 11, 13, 7, 1])), t[a], t[c])))
        r = b.end(s[-m:]); y = np.array(C.run_plain([r], 0, z))
        d = np.array([(y != np.array(C.run_plain([r], 0, [v ^ (i == p) for i, v in enumerate(z)]))).mean(1) for p in range(k)])
        lin = max(abs((y ^ (np.array(z)[[i for i in range(k) if w >> i & 1]].sum(0) & 1)).mean(1) - .5).max() for w in range(1 << k))
        if d.min() > .2 and abs(y.mean(1) - .5).max() < .2 and lin < .45: return r


def after(S, n, bits, uses, seed):
    rng = np.random.default_rng([seed, 4]); m = Body(n); p = m.p; r = []
    while len(r) < 2 * bits: r += m.call(0, [p[i] for i in rng.permutation(n)[:S[0]]], len(S[2]))
    c, o = ZERO, []
    for i in range(bits):
        s, c = m.call(1, [r[i], r[bits + i], c], 2); o.append(s)
    return [S, C.full_adder(), m.end(o + [c])]


def data(n, k):
    """instance n, start k: X (12, 500), Y (6, 500) to learn, Z (12, 4000), W (6, 4000) to test; uint8, row = bit, column = example"""
    truth = after(block(n, 5, 8, 2), 12, 5, 0, n)
    f = lambda X: np.array(C.run_plain(truth, 2, list(X)))
    rng = np.random.default_rng([n, 11, k])
    X = rng.integers(0, 2, (12, 500)); Z = rng.integers(0, 2, (12, 4000))
    return [np.ascontiguousarray(a).astype(np.uint8) for a in (X, f(X), Z, f(Z))]


if __name__ == '__main__':
    for n in (7, 12, 24, 25, 27, 29):
        print(n, *[hashlib.sha256(a.tobytes()).hexdigest()[:16] for a in data(n, 0)])
