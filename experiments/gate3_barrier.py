"""Diagnosis with the three-input reference (gate3_reference.py), as protect_barrier.py did for two-input gates. Diagnosis only.
  python gate3_barrier.py rank N                  # rank of the right repair of one damaged gate, N cases per damage
  python gate3_barrier.py steep 1,2,4 REPEATS     # repair of damaged gates by steepest descent (each slot: the best 64 triples by first order, scored exactly)
  python gate3_barrier.py energy SEED             # loss + description of both references on root_data.py's common set
"""
import sys, time, math, random, multiprocessing as mp
import numpy as np
from pair_descent import rd, table
from triple_descent import Set3
import gate3_reference as g3, check_root3 as cr3
L = table(5, 1.); PRICE = .2
CORE = [0, 1, 2, 3, 4, 5, 6, 19, 20]   # the 9 gates outside the vote buffers


def task(seed, n, C, mode=1):
    X, Y = rd.data('root(a)', n, C, np.random.default_rng(seed)); return Set3('root(a)', [(n, X, Y)], 24, 5, mode)


def damage(H, s, rng, ks):
    c = [w.copy() for w in H]; own = s.codes - s.K
    for k in ks: c[0][k], c[1][k], c[2][k], c[3][k] = rng.integers(own + k), rng.integers(own + k), rng.integers(own + k), rng.integers(1, 255)
    return c


def right(c, bits=12, cnt=200):
    z = dict(zip('ABCT', c)); r = random.Random(3); n = bits // 2
    return all(cr3.root(z, a, n) == math.isqrt(a) for a in [r.getrandbits(bits) for _ in range(cnt)])


def steep(args):
    m, seed = args; rng = np.random.default_rng(seed); s = task(seed, 5, 256); H = list(g3.build()); unit = PRICE * s.nats()
    c = damage(H, s, rng, rng.choice(CORE, m, replace=False)); steps = 0
    E = s.probe(L, c)[0]
    while steps < 30:
        e, out = s.steepest(L, c, unit, 64)
        if out[0] < 0: break
        k = out[0]; c[0][k], c[1][k], c[2][k], c[3][k] = out[1:]; steps += 1
    return right(c), steps


def rank(args):
    mode, seed, N = args; rng = np.random.default_rng(seed); s = task(seed, 5, 256, mode); H = list(g3.build()); out = []
    for k in CORE:
        for _ in range(N):
            c = damage(H, s, rng, [k]); w = sorted(int(H[q][k]) for q in range(3))
            # the right gate as (sorted wires, table) — the table re-indexed for sorted wires
            perm = np.argsort([int(H[q][k]) for q in range(3)], kind='stable'); t0 = int(H[3][k]); tt = 0
            for p in range(8):
                bits = [(p >> j) & 1 for j in range(3)]; orig = [0, 0, 0]
                for j in range(3): orig[perm[j]] = bits[j]
                tt |= (t0 >> (orig[0] + 2 * orig[1] + 4 * orig[2]) & 1) << p
            r, tot = s.rank(L, c, k, (*w, tt)); out.append((k, r, tot))
    return out


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'rank':
        N = int(sys.argv[2])
        with mp.get_context('fork').Pool(4) as pool:
            for mode, nm in ((0, 'summed'), (1, 'up to first mistake')):
                r = sum(pool.map(rank, [(mode, i, N) for i in range(4)]), []); rr = np.array([x[1] for x in r]); tot = r[0][2]
                print(f'{nm}: rank of the right repair among {tot} triples: median {np.median(rr):.0f}, quartiles {np.percentile(rr, [25, 75]).round()}, best 64: {(rr < 64).sum()} of {len(rr)}, best 1000: {(rr < 1000).sum()}', flush=True)
                print('  by slot', {k: int(np.median([x[1] for x in r if x[0] == k])) for k in CORE}, flush=True)
    if what == 'steep':
        ms = [int(m) for m in sys.argv[2].split(',')]; reps = int(sys.argv[3])
        with mp.get_context('fork').Pool(4) as pool:
            for m in ms:
                t = time.time(); r = pool.map(steep, [(m, i) for i in range(reps)], chunksize=1)
                print('three-input, price', PRICE, 'damaged', m, 'recovered', sum(x[0] for x in r), 'of', reps, 'steps', [x[1] for x in r], f'{time.time() - t:.0f}s', flush=True)
    if what == 'energy':
        import root_data as rdat, repeat_exchange as rx, root_reference as rr
        seed = int(sys.argv[2]); common = rdat.draw('root(a)', 6, 512, np.random.default_rng(seed + 10 ** 6))
        s3 = Set3('root(a)', common, 24, 5, 1); c3 = list(g3.build()); l3 = s3.probe(L, c3)[0]
        s2 = rx.Set('root(a)', common, 24, 5, 1); c2 = [w.astype(np.int64) for w in rr.hand()]; l2 = s2.probe(L, c2, 0, 0)[0]
        u2 = PRICE * (2 * np.log(s2.codes) + np.log(16)); u3 = PRICE * s3.nats()
        print(f'two-input reference: loss {l2:.0f}, 16 gates x {u2:.2f} = {16 * u2:.0f}, total {l2 + 16 * u2:.0f}, wrong {s2.wrong(c2)}')
        print(f'three-input reference: loss {l3:.0f}, 12 gates x {u3:.2f} = {12 * u3:.0f}, total {l3 + 12 * u3:.0f}, wrong {s3.wrong(c3)} of {s3.C}')
