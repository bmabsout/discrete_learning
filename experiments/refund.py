"""
Nats that a two-part code charges only for the order of things: ln of (a lower bound on) the number of circuits that are this one
with other names. All of them have the same loss, so  loss + code - refund  is still an upper bound on the free energy
-ln sum_c exp(-code(c) - loss(c)), if the code gives every one of them the same length. That holds for ln 16 for each table and
ln(wires it could have) for each wire that is read, gates at work only.

  refund(d, at, A, B, T, votes)            one circuit for all positions: A, B, T of length K
  the same with rows (zones, K)            zones that share gates: a gate whose rows are equal has one version for both zones
  refund_separate(d, at, A, B, T, votes)   rows (circuits, K), nothing shared: every circuit has its own orderings, so a sum

d inputs, at: start of each layer among the signals, inputs first, end last (Circuit.at). The last layer is J classes x `votes` gates.
Moves that are counted: a gate goes to any place of its layer (also one that is not at work), a vote to any place of its class;
the wires of a gate are swapped, for each version; a hidden gate is negated, in all zones at once.
Different moves can give the same circuit only if they permute gates that compute the same expression in every zone, so the
count is divided by the factorials of how often each expression occurs.
Python 3 and the standard library only.   python refund.py check
"""
import math
import random
from collections import Counter

READS = [0, 3, 3, 2, 3, 1, 3, 3, 3, 3, 1, 3, 2, 3, 3, 0]  # by table (bit a + 2 b): 1 reads wire A, 2 wire B


def swap(t):
    return (t & 9) | ((t & 2) << 1) | ((t & 4) >> 1)


def at_work(d, at, A, B, T):
    live = [False] * at[-2] + [True] * (at[-1] - at[-2])
    for k in range(at[-1] - 1, d - 1, -1):
        if live[k]:
            r = READS[T[k - d]]
            if r & 1:
                live[A[k - d]] = True
            if r & 2:
                live[B[k - d]] = True
    return live


def read(a, b, t):
    """The gate without what it does not read"""
    r = READS[t]
    return a if r & 1 else -1, b if r & 2 else -1, t


def refund(d, at, A, B, T, votes):
    d, votes, at = int(d), int(votes), [int(x) for x in at]
    rows = [[[int(x) for x in r] for r in (w if hasattr(w[0], '__len__') else [w])] for w in (A, B, T)]
    zones = list(zip(*rows))
    live = [at_work(d, at, *z) for z in zones]
    plain = [[(i, 0) for i in range(d)] for _ in zones]  # expression of each signal and whether it is the negated one
    known, n = {}, 0.
    for l in range(1, len(at) - 1):
        hidden = l < len(at) - 2
        for lo, hi in ([(at[l], at[l + 1])] if hidden else [(s, s + votes) for s in range(at[l], at[l + 1], votes)]):
            seen = Counter()
            for k in range(lo, hi):
                key = []
                for z, on, names in zip(zones, live, plain):
                    if not on[k]:
                        names.append(None)
                        key.append(None)
                        continue
                    a, b, t = (w[k - d] for w in z)
                    r = READS[t]
                    (x, i), (y, j) = names[a] if r & 1 else (-1, 0), names[b] if r & 2 else (-1, 0)
                    t = sum((t >> (q ^ i ^ 2 * j) & 1) << q for q in range(4))
                    turned = t & 1 if hidden else 0
                    t = 15 - t if turned else t
                    if x > y or x == y and swap(t) < t:  # two gates may read the same expression from two places
                        x, y, t = y, x, swap(t)
                    e = known.setdefault((l, x, y, t), d + len(known))
                    names.append((e, turned))
                    key.append(e)
                if any(e is not None for e in key):
                    seen[tuple(key)] += 1
                    n += math.log(2) * hidden
                    versions = {read(*(w[k - d] for w in z)) for z, on in zip(zones, live) if on[k]}
                    other = {(b, a, swap(t)) for a, b, t in versions}
                    if not versions & other:  # swapping one version never gives another one
                        n += math.log(2) * len(versions)
            used = sum(seen.values())
            n += math.lgamma(hi - lo + 1) - math.lgamma(hi - lo - used + 1) - sum(math.lgamma(m + 1) for m in seen.values())
    return n


def refund_separate(d, at, A, B, T, votes):
    return sum(refund(d, at, a, b, t, votes) for a, b, t in zip(A, B, T))


def about(widths, used):
    """Without a circuit, slightly too much: `used` gates at work in layers of these widths (votes: one entry for each class)"""
    return sum(math.lgamma(w + 1) - math.lgamma(w - u + 1) + 2 * math.log(2) * u for w, u in zip(widths, used))


def orbit(d, at, zones, votes):
    """Counts the circuits by making them all"""
    K, last = at[-1] - d, at[-2]

    def bare(zones):
        return tuple(tuple(read(a, b, t) if on else None for a, b, t, on in zip(*z, at_work(d, at, *z)[d:])) for z in zones)
    layer = [max(l for l in range(len(at)) if at[l] <= d + k) for k in range(K)]
    first = tuple(tuple(map(tuple, z)) for z in zones)
    seen, todo = {bare(first)}, [first]
    while todo:
        s, out = todo.pop(), []
        for i in range(K):
            on = [at_work(d, at, *z)[d + i] for z in s]
            forms = [read(*(w[i] for w in z)) if o else None for z, o in zip(s, on)]
            others = {(b, a, swap(t)) for a, b, t in filter(None, forms)}
            for v in set(filter(None, forms)):
                if others & set(filter(None, forms)):
                    continue
                new = [[list(w) for w in z] for z in s]
                for z, f in zip(new, forms):
                    if f == v:
                        z[0][i], z[1][i], z[2][i] = z[1][i], z[0][i], swap(z[2][i])
                out.append(new)
            if d + i < last:
                new = [[list(w) for w in z] for z in s]
                for A, B, T in new:
                    T[i] = 15 - T[i]
                    for k in range(K):
                        if A[k] == d + i:
                            T[k] = (T[k] & 5) << 1 | (T[k] & 10) >> 1
                        if B[k] == d + i:
                            T[k] = (T[k] & 3) << 2 | (T[k] & 12) >> 2
                out.append(new)
            for k in range(i + 1, K):
                if layer[i] == layer[k] and (d + i < last or (d + i - last) // votes == (d + k - last) // votes):
                    to = {d + i: d + k, d + k: d + i}
                    new = [[list(w) for w in z] for z in s]
                    for A, B, T in new:
                        for w in (A, B, T):
                            w[i], w[k] = w[k], w[i]
                        A[:], B[:] = [to.get(x, x) for x in A], [to.get(x, x) for x in B]
                    out.append(new)
        for new in out:
            f = bare(new)
            if f not in seen:
                seen.add(f)
                todo.append(tuple(tuple(map(tuple, z)) for z in new))
    return len(seen)


def check():
    for zones in (1, 2):
        share = []
        for seed in range(80):
            rng = random.Random(seed)
            d, at, votes = 3, [0, 3, 5, 6, 8] if seed % 2 else [0, 3, 5, 9], 2
            K = at[-1] - d
            below = [max(x for x in at if x <= d + k) for k in range(K)]
            one = [[rng.randrange(b) for b in below], [rng.randrange(b) for b in below], [rng.randrange(16) for _ in below]]
            all_zones = [one]
            for _ in range(zones - 1):
                z = [list(w) for w in one]
                for k in range(K):
                    if rng.random() < .5:
                        z[0][k], z[1][k], z[2][k] = rng.randrange(below[k]), rng.randrange(below[k]), rng.randrange(16)
                all_zones.append(z)
            exact = orbit(d, at, all_zones, votes)
            mine = math.exp(refund(d, at, *([z[i] for z in all_zones] for i in range(3)), votes))
            assert mine <= exact * (1 + 1e-9), (zones, seed, mine, exact)
            share.append(mine / exact)
        assert sum(s > .999 for s in share) > 30
        print(f'{zones} zone(s), 80 small circuits: never more than there are; exact in {sum(s > .999 for s in share)}, smallest share {min(share):.2f}')


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['check']:
        check()
