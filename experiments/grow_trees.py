"""
Growing a Boolean formula by flips: "add a gate here" is a bit like any other.

In a tree every node has one path to the output, so the Boolean chain rule is exact.
For each example, r = +1 if flipping a node's value would fix the output, -1 if it
would break it and 0 if it would not matter. Any edit that changes the node on some
examples then gains exactly the sum of r over those examples. All ways to put a new
gate on all nodes with all candidate inputs come out of one matrix product.

Every step makes the edit with the best (examples fixed - price * gates added):
  grow      node -> gate(node, candidate), a candidate is an input or a gate of two inputs
  replace   node -> candidate
  prune     gate -> one of its two sides
  retype    AND <-> OR <-> XOR
and training stops by itself when nothing is worth its price.

That gets stuck when only several edits together help (parity). Because the gains of
all edits are known, we can also draw the next edit with probability ~ exp(gain / heat),
cool down to 0, and keep the best formula seen (`anneal`). Or give new structure a
trial period (`trial`): make a random edit, let the formula adjust for a few steps
without going back, and only then decide whether it was worth its price.

  python grow_trees.py check
  python grow_trees.py targets     known formulas with noisy labels, against decision trees
  python grow_trees.py price       what the price per gate does
  python grow_trees.py scale       does the size follow the size of the hidden formula?
  python grow_trees.py heat        settings of the annealing
  python grow_trees.py periods     how long new structure should be on trial
  python grow_trees.py adder       does free reuse of gates create a carry?
  python grow_trees.py luck        the adder with other seeds and another order
"""
import sys

import numpy as np

# Tree: ('in', index into candidates) or (op, left, right)
OPS = {'and': lambda a, b: a & b, 'or': lambda a, b: a | b, 'xor': lambda a, b: a ^ b,
       'nand1': lambda a, b: ~a & b, 'nor1': lambda a, b: ~a | b}  # these two negate the left side


def candidates(X, pairs, library=()):
    """
    All inputs, their negations, the constants, and optionally all gates of two inputs.
    The library holds (name, values) of gates that already exist: using them is free.
    """
    n, d = X.shape
    lits = [X[:, i] ^ s for i in range(d) for s in (False, True)]
    names = [('~' if s else '') + f'x{i}' for i in range(d) for s in (0, 1)]
    cols, size = lits + [np.zeros(n, bool), np.ones(n, bool)], [0] * (2 * d + 2)
    names += ['0', '1']
    if pairs:
        for i in range(2 * d):
            for j in range(i + 1, 2 * d):
                if i // 2 == j // 2:
                    continue
                for op, f in (('&', np.logical_and), ('|', np.logical_or)) + ((('^', np.logical_xor),) if i % 2 == 0 else ()):
                    cols.append(f(lits[i], lits[j]))
                    names.append(f'({names[i]} {op} {names[j]})')
                    size.append(1)
    for name, v in library:
        cols += [v, ~v]
        names += [name, '~' + name]
        size += [0, 0]
    return np.stack(cols, 1), names, np.array(size)


def size(t, C):
    return C[2][t[1]] if t[0] == 'in' else 1 + size(t[1], C) + size(t[2], C)


def show(t, C):
    if t[0] == 'in':
        return C[1][t[1]]
    a, b = show(t[1], C), show(t[2], C)
    return f"({'~' if t[0] in ('nand1', 'nor1') else ''}{a} { {'and': '&', 'or': '|', 'xor': '^', 'nand1': '&', 'nor1': '|'}[t[0]]} {b})"


def value(t, C):
    return C[0][:, t[1]] if t[0] == 'in' else OPS[t[0]](value(t[1], C), value(t[2], C))


def nodes(t, C, r, path=()):
    """Every node with its value and the exact effect r of flipping it on each example"""
    v = value(t, C)
    yield path, t, v, r
    if t[0] != 'in':
        f, a, b = OPS[t[0]], value(t[1], C), value(t[2], C)
        yield from nodes(t[1], C, r * (f(~a, b) != v), path + (1,))
        yield from nodes(t[2], C, r * (f(a, ~b) != v), path + (2,))


def put(t, path, new):
    if not path:
        return new
    parts = list(t)
    parts[path[0]] = put(t[path[0]], path[1:], new)
    return tuple(parts)


def edits(t, C, y, price, F, noise=None):
    """
    The best edit of every kind at every node: (gain after price, examples fixed, tree).
    Adding Gumbel noise to all gains makes the overall best one an exact random draw.
    """
    noise = noise or (lambda shape: 0.)
    out = value(t, C)
    N = list(nodes(t, C, np.where(out != y, 1., -1.)))
    V, R = np.stack([v for _, _, v, _ in N]), np.stack([r for *_, r in N])
    on, off = (R * V).astype(np.float32) @ F, (R * ~V).astype(np.float32) @ F  # the only expensive step
    one, zero = (R * V).sum(1)[:, None], (R * ~V).sum(1)[:, None]
    # Examples on which the new gate differs from the old node, weighted by r
    gains = {'and': one - on, 'or': off, 'xor': on + off, 'nand1': one + off, 'nor1': zero + one - on,
             'in': one - on + off}
    for kind, g in gains.items():
        for k, (path, node, _, _) in enumerate(N):
            cost = C[2] + 1 if kind != 'in' else C[2] - size(node, C)
            net = g[k] - price * cost + noise(g[k].shape)
            c = int(net.argmax())
            yield net[c], g[k, c], lambda path=path, node=node, kind=kind, c=c: put(
                t, path, ('in', c) if kind == 'in' else (kind, node, ('in', c)))
    for path, node, v, r in N:
        if node[0] == 'in':
            continue
        for side in (1, 2):
            g = (r * (value(node[side], C) != v)).sum()
            yield g + price * (size(node, C) - size(node[side], C)) + noise(()), g, lambda path=path, new=node[side]: put(t, path, new)
        for op in OPS:
            if op != node[0]:
                g = (r * (OPS[op](value(node[1], C), value(node[2], C)) != v)).sum()
                yield g + noise(()), g, lambda path=path, new=(op, node[1], node[2]): put(t, path, new)


def grow(X, y, price, pairs=True, limit=60, verify=False, library=()):
    C = candidates(X, pairs, library)
    F = C[0].astype(np.float32)
    t, steps = ('in', 2 * X.shape[1] + int(y.mean() > .5)), 0
    while size(t, C) < limit:
        net, gain, make = max(edits(t, C, y, price, F), key=lambda e: e[0])
        if net <= 1e-6:
            break
        new = make()
        if verify:
            assert gain == (value(t, C) != y).sum() - (value(new, C) != y).sum()
        t, steps = new, steps + 1
    return t, C, steps


def anneal(X, y, price, rng, steps=200, heat=40., limit=60, library=()):
    C = candidates(X, True, library)
    F = C[0].astype(np.float32)
    cost = lambda t: (value(t, C) != y).sum() + price * size(t, C)
    t = best = ('in', 2 * X.shape[1])
    for k in range(steps):
        h = heat * (1 - k / steps) ** 2
        t = max(edits(t, C, y, price, F, lambda shape: h * rng.gumbel(size=shape)), key=lambda e: e[0])[2]()
        if size(t, C) > limit:
            t = best
        if cost(t) < cost(best):
            best = t
    return finish(best, C, y, price, F), C, steps


def finish(t, C, y, price, F):
    while True:
        net, _, make = max(edits(t, C, y, price, F), key=lambda e: e[0])
        if net <= 1e-6:
            return t
        t = make()


def trial(X, y, price, rng, steps=200, period=5, heat=40., limit=60, library=()):
    C = candidates(X, True, library)
    F = C[0].astype(np.float32)
    cost = lambda t: (value(t, C) != y).sum() + price * size(t, C)
    best, used = finish(('in', 2 * X.shape[1]), C, y, price, F), 0
    while used < steps:
        t, seen = best, {best}
        for k in range(1 + period):
            noise = (lambda shape: heat * rng.gumbel(size=shape)) if k == 0 else None
            for _, _, make in sorted(edits(t, C, y, price, F, noise), key=lambda e: -e[0]):
                new = make()
                if new not in seen and size(new, C) <= limit:
                    break
            t, used = new, used + 1
            seen.add(t)
            if cost(t) < cost(best):
                best = t
                break
    return finish(best, C, y, price, F), C, used


def error(t, X, y, pairs=True):
    return 100 * (value(t, candidates(X, pairs)) != y).mean()


# ------------------------------------------------- targets

def random_formula(rng, d, gates):
    """A read-once formula: every input is used at most once"""
    parts = [(lambda X, i=i, s=s: X[:, i] ^ s) for i, s in zip(rng.permutation(d)[:gates + 1], rng.random(gates + 1) < .5)]
    while len(parts) > 1:
        i, j = sorted(rng.choice(len(parts), 2, replace=False))
        b, a, f = parts.pop(j), parts.pop(i), [np.logical_and, np.logical_or, np.logical_xor][rng.integers(3)]
        parts.append(lambda X, a=a, b=b, f=f: f(a(X), b(X)))
    return parts[0]


TARGETS = {
    'x0 and x1': lambda X: X[:, 0] & X[:, 1],
    'parity of 2': lambda X: X[:, :2].sum(1) % 2 == 1,
    'parity of 3': lambda X: X[:, :3].sum(1) % 2 == 1,
    'parity of 4': lambda X: X[:, :4].sum(1) % 2 == 1,
    'majority of 3': lambda X: X[:, :3].sum(1) >= 2,
    'majority of 5': lambda X: X[:, :5].sum(1) >= 3,
    'multiplexer 2+4': lambda X: X[np.arange(len(X)), 2 + X[:, 0] + 2 * X[:, 1]],
    'multiplexer 3+8': lambda X: X[np.arange(len(X)), 3 + X[:, 0] + 2 * X[:, 1] + 4 * X[:, 2]]}


def sample(rng, f, n, d, noise):
    X = rng.random((n, d)) < .5
    y = f(X).astype(bool)
    return X, y ^ (rng.random(n) < noise)


def check(rng):
    """Exact gains: every claimed gain of a whole growth equals re-evaluating the new formula,
    and at random trees the best edit of every kind at every node does too"""
    tried = 0
    for _ in range(30):
        X, y = sample(rng, random_formula(rng, 8, 5), 300, 8, .1)
        t, C, _ = grow(X, y, 1., limit=12, verify=True)
        F = C[0].astype(np.float32)
        before = (value(t, C) != y).sum()
        for _, gain, make in edits(t, C, y, 1., F):
            assert gain == before - (value(make(), C) != y).sum()
            tried += 1
    print(f'{tried} edits of grown formulas: predicted gain always equals the real one')


def targets(rng, n=2000, d=16, noise=.05, price=10., repeats=5):
    from sklearn.model_selection import GridSearchCV
    from sklearn.tree import DecisionTreeClassifier
    print(f'{n} examples, {d} inputs, {100 * noise:.0f}% wrong labels. Error on clean test data, median of {repeats} runs')
    print(f"{'':18}{'formula: error':>15} {'exact':>6} {'gates':>6} {'steps':>6}{'one input at a time':>21} {'annealed: error':>16} {'exact':>6} {'gates':>6} | {'decision tree':>14} {'splits':>7}")
    for name, f in TARGETS.items():
        rows = []
        for _ in range(repeats):
            X, y = sample(rng, f, n, d, noise)
            Xt, yt = sample(rng, f, 5000, d, 0)
            t, C, steps = grow(X, y, price)
            s, Cs, _ = grow(X, y, price, pairs=False)
            cart = GridSearchCV(DecisionTreeClassifier(random_state=0), {'ccp_alpha': [0, .001, .002, .005, .01]}, cv=3).fit(X, y).best_estimator_
            e, (u, Cu, _) = error(t, Xt, yt), anneal(X, y, price, rng)
            eu = error(u, Xt, yt)
            rows.append([e, e == 0, size(t, C), steps, error(s, Xt, yt, False), 100 * (cart.predict(Xt) != yt).mean(), cart.get_n_leaves() - 1, eu, eu == 0, size(u, Cu)])
        m, hits = np.median(np.array(rows, float), 0), sum(r[1] for r in rows)
        print(f'{name:18}{m[0]:14.1f}% {hits:4}/{repeats} {m[2]:6.0f} {m[3]:6.0f}{m[4]:20.1f}% {m[7]:15.1f}% {sum(r[8] for r in rows):4}/{repeats} {m[9]:6.0f} | {m[5]:13.1f}% {m[6]:7.0f}', flush=True)
    X, y = sample(rng, TARGETS['multiplexer 2+4'], n, d, noise)
    t, C, _ = grow(X, y, price)
    print('one multiplexer 2+4, as grown:', show(t, C))


def price(rng, n=2000, d=16, repeats=5):
    print('Multiplexer 2+4, 10% wrong labels: price per gate, in examples')
    data = [(sample(rng, TARGETS['multiplexer 2+4'], n, d, .1), sample(rng, TARGETS['multiplexer 2+4'], 5000, d, 0)) for _ in range(repeats)]
    for p in (0, 2, 5, 10, 20, 50, 200):
        rows = [(size(t, C), 100 * (value(t, C) != y).mean(), error(t, *test)) for (X, y), test in data for t, C, _ in [grow(X, y, p)]]
        m = np.mean(rows, 0)
        print(f'  price {p:3}: {m[0]:5.1f} gates | training error {m[1]:4.1f}% | clean test error {m[2]:4.1f}%', flush=True)


def scale(rng, d=16, noise=.05, repeats=6, n=2000):
    print(f'Random hidden formulas with every input used at most once, 5% wrong labels, {n} examples')
    for gates in (1, 3, 6, 10):
        rows = []
        for _ in range(repeats):
            f = random_formula(rng, d, gates)
            (X, y), test = sample(rng, f, n, d, noise), sample(rng, f, 5000, d, 0)
            for t, C, _ in (grow(X, y, 10.), anneal(X, y, 10., rng)):
                e = error(t, *test)
                rows.append((size(t, C), e, e == 0))
        for name, m in (('greedy', np.mean(rows[::2], 0)), ('annealed', np.mean(rows[1::2], 0))):
            print(f'  {gates:2} hidden gates, {name:8}: grew {m[0]:4.1f} gates, clean test error {m[1]:4.1f}%, exactly right {100 * m[2]:3.0f}%', flush=True)


def periods(rng, d=16, noise=.05, n=2000):
    """How long should new structure be on trial? Every method makes 200 steps"""
    hidden = {f'{g} hidden gates': [random_formula(rng, d, g) for _ in range(4)] for g in (6, 10)}
    problems = {**hidden, **{k: [TARGETS[k]] * 4 for k in ('parity of 4', 'majority of 5', 'multiplexer 3+8')}}
    data = {k: [(sample(rng, f, n, d, noise), sample(rng, f, 5000, d, 0)) for f in fs] for k, fs in problems.items()}
    print(f"{'clean test error (exactly right)':33}" + ''.join(f'{k:>18}' for k in data))
    for name, method in [('greedy', lambda X, y: grow(X, y, 10.)), ('annealed', lambda X, y: anneal(X, y, 10., rng))] + [
            (f'trial of {k} steps', lambda X, y, k=k: trial(X, y, 10., rng, period=k)) for k in (0, 2, 5, 10)]:
        row = ''
        for sets in data.values():
            e = [error(method(*train)[0], *test) for train, test in sets]
            row += f'{np.mean(e):11.1f}% ({sum(v == 0 for v in e)}/4)'
        print(f'{name:33}{row}', flush=True)


def parts(t, C):
    """All gates of a formula with their values"""
    if t[0] != 'in':
        yield from parts(t[1], C)
        yield from parts(t[2], C)
    if t[0] != 'in' or C[2][t[1]]:
        yield show(t, C), value(t, C)


def adder(rng, bits=4, n=3000, noise=.02):
    """
    Learn the sum of two numbers, one output bit after the other. Is a carry invented
    when existing gates can be reused for free?
    """
    X = rng.random((n, 2 * bits)) < .5  # x0..x3 is the first number, x4..x7 the second
    powers = 2 ** np.arange(bits)
    a, b = X[:, :bits] @ powers, X[:, bits:] @ powers
    Y = ((a + b)[:, None] >> np.arange(bits + 1)) & 1 == 1
    noisy = Y ^ (rng.random(Y.shape) < noise)
    carries = {f'carry into bit {k + 1}': (a % 2 ** (k + 1) + b % 2 ** (k + 1)) >> (k + 1) & 1 == 1 for k in range(bits)}
    for reuse in (False, True):
        library, total = [], 0
        print(f'{bits}-bit adder, reuse of existing gates is ' + ('free' if reuse else 'not possible'))
        for k in range(bits + 1):
            t, C, _ = trial(X, noisy[:, k], 10., rng, library=library if reuse else ())
            total += size(t, C)
            print(f'  output {k}: {size(t, C):2} new gates, wrong on {100 * (value(t, C) != Y[:, k]).mean():4.1f}%  ' + (show(t, C) if size(t, C) < 9 else '...'), flush=True)
            for text, v in parts(t, C):
                if not any((v == w).all() or (v == ~w).all() for _, w in library):
                    known = [c for c, w in carries.items() if (v == w).all() or (v == ~w).all()]
                    name = f'g{len(library)}'
                    library.append((name, v))
                    if reuse:
                        print(f'      {name} = {text}' + (f'   <- this is the {known[0]}' if known else ''))
        print(f'  {total} gates in total')


def luck(rng, bits=4, n=3000, noise=.02, seeds=6):
    """The adder again: other seeds, and learning the output bits in the opposite order"""
    for order in ('low bits first', 'high bits first'):
        for reuse in (True, False):
            sizes, wrong = [], []
            for seed in range(seeds):
                g = np.random.default_rng(seed + 100)
                X = g.random((n, 2 * bits)) < .5
                powers = 2 ** np.arange(bits)
                Y = ((X[:, :bits] @ powers + X[:, bits:] @ powers)[:, None] >> np.arange(bits + 1)) & 1 == 1
                noisy, library, total, bad = Y ^ (g.random(Y.shape) < noise), [], 0, 0
                for k in range(bits + 1) if order == 'low bits first' else reversed(range(bits + 1)):
                    t, C, _ = trial(X, noisy[:, k], 10., g, library=library if reuse else ())
                    total, bad = total + size(t, C), bad + (value(t, C) != Y[:, k]).mean() / (bits + 1)
                    for _, v in parts(t, C):
                        if not any((v == w).all() or (v == ~w).all() for _, w in library):
                            library.append((f'g{len(library)}', v))
                sizes.append(int(total))
                wrong.append(round(float(100 * bad), 1))
            print(f'  {order:16} reuse {"free" if reuse else "off ":4}: gates {sizes}, wrong output bits {wrong}%', flush=True)


def heat(rng, d=16, noise=.05, repeats=6, n=2000):
    data = []
    for _ in range(repeats):
        f = random_formula(rng, d, 6)
        data.append((sample(rng, f, n, d, noise), sample(rng, f, 5000, d, 0)))
    print('Formulas with 6 hidden gates: average clean test error by heat and steps')
    for h in (5, 10, 20, 40, 80):
        print(f'  heat {h:2}: ' + '  '.join(f'{k} steps {np.mean([error(anneal(X, y, 10., rng, k, h)[0], *test) for (X, y), test in data]):4.1f}%' for k in (50, 200)), flush=True)


if __name__ == '__main__':
    for name in sys.argv[1:] or ['check', 'targets', 'price', 'scale']:
        {'check': check, 'targets': targets, 'price': price, 'scale': scale, 'heat': heat, 'periods': periods, 'adder': adder, 'luck': luck}[name](np.random.default_rng(0))
