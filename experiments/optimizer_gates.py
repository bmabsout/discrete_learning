"""
The optimizer as a circuit: one training step of a Boolean neuron, built only from gates.

  forward   y = at least T of the inputs agree with their weights
  vote      every wrong example votes for the flips that would help, against the others
  count     counter <- counter - counter / 8 + votes          (integer momentum)
  decide    flip if counter >= threshold, or flip the top k counters, or require both
  update    weight <- weight XOR flip, a flipped weight restarts its counter

  python optimizer_gates.py check     circuit against ordinary integer code
  python optimizer_gates.py cost      gates per step
  python optimizer_gates.py through   differentiate through unrolled training
  python optimizer_gates.py tune      tune the threshold by flipping its bits
"""
import sys

import numpy as np

from float_gates import ONES, Tape, from_words, to_wires

DECAY = 3


def width(batch):
    """Counter bits: |counter| stays below batch * 2^DECAY + 2^DECAY, plus a sign"""
    return (batch * 2 ** DECAY + 2 ** DECAY).bit_length() + 1


# ------------------------------------------------- circuit

def count(t, wires):
    """How many wires are 1, as a binary number (full and half adders)"""
    columns, out = [list(wires)], []
    while columns:
        col, carry = columns.pop(0), []
        while len(col) > 1:
            a, b = col.pop(0), col.pop(0)
            p = t.XOR(a, b)
            if col:
                c = col.pop(0)
                col.append(t.XOR(p, c))
                carry.append(t.OR(t.AND(a, b), t.AND(p, c)))
            else:
                col.append(p)
                carry.append(t.AND(a, b))
        out.append(col[0])
        if carry:
            columns = [carry + (columns[0] if columns else [])]
    return out


def constant(t, value, bits):
    return [t.one if value >> i & 1 else t.zero for i in range(bits)]


def fit(t, x, bits, signed=False):
    return (x + [x[-1] if signed else t.zero] * bits)[:bits]


def at_least(t, a, b):
    """a >= b for equally long unsigned numbers: the carry of a + not b + 1"""
    c = t.one
    for x, y in zip(a, b):
        y = t.NOT(y)
        p = t.XOR(x, y)
        c = t.OR(t.AND(x, y), t.AND(p, c))
    return c


def forward(t, w, x):
    agree = [t.NOT(t.XOR(a, b)) for a, b in zip(w, x)]
    s = count(t, agree)
    return agree, at_least(t, s, constant(t, (len(w) + 1) // 2, len(s)))


def decide_threshold(t, positive, m, threshold):
    return [t.AND(p, at_least(t, c, threshold)) for p, c in zip(positive, m)]


def decide_top(t, positive, m, k):
    """Find the largest level that at least k counters reach, one bit at a time"""
    level = [t.zero] * len(m[0])
    for b in reversed(range(len(level))):
        trial = level[:b] + [t.one] + level[b + 1:]
        n = count(t, [t.AND(p, at_least(t, c, trial)) for p, c in zip(positive, m)])
        level[b] = at_least(t, n, constant(t, k, len(n)))
    return decide_threshold(t, positive, m, level)


def step(t, w, m, X, labels, rule, setting, marks=None):
    """w: weight wires, m: counters, X: examples. Returns the new w and m"""
    mark = (lambda name: marks.append((name, len(t.value)))) if marks is not None else lambda name: None
    bits = len(m[0])
    agree, y = zip(*[forward(t, w, x) for x in X])
    mark('forward')
    wrong = [t.XOR(a, b) for a, b in zip(y, labels)]
    helps = [[t.AND(e, t.NOT(t.XOR(a[i], out))) for a, e, out in zip(agree, wrong, y)] for i in range(len(w))]
    mark('vote')
    errors = [t.NOT(b) for b in fit(t, count(t, wrong), bits)]
    new = []
    for c, h in zip(m, helps):
        for_it = fit(t, [t.zero] + count(t, h), bits)  # votes for - against = 2 for - wrong
        old = [t.NOT(b) for b in fit(t, c[DECAY:], bits, signed=True)]
        c = t.add(c, old, t.one)[:bits]
        c = t.add(c, for_it)[:bits]
        new.append(t.add(c, errors, t.one)[:bits])
    mark('count')
    positive = [t.AND(t.NOT(c[-1]), t.any(c[:-1])) for c in new]
    size = [c[:-1] for c in new]
    if rule == 'both':
        flip = [t.AND(a, b) for a, b in zip(decide_threshold(t, positive, size, setting[0]),
                                            decide_top(t, positive, size, setting[1]))]
    else:
        flip = (decide_threshold if rule == 'threshold' else decide_top)(t, positive, size, setting)
    mark('decide')
    w = [t.XOR(a, f) for a, f in zip(w, flip)]
    m = []
    for c, f in zip(new, flip):
        keep = t.NOT(f)
        m.append([t.AND(b, keep) for b in c])
    mark('update')
    return w, m


# ------------------------------------------------- the same step in integer code

def int_step(w, m, X, labels, rule, setting):
    """w (runs, n), m (runs, n), X (runs, batch, n), labels (runs, batch)"""
    n = w.shape[1]
    agree = X == w[:, None]
    y = agree.sum(2) >= (n + 1) // 2
    wrong = y != labels
    votes = np.where(agree == y[:, :, None], 1, -1) * wrong[:, :, None]
    m = m - (m >> DECAY) + votes.sum(1)
    threshold, k = {'threshold': (setting, n), 'top': (1, setting), 'both': setting}[rule]
    flip = (m >= threshold) & (m >= np.maximum(np.sort(m, 1)[:, [n - k]], 1))  # ties flip together
    return w ^ flip, np.where(flip, 0, m)


def task(rng, runs, n, batch, steps, noise=.1):
    """Every run learns its own hidden neuron from noisy labels"""
    teacher = rng.random((runs, n)) < .5
    X = rng.random((steps, runs, batch, n)) < .5
    clean = (X == teacher[None, :, None]).sum(3) >= (n + 1) // 2
    return teacher, X, clean ^ (rng.random(clean.shape) < noise)


def error(w, teacher, X):
    half = (w.shape[1] + 1) // 2
    return (((X == w[:, None]).sum(2) >= half) != ((X == teacher[:, None]).sum(2) >= half)).mean(1)


# ------------------------------------------------- experiments

def wires(t, a):
    return to_wires(t, a.reshape(len(a), -1))


def counters(t, m, bits):
    flat = wires(t, (m[..., None] >> np.arange(bits)) & 1 != 0)
    return [flat[i:i + bits] for i in range(0, len(flat), bits)]


def check(rng, runs=1024, n=15, batch=16, steps=60):
    bits = width(batch)
    teacher, X, labels = task(rng, runs, n, batch, steps)
    test = rng.random((runs, 256, n)) < .5
    for rule, setting in (('threshold', 24), ('top', 1), ('top', 3), ('both', (24, 1)), ('both', (12, 1))):
        w, m = rng.random((runs, n)) < .5, np.zeros((runs, n), int)
        start, bad, peak = error(w, teacher, test).mean(), 0, 0
        for k in range(steps):
            t = Tape(runs // 64)
            x = wires(t, X[k])
            s = setting
            if rule == 'threshold':
                s = constant(t, setting, bits - 1)
            if rule == 'both':
                s = constant(t, setting[0], bits - 1), setting[1]
            W, C = step(t, wires(t, w), counters(t, m, bits), [x[i:i + n] for i in range(0, len(x), n)],
                        wires(t, labels[k]), rule, s)
            w, m = int_step(w, m, X[k], labels[k], rule, setting)
            got_w = from_words([t.value[i] for i in W], runs)
            got_m = from_words([t.value[i] for c in C for i in c], runs)
            want_m = ((m[..., None] >> np.arange(bits)) & 1 != 0).reshape(runs, -1)
            bad += (got_w != w).sum() + (got_m != want_m).sum()
            peak = max(peak, abs(m).max())
        print(f'{rule:9} {str(setting):8}: {bad} wrong state bits in {runs} runs x {steps} steps | test error '
              f'{100 * start:.0f}% -> {100 * error(w, teacher, test).mean():.2f}% | largest counter {peak} of {2 ** (bits - 1) - 1}')


def cost():
    print('Gates per training step, and the share spent by the optimizer (count + decide + update)')
    print(f"{'weights':>8} {'batch':>6} {'rule':>10} " + ''.join(f'{k:>9}' for k in ('forward', 'vote', 'count', 'decide', 'update')) + '  optimizer')
    for n, batch in ((15, 16), (63, 16), (255, 16), (63, 4), (63, 64), (63, 256)):
        for rule in ('threshold', 'top'):
            t, bits, marks = Tape(1), width(batch), []
            new = lambda k: [t.zero] * k
            at = len(t.value)
            step(t, new(n), [new(bits) for _ in range(n)], [new(n) for _ in range(batch)], new(batch), rule,
                 new(bits - 1) if rule == 'threshold' else 1 + n // 100, marks)
            used = {}
            for name, end in marks:
                used[name], at = end - at, end
            total = sum(used.values())
            print(f'{n:8} {batch:6} {rule:>10} ' + ''.join(f'{v:9}' for v in used.values())
                  + f"  {100 * (used['count'] + used['decide'] + used['update']) / total:.0f}% of {total}")


def through(rng, runs=1024, n=15, batch=16):
    """Flip one bit before training. Does the error on a new example change after K steps?"""
    bits = width(batch)
    setting = 24
    print('Flip one bit before training, look at one test answer after K steps (chain rule through every gate)')
    print(f"{'K':>3} {'flipped bit':>16} {'really matters':>15} {'found':>7} {'false alarms':>13} {'average effect: corr with truth':>33}")
    for K in (1, 2, 4, 8, 16):
        teacher, X, labels = task(rng, runs, n, batch, K)
        w0, x_test = rng.random((runs, n)) < .5, rng.random((runs, n)) < .5
        target = (x_test == teacher).sum(1) >= (n + 1) // 2
        t = Tape(runs // 64)
        W0, L0 = wires(t, w0), wires(t, labels[0])
        threshold = [t.wire(np.full(t.words, ONES if setting >> i & 1 else 0, np.uint64)) for i in range(bits - 1)]
        w, m = W0, [[t.zero] * bits for _ in range(n)]
        for k in range(K):
            x = wires(t, X[k])
            w, m = step(t, w, m, [x[i:i + n] for i in range(0, len(x), n)],
                        L0 if k == 0 else wires(t, labels[k]), 'threshold', threshold)
        out = t.XOR(forward(t, w, wires(t, x_test))[1], wires(t, target[:, None])[0])
        s = t.backprop(out)

        def run(w, labels0, setting):
            m = np.zeros((runs, n), int)
            for k in range(K):
                w, m = int_step(w, m, X[k], labels0 if k == 0 else labels[k], 'threshold', setting)
            return ((x_test == w).sum(1) >= (n + 1) // 2) != target
        base = run(w0, labels[0], setting)
        assert (from_words([t.value[out]], runs)[:, 0] == base).all()
        eye_w, eye_l = np.eye(n, dtype=bool), np.eye(batch, dtype=bool)
        groups = {'initial weight': (W0, [run(w0 ^ e, labels[0], setting) for e in eye_w]),
                  'training label': (L0, [run(w0, labels[0] ^ e, setting) for e in eye_l]),
                  'threshold': (threshold, [run(w0, labels[0], setting ^ 1 << i) for i in range(bits - 1)])}
        for name, (inputs, changed) in groups.items():
            true = np.stack(changed, 1) != base[:, None]
            zero = np.zeros(t.words, np.uint64)
            found = from_words([zero if s[i] is None else s[i] for i in inputs], runs)
            sign = 1 - 2. * base[:, None]
            a, b = (true * sign).mean(0), (found * sign).mean(0)
            corr = f'{np.corrcoef(a, b)[0, 1]:.2f}' if a.std() > 0 and b.std() > 0 else '-'
            print(f'{K:3} {name:>16} {100 * true.mean():14.1f}% {100 * found[true].mean() if true.any() else np.nan:6.0f}% '
                  f'{100 * (1 - true[found].mean()) if found.any() else 0:12.0f}% {corr:>33}')


def tune(rng, runs=500, n=15, batch=16, steps=30):
    """The threshold is just more bits, so learn it with the same rule: flip what helps"""
    bits = width(batch) - 1
    teacher, X, labels = task(rng, runs, n, batch, steps)
    w0, test = rng.random((runs, n)) < .5, rng.random((runs, 64, n)) < .5

    def final(setting):
        w, m = w0, np.zeros((runs, n), int)
        for k in range(steps):
            w, m = int_step(w, m, X[k], labels[k], 'threshold', setting)
        return 100 * error(w, teacher, test).mean()
    curve = np.array([final(s) for s in range(2 ** bits)])
    best = curve.argmin()
    print(f'Error after {steps} steps for every threshold 0..{2 ** bits - 1}, averaged over {runs} training runs')
    for s in (1, 4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128, 255):
        print(f'  threshold {s:3}: {curve[s]:5.1f}%')
    print(f'  best {best}: {curve[best]:.1f}% | never flips anything: {(curve == curve[-1]).sum()} of {2 ** bits} thresholds')
    moves = {'flip one bit': lambda s: [s ^ 1 << i for i in range(bits)],
             'add a power of two': lambda s: [v for i in range(bits) for v in (s + 2 ** i, s - 2 ** i) if 0 <= v < 2 ** bits]}
    for name, near in moves.items():
        ends = []
        for s in range(2 ** bits):
            while curve[c := min(near(s), key=lambda v: curve[v])] < curve[s]:
                s = c
            ends.append(s)
        good = curve[ends] <= curve[best] + 1
        live = curve != curve[-1]
        print(f'  {name:20} ends within 1 point of the best from {100 * good.mean():.0f}% of all starts, '
              f'{100 * good[live].mean():.0f}% of starts that flip anything')


if __name__ == '__main__':
    for name in sys.argv[1:] or ['check', 'cost', 'through', 'tune']:
        rng = np.random.default_rng(0)
        {'check': lambda: check(rng), 'cost': cost, 'through': lambda: through(rng), 'tune': lambda: tune(rng)}[name]()
        print()
