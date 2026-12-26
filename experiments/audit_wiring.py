"""
The running cost of free_wiring.anneal_all after 1000 changes against a count from scratch: plain Python, nothing shared but the
tasks. Every other beginning walks at great heat: cooling alone leads away from states that a fault makes dear, and hides it
"""
import math, sys
import numpy as np
import free_wiring as fw


def plain(truth, cells, nat, name, table, wires, answers):
    wrong = 0
    for u, v in cells:
        a, b = int(name[u]), int(name[v])
        value = {0: 0}
        for k in range(4):
            value[1 + k], value[5 + k] = (a >> k) % 2, (b >> k) % 2
        for c, (x, y, z) in enumerate(wires):
            place = value[int(x)] + 2 * value[int(y)] + 4 * value[int(z)]
            for o in (0, 1):
                value[9 + 2 * c + o] = (int(table[o]) >> place) % 2
        for j, s in enumerate(answers):
            wrong += value[int(s)] != (int(truth[u, v]) >> j) % 2
    need = {(int(s) - 9) // 2 for s in answers if s >= 9}  # calls that reach an answer
    while True:
        more = need | {(int(s) - 9) // 2 for c in need for s in wires[c] if s >= 9}
        if more == need:
            break
        need = more
    price, used = 0., sorted(need)
    for i, c in enumerate(used):
        for j in range(3):
            s, cheap = int(wires[c][j]), False
            for d in used[:i]:
                t = int(wires[d][j])
                if s == t:
                    cheap = True
                elif 1 <= s <= 8 and 1 <= t <= 8:
                    cheap |= abs(s - t) == 1 and (s <= 4) == (t <= 4)
                elif s >= 9 and t >= 9:
                    cheap |= s - t == 2 * (c - d)
            price += .3 if cheap else .7 + math.log(9 + 2 * i)
    before = None
    for s in answers:
        if s:
            price += .3 if before is not None and abs(int(s) - before) == 2 else .7 + math.log(1 + 2 * len(used))
            before = int(s)
    return wrong, nat * wrong + price


rng, worst = np.random.default_rng(2024), 0.
for kind in ('75 cells of sums', '192 cells of threes', 'scrambled labels, 20 to 200 random cells'):
    least, ends, off = 1e9, 0, 0.
    for i in range(200):
        if kind[0] == '7':
            truth, shown = fw.task('sum', int(rng.integers(10, 99)), bool(i % 2), 1)
        elif kind[0] == '1':
            truth, shown = fw.task('threes', int(rng.integers(10, 99)), False, 1)
        else:
            truth, shown = rng.integers(0, 19, (16, 16)), np.zeros(256, bool)
            shown[rng.choice(256, int(rng.integers(20, 201)), replace=False)] = True
            shown = shown.reshape(16, 16)
        t, n = fw.Task(truth, shown), int(rng.integers(2, 9))
        name, table = rng.integers(0, 16, t.K), rng.integers(0, 256, 2)
        wires, answers = np.array([rng.integers(0, 9 + 2 * c, 3) for c in range(n)]), np.zeros(5, np.int64)
        free = np.flatnonzero(t.coin > 0)
        answers[free] = 9 + rng.integers(0, 2 * n, len(free))
        args = [int(rng.integers(2 ** 31)), t.Y, t.row, t.col, t.weight, free, name, table, wires, answers, 1000, *((1e9, 1e9) if i % 2 else (t.weight[0] * 20, t.weight[0])), .4]
        start = plain(truth, np.argwhere(shown), t.weight[0], name, table, wires, answers)[1]
        for last in (True, False):  # the running cost and state; then the best with the refit of names and the count of wrong bits
            state = [x.copy() for x in args[6:10]]
            cost, bad = fw.anneal_all(*args[:6], *state, *args[10:], not last, last)
            wrong, total = plain(truth, np.argwhere(shown), t.weight[0], *state)
            off = max(off, abs(total - cost))
            assert abs(total - cost) < 1e-6 and (last or bad == wrong), (kind, i, last, total, cost, bad, wrong)
            least, ends = min(least, cost), ends + (abs(total - start) > 1e-6)
    print(f'{kind}: 200 random beginnings, running cost and best cost as counted from scratch, largest difference {off:.1e} nats; {ends} of 400 ends differ from the beginning, least cost {least:.0f}')
