"""
Checks the solutions in the logs of many_states.py. It shares no code with the experiments.

Every solution (state machine, factored or layered machine, repeating circuit) is run side by side with the true rule
over all pairs of states that can occur together, with all inputs. If no output differs, it is right for every length.
Circuits of population_descent.py have their own pattern in every cell: there the proof holds from the training length on.

  python check_many.py LOG [LOG ...]
"""
import json
import sys

import numpy as np

VOTES, MOST = 5, 2_000_000


def shape(name):
    kind, m = name.split()
    return kind, int(m), {'adders': 2 * int(m), 'parities': 1 + int(np.ceil(np.log2(int(m)))), 'delay': 1}[kind]


def rule(name, memory, x):
    """memory: bits (cases, m), x: input bits (cases, inputs). Returns the next memory and the output"""
    kind, m, _ = shape(name)
    if kind == 'adders':
        a, b = x[:, 0::2], x[:, 1::2]
        return (a & b) | (memory & (a | b)), np.bitwise_xor.reduce(a ^ b ^ memory, 1)
    if kind == 'parities':
        which = (x[:, 1:] * (1 << np.arange(x.shape[1] - 1))).sum(1)
        after = memory ^ ((which[:, None] == np.arange(m)) & (x[:, :1] == 1))
        return after, (after * (which[:, None] == np.arange(m))).sum(1).astype(np.uint8)
    return np.concatenate([x, memory[:, :-1]], 1), x[:, 0] ^ memory[:, -1]


def distinct(rows):
    packed = np.packbits(rows, axis=1)
    _, at = np.unique(packed.view(np.dtype((np.void, packed.shape[1]))).ravel(), return_index=True)
    return rows[at]


def explore(name, step, width, rows, repeat, rounds=10 ** 9):
    """
    rows: pairs (true memory, own memory of `width` bits). One step with every input, again and again if `repeat`.
    At most `rounds` steps. Returns False if an output is wrong, None if there are too many pairs, else all pairs that were reached.
    """
    _, m, U = shape(name)
    every = (np.arange(2 ** U)[:, None] >> np.arange(U) & 1).astype(np.uint8)
    seen, new = set(), rows
    reached = []
    while len(new) and rounds:
        rounds -= 1
        out = []
        for part in np.array_split(new, max(1, len(new) * 2 ** U // 400_000)):
            state, x = np.repeat(part, len(every), 0), np.tile(every, (len(part), 1))
            after, y = rule(name, state[:, :m], x)
            own, z = step(state[:, m:], x)
            if (y != z).any():
                return False
            out.append(distinct(np.concatenate([after, own], 1).astype(np.uint8)))
        out = distinct(np.concatenate(out))
        if not repeat:
            return out
        out = out[[r.tobytes() not in seen for r in out]]
        seen |= {r.tobytes() for r in out}
        reached.append(out)
        if len(seen) > MOST:
            return None
        new = out
    return np.concatenate(reached) if reached else rows


def start(name, width):
    return np.zeros((1, shape(name)[1] + width), np.uint8)


def machine(name, nxt, out, rounds=10 ** 9):
    nxt, out, bits = np.array(nxt), np.array(out), 16

    def step(own, x):
        q, v = (own * (1 << np.arange(bits))).sum(1), (x * (1 << np.arange(x.shape[1]))).sum(1)
        return nxt[q, v][:, None] >> np.arange(bits) & 1, out[q, v]
    return explore(name, step, bits, start(name, bits), True, rounds)


def tables(name, tabs, B, rounds=10 ** 9):
    """Signals: inputs, inputs before, B old bits, new bits. The last table is the output. Only what is read is remembered"""
    U = shape(name)[2]
    remembered = sorted({g for _, reads, _ in tabs for g in reads if U <= g < 2 * U + B})
    place = {g: i for i, g in enumerate(remembered)}
    tabs = [(z, reads, np.array(t, np.uint8)) for z, reads, t in tabs]

    def step(own, x):
        new = {}
        for z, reads, t in tabs:
            v = np.zeros(len(x), np.int64)
            for e, g in enumerate(reads):
                v |= (x[:, g] if g < U else own[:, place[g]] if g < 2 * U + B else new[g - 2 * U - B]).astype(np.int64) << e
            new[z] = t[v]
        keep = [x[:, g - U] if g < 2 * U else new[g - 2 * U] for g in remembered]
        return np.stack(keep, 1) if keep else np.zeros((len(x), 0), np.uint8), new[B]
    return explore(name, step, len(remembered), start(name, len(remembered)), True, rounds)


def circuit(name, c, K, rounds=10 ** 9):
    """Codes: 0, inputs, inputs before, K gates before, K gates of the same cell"""
    U = shape(name)[2]
    old = 1 + 2 * U
    own_ = old + K
    A, B, T = (np.atleast_2d(np.array(w)) for w in c)
    depends = lambda t: ((t ^ t >> 1) & 5 != 0, (t ^ t >> 2) & 3 != 0)
    used, todo = set(range(K - VOTES, K)), [(i, k) for i in range(len(A)) for k in range(K - VOTES, K)]
    while todo:  # gates that matter in some cell; for simplicity they are then kept in all cells
        i, k = todo.pop()
        for w, needed in zip((A[i, k], B[i, k]), depends(T[i, k])):
            if needed and w >= old and (w - old) % K not in used:
                used.add((w - old) % K)
                todo += [(j, (w - old) % K) for j in range(len(A))]
    used = sorted(used)
    remembered = sorted({int(w) for i in range(len(A)) for k in used for w, needed in zip((A[i, k], B[i, k]), depends(T[i, k])) if needed and 1 + U <= w < own_})
    place = {g: i for i, g in enumerate(remembered)}

    def cell(i):
        def step(own, x):
            new, zero = {}, np.zeros(len(x), np.uint8)
            read = lambda g: zero if g == 0 else x[:, g - 1] if g <= U else own[:, place[g]] if g < own_ else new[g - own_]
            for k in used:
                first, second = depends(T[i, k])
                new[k] = (T[i, k] >> ((read(A[i, k]) if first else zero) + 2 * (read(B[i, k]) if second else zero)) & 1).astype(np.uint8)
            keep = [x[:, g - 1 - U] if g < old else new[g - old] for g in remembered]
            return np.stack(keep, 1) if keep else np.zeros((len(x), 0), np.uint8), (2 * sum(new[k].astype(int) for k in range(K - VOTES, K)) > VOTES).astype(np.uint8)
        return step
    rows = start(name, len(remembered))
    if len(A) == 1:
        return explore(name, cell(0), len(remembered), rows, True, rounds)
    half = len(A) // 2
    for i in range(len(A)):
        rows = explore(name, cell(i), len(remembered), rows, i == half)
        if rows is False or rows is None:
            return rows
    return rows


if __name__ == '__main__':
    right, agree, differ, count, short = {}, {}, [], {}, {}
    for log in sys.argv[1:]:
        for r in map(json.loads, open(log)):
            m = r['method']
            if 'next' in r:
                proof = lambda *n: machine(r['name'], r['next'], r['out'], *n)
            elif 'tables' in r:
                proof = lambda *n: tables(r['name'], r['tables'], r['B'], *n)
            elif 'circuit' in r:
                proof = lambda *n: circuit(r['name'], r['circuit'], r['K'], *n)
            else:
                continue
            ok, steps = proof(), r.get('steps', 16)
            if ok is False and r['errors'] == 0:  # is it at least the same function on all inputs as long as the examples?
                key = m, r['name'], r['examples'], steps
                short[key] = [short.get(key, [0, 0])[0] + (proof(steps) is not False), short.get(key, [0, 0])[1] + 1]
            if ok is None:
                print('too many states, not judged:', m, r['name'], r['examples'], r['seed'], 'log', r['right'])
                continue
            ok = ok is not False
            count[m], right[m], agree[m] = count.get(m, 0) + 1, right.get(m, 0) + ok, agree.get(m, 0) + (ok == r['right'])
            if ok != r['right']:
                differ.append((m, r['name'], r['examples'], r['seed'], 'log', r['right'], 'proof', ok))
    for m in count:
        print(f'{m}: {count[m]} solutions, {right[m]} proven right, {agree[m]} verdicts as in the log')
    print('different verdicts:', *(differ or ['none']), sep='\n  ')
    print('wrong without training errors, and how many of them are right on ALL inputs as long as the examples:')
    for key, (same, n) in short.items():
        print('  ', *key[:3], 'examples of', key[3], 'steps:', same, 'of', n)
