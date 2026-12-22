"""
What does the Boolean flip rule become for floating point numbers?

Builds IEEE add and multiply from AND / OR / XOR / NOT gates (any exponent and
mantissa size), checks them against numpy's float16, and then compares ways of
predicting what flipping one input bit does to the output:

  gates      backprop through every gate: AND along a path, XOR where paths meet
  xor        the same, but with the exact bit Jacobian of each whole operation
  additive   each output bit gets a number, its effect on the result. An input
             bit gets the sum of the effects of the output bits it changes
  gradient   ordinary derivative times the change of the input value

  python float_gates.py

Also compares, for y = x * x in float16 and float32, the slope measured by
flipping each bit with the smooth derivative 2x (`square`), and shows how
averaging over a batch removes the rounding error (`batch`).
"""
import numpy as np

ONES = np.uint64(0xFFFFFFFFFFFFFFFF)


class Tape:
    """Records gates. A wire is an index, its value holds 64 cases per word"""
    def __init__(self, words):
        self.words, self.value, self.gate = words, [], []
        self.zero, self.one = self.wire(np.zeros(words, np.uint64)), self.wire(np.full(words, ONES))

    def wire(self, value, gate=None):
        self.value.append(value)
        self.gate.append(gate)
        return len(self.value) - 1

    def AND(self, a, b): return self.wire(self.value[a] & self.value[b], ('and', a, b))
    def OR(self, a, b): return self.wire(self.value[a] | self.value[b], ('or', a, b))
    def XOR(self, a, b): return self.wire(self.value[a] ^ self.value[b], ('xor', a, b))
    def NOT(self, a): return self.wire(~self.value[a], ('xor', a, self.one))
    def MUX(self, s, a, b): return self.XOR(b, self.AND(s, self.XOR(a, b)))  # a if s else b

    def any(self, wires):
        out = self.zero
        for w in wires:
            out = self.OR(out, w)
        return out

    def add(self, a, b, carry=None):
        """Ripple-carry adder, returns len(a) + 1 bits"""
        c, out = self.zero if carry is None else carry, []
        for x, y in zip(a, b):
            p = self.XOR(x, y)
            out.append(self.XOR(p, c))
            c = self.OR(self.AND(x, y), self.AND(p, c))
        return out + [c]

    def backprop(self, output):
        """For every wire: does flipping it flip `output`, by the usual chain rule"""
        s = [None] * len(self.value)
        s[output] = np.full(self.words, ONES)
        for i in range(output, -1, -1):
            if s[i] is None or self.gate[i] is None:
                continue
            op, a, b = self.gate[i]
            da = {'and': self.value[b], 'or': ~self.value[b], 'xor': ONES}[op] & s[i]
            db = {'and': self.value[a], 'or': ~self.value[a], 'xor': ONES}[op] & s[i]
            s[a] = da if s[a] is None else s[a] ^ da
            s[b] = db if s[b] is None else s[b] ^ db
        return s


class Float:
    """Float arithmetic on lists of wires: mantissa (low bit first), exponent, sign"""
    def __init__(self, tape, E=5, M=10):
        self.t, self.E, self.M = tape, E, M

    def decode(self, x):
        t, M = self.t, self.M
        mantissa, exponent, sign = x[:M], x[M:-1], x[-1]
        normal = t.any(exponent)
        # Value = significand * 2^shift, in units of the smallest subnormal
        shift = t.add(exponent, [normal] * self.E)[:self.E]  # minus 1 if normal
        return mantissa + [normal], shift, sign

    def shift_left(self, x, amount):
        for k, s in enumerate(amount):
            moved = [self.t.zero] * 2 ** k + x
            x = [self.t.MUX(s, m, o) for m, o in zip(moved, x + [self.t.zero] * 2 ** k)]
        return x

    def pack(self, z, guard, sticky, sign):
        """Round the integer z to the nearest float, ties to even"""
        t, M, E = self.t, self.M, self.E
        z, exponent = [sticky, guard] + z, []
        for k in reversed(range(max(1, (len(z) - 2 - M - 1).bit_length()))):
            n = 2 ** k
            big = t.any(z[2 + M + n:])  # leading one is n or more places too high
            moved = [t.any(z[:n + 1])] + z[n + 1:] + [t.zero] * n
            z = [t.MUX(big, m, o) for m, o in zip(moved, z)]
            exponent.insert(0, big)
        up = t.AND(z[1], t.OR(z[0], z[2]))
        exponent += [t.zero] * (E + 1 - len(exponent))
        # The leading one carries into the exponent field, and so does rounding
        packed = t.add(z[2:M + 2], [t.zero] * M, up)
        exponent = t.add(exponent, [t.zero] * len(exponent), z[M + 2])
        exponent = t.add(exponent, [t.zero] * len(exponent), packed[M])
        full = t.one
        for e in exponent[:E]:
            full = t.AND(full, e)
        inf = t.OR(full, t.any(exponent[E:]))
        return [t.AND(m, t.NOT(inf)) for m in packed[:M]] + [t.OR(e, inf) for e in exponent[:E]] + [sign]

    def add(self, a, b):
        t, terms, signs = self.t, [], []
        for x in (a, b):
            sig, shift, sign = self.decode(x)
            z = self.shift_left(sig, shift) + [t.zero] * 2
            terms.append([t.XOR(w, sign) for w in z])  # two's complement, +1 comes below
            signs.append(sign)
        total = t.add(terms[0], terms[1], signs[0])[:-1]
        total = t.add(total, [t.zero] * len(total), signs[1])[:-1]
        sign = total[-1]
        z = t.add([t.XOR(w, sign) for w in total], [t.zero] * len(total), sign)[:-1]
        both = t.AND(signs[0], signs[1])
        return self.pack(z[:-1], t.zero, t.zero, t.MUX(t.any(z), sign, both))

    def mul(self, a, b):
        t = self.t
        (sa, ea, na), (sb, eb, nb) = self.decode(a), self.decode(b)
        product = [t.zero] * (len(sa) + len(sb))
        for i, y in enumerate(sb):
            row = t.add(product[i:i + len(sa)], [t.AND(x, y) for x in sa])
            product[i:i + len(row)] = row
        z = self.shift_left(product, t.add(ea, eb))
        unit = 2 ** (self.E - 1) - 2 + self.M  # places below the smallest subnormal
        return self.pack(z[unit:], z[unit - 1], t.any(z[:unit - 1]), t.XOR(na, nb))


# ------------------------------------------------- bits <-> numbers

FORMATS = {np.dtype(np.float16): (np.uint16, 5, 10), np.dtype(np.float32): (np.uint32, 8, 23)}


def raw(x):
    return x.view(FORMATS[x.dtype][0])


def bit_values(dtype):
    """The integer 2^i for every bit of the format"""
    uint = FORMATS[np.dtype(dtype)][0]
    return uint(1) << np.arange(np.iinfo(uint).bits, dtype=uint)


def to_bits(x):
    """float array -> x.shape + (bits,) booleans, low bit first"""
    return raw(x)[..., None] & bit_values(x.dtype) != 0


def to_wires(tape, bits):
    packed = np.packbits(np.ascontiguousarray(bits.T), axis=1, bitorder='little').view(np.uint64)
    return [tape.wire(p.copy()) for p in packed]


def from_words(words, n):
    return np.unpackbits(np.stack(words).view(np.uint8), axis=1, bitorder='little')[:, :n].T.astype(bool)


def flips(x):
    """Every single-bit flip of x, shape x.shape + (bits,)"""
    return (raw(x)[..., None] ^ bit_values(x.dtype)).view(x.dtype)


def apply_mask(y, mask):
    """Flip the bits of y selected by mask"""
    return (raw(y) ^ (mask * bit_values(y.dtype)).sum(-1).astype(raw(y).dtype)).view(y.dtype)


def bit_mask(a, b):
    """Which bits differ between a and b"""
    return to_bits((raw(a) ^ raw(b)).view(a.dtype))


def circuit_jacobian(tape, inputs, outputs, n):
    """Backprop through the gates: (case, input bit, output bit)"""
    J = []
    for o in outputs:
        s = tape.backprop(o)
        J.append(from_words([np.zeros(tape.words, np.uint64) if s[i] is None else s[i] for i in inputs], n))
    return np.stack(J, -1)


# ------------------------------------------------- experiments

def check_circuits(rng):
    for dtype, n in ((np.float16, 1 << 18), (np.float32, 1 << 14)):
        uint, E, M = FORMATS[np.dtype(dtype)]
        top = 1 << np.iinfo(uint).bits
        a, b = (rng.integers(0, top, n, dtype=uint) for _ in range(2))
        near = n // 4  # nearly cancelling pairs, and pairs of similar size
        b[:near] = a[:near] ^ uint(top // 2) ^ rng.integers(0, 8, near, dtype=uint)
        b[near:2 * near] = a[near:2 * near] ^ rng.integers(0, 1 << M + 2, near, dtype=uint)
        a, b = a.view(dtype), b.view(dtype)
        ok = np.isfinite(a) & np.isfinite(b)
        a[~ok], b[~ok] = 1, 1
        for name, f in (('add', np.add), ('mul', np.multiply)):
            t = Tape(n // 64)
            out = getattr(Float(t, E, M), name)(to_wires(t, to_bits(a)), to_wires(t, to_bits(b)))
            got = from_words([t.value[w] for w in out], n)
            with np.errstate(all='ignore'):
                wrong = (got != to_bits(f(a, b))).any(1).sum()
            print(f'{np.dtype(dtype)} {name}: {sum(g is not None for g in t.gate):6} gates, '
                  f'{wrong} of {n} random cases differ from the hardware')


GROUPS = {'mantissa, low 5 bits': range(0, 5), 'mantissa, high 5 bits': range(5, 10),
          'exponent': range(10, 15), 'sign': range(15, 16)}


def sample(rng, n):
    return (rng.choice([-1, 1], n) * 2 ** rng.uniform(-3, 3, n)).astype(np.float16)


def square(rng, dtype, n=4096):
    """
    y = x * x. The smooth derivative is 2x. Flipping bit i moves x by some d, so
    exactly computed the slope would be ((x + d)^2 - x^2) / d = 2x + d.
    """
    uint, E, M = FORMATS[np.dtype(dtype)]
    x = (rng.choice([-1, 1], n) * 2 ** rng.uniform(-3, 3, n)).astype(dtype)
    y = x * x
    with np.errstate(all='ignore'):
        moved = flips(x)
        d = moved.astype(float) - x[:, None]
        exact = (moved * moved).astype(float) - y[:, None]
        one_path = moved * x[:, None]  # flip only one of the two factors
        both = np.broadcast_to(y[:, None], one_path.shape).copy()
        t = Tape(n // 64)
        inp = to_wires(t, to_bits(x))
        out = Float(t, E, M).mul(inp, inp)
        J = circuit_jacobian(t, inp, out, n)
        change = {'exact': exact,
                  'gates': apply_mask(both, J).astype(float) - y[:, None],
                  # both factors change the same bits, and XOR cancels them
                  'xor of the 2 paths': apply_mask(both, bit_mask(one_path, both) ^ bit_mask(one_path, both)).astype(float) - y[:, None],
                  'sum of the 2 paths': 2 * (one_path.astype(float) - y[:, None])}
        ok = np.isfinite(moved) & np.isfinite(exact)
        slope = {k: np.where(ok, v / d, np.nan) for k, v in change.items()}
    error = {k: np.nanmedian(abs(v / (2 * x.astype(float))[:, None] - 1), 0) for k, v in slope.items()}
    print(f'\n{np.dtype(dtype)}, y = x * x: typical error of the slope measured by flipping bit i, against 2x')
    print('  bit       step/|x| ' + ''.join(f'{k:>20}' for k in error))
    for i in range(len(bit_values(dtype))):
        kind = 'sign' if i == M + E else 'exp' if i >= M else 'man'
        print(f'  {i:2} {kind:4}' + f'{np.nanmedian(abs(d / x[:, None])[:, i]):12.1e} '
              + ''.join(f'{v[i]:20.1e}' for v in error.values()))
    return x, d, slope


def batch(rng, dtype=np.float16, sizes=(1, 16, 256, 4096), weights=400):
    """
    Loss = mean of (w * x)^2 over a batch, every product rounded to `dtype`. One
    example sees the rounding, a batch averages it out. Smooth slope: 2 w mean(x^2)
    """
    print(f'\n{np.dtype(dtype)}, mean of (w * x)^2 over a batch: typical error of the slope from flipping bit i of w')
    M = FORMATS[np.dtype(dtype)][2]
    out = {}
    for size in sizes:
        w = (rng.choice([-1, 1], weights) * 2 ** rng.uniform(-3, 3, weights)).astype(dtype)
        x = rng.uniform(.5, 2, (weights, size)).astype(dtype)
        moved = flips(w)[:, :M]
        def loss(w):
            y = w[..., None] * x.reshape((weights,) + (1,) * (w.ndim - 1) + (size,))
            return (y * y).astype(float).mean(-1)
        slope = (loss(moved) - loss(w)[:, None]) / (moved.astype(float) - w[:, None])
        smooth = 2 * w.astype(float) * (x.astype(float) ** 2).mean(1)
        out[size] = np.median(abs(slope / smooth[:, None] - 1), 0)
    print('  bit ' + ''.join(f'  batch {k:<6}' for k in out))
    for i in range(M):
        print(f'  {i:2}  ' + ''.join(f'{v[i]:12.1e}  ' for v in out.values()))
    return out


def composition(rng, depths=(1, 2, 3, 4), n=4096):
    """z = (...((x * w1 + b1) * w2 + b2)...): flip a bit of x, predict the change of z"""
    results = {}
    print('\nPredicting the effect of one bit flip through a chain of multiply-adds')
    for depth in depths:
        x = sample(rng, n)
        params = [(sample(rng, n), sample(rng, n)) for _ in range(depth)]
        with np.errstate(all='ignore'):
            ops = [lambda v, p=p, k=k: v * p[0].reshape((-1,) + (1,) * (v.ndim - 1)) if k == 0
                   else v + p[1].reshape((-1,) + (1,) * (v.ndim - 1)) for p in params for k in (0, 1)]
            points = [x]
            for f in ops:
                points.append(f(points[-1]))
            z = points[-1]
            moved = flips(x)
            true = moved
            for f in ops:
                true = f(true)
            valid = np.isfinite(moved) & np.isfinite(true) & np.isfinite(z)[:, None]
            dz = true.astype(float) - z[:, None]
            pred = {}

            # gates: backprop through the whole circuit
            t = Tape(n // 64)
            F, inp = Float(t), to_wires(t, to_bits(x))
            wires = inp
            for wv, bv in params:
                wires = F.add(F.mul(wires, to_wires(t, to_bits(wv))), to_wires(t, to_bits(bv)))
            Z = np.broadcast_to(z[:, None], (n, 16)).copy()
            pred['gates'] = apply_mask(Z, circuit_jacobian(t, inp, wires, n)).astype(float) - Z

            # exact Jacobian of each operation, combined with XOR
            jac = [bit_mask(f(flips(p)), np.broadcast_to(q[:, None], (n, 16)).copy())
                   for f, p, q in zip(ops, points, points[1:])]
            J = jac[0]
            for nxt in jac[1:]:
                J = np.einsum('cik,cko->cio', J.astype(np.int32), nxt.astype(np.int32)) % 2 == 1
            pred['xor'] = apply_mask(Z, J).astype(float) - Z

            # additive: numeric effect of each bit, summed over the bits that change
            effect = ops[-1](flips(points[-2])).astype(float) - z[:, None]
            effect[~np.isfinite(effect)] = 0
            for j in reversed(jac[:-1]):
                effect = np.einsum('cik,ck->ci', j.astype(float), effect)
            pred['additive'] = effect
            slope = np.prod([p[0].astype(float) for p in params], 0)
            pred['gradient'] = slope[:, None] * (moved.astype(float) - x[:, None])
        print(f'\n  {depth} multiply-add{"s" * (depth > 1)}     share of flips predicted within 10% (and with the right sign)')
        print('    ' + ' ' * 22 + ''.join(f'{k:>16}' for k in pred))
        for g, bits in GROUPS.items():
            row = []
            for k, p in pred.items():
                ok = valid[:, bits] & (dz[:, bits] != 0) & np.isfinite(p[:, bits])
                P, D = p[:, bits][ok], dz[:, bits][ok]
                row.append((np.mean(abs(P - D) <= .1 * abs(D)), np.mean(np.sign(P) == np.sign(D))))
                results[depth, g, k] = row[-1]
            print(f'    {g:22}' + ''.join(f'{100 * a:8.0f}% ({100 * s:3.0f}%)' for a, s in row))
    return results


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    check_circuits(rng)
    square(rng, np.float16)
    square(rng, np.float32)
    batch(rng)
    composition(rng)
