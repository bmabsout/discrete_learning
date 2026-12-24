"""For a * b circuits: on random products, the lowest wrong bit p and what arrives there: the number of partial
products a_j b_i with i + j = p (the column), and the true carry into column p from the columns below.
python product_tally.py circuit.npz [bits]"""
import random, sys, collections
import numpy as np
from check_product_wide import product
z = np.load(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 8; rng = random.Random(5)
tally = collections.Counter(); byc = collections.Counter(); wrong = 0; N = 2000
for _ in range(N):
    a, b = rng.getrandbits(n), rng.getrandbits(n); got = product(z, a, b, n)
    if got == a * b: continue
    wrong += 1; d = got ^ (a * b); p = (d & -d).bit_length() - 1
    col = lambda k: sum((a >> j & 1) & (b >> (k - j) & 1) for j in range(max(0, k - n + 1), min(k, n - 1) + 1))
    carry = sum(col(k) << k for k in range(p)) >> p
    tally[(col(p), carry, 'low' if p < n else 'high')] += 1; byc[carry] += 1
print(f'{sys.argv[1]}, {n} bits: {wrong} of {N} products wrong; lowest wrong bit: (column count, carry in, half)')
print('    by carry in:', dict(sorted(byc.items())))
for k, v in tally.most_common(8): print('   ', k, v)
