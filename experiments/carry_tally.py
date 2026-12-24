"""For a + b + c circuits: on random sums, the lowest wrong bit and what the cell saw there
(bits of a, b, c and the true carry into it). python carry_tally.py circuit.npz [bits]"""
import random, sys, collections
import numpy as np
from check_sum_wide import add
z = np.load(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 16; rng = random.Random(5)
tally = collections.Counter(); wrong = 0; N = 3000
for _ in range(N):
    t = [rng.getrandbits(n) for _ in range(3)]; got, want = add(z, t, n), sum(t)
    if got == want: continue
    wrong += 1; d = got ^ want; i = (d & -d).bit_length() - 1
    carry = sum(v & ((1 << i) - 1) for v in t) >> i
    tally[(tuple(v >> i & 1 for v in t), carry, 'low' if i < 2 else 'high' if i >= n else 'mid')] += 1
print(f'{sys.argv[1]}, {n} bits: {wrong} of {N} sums wrong; lowest wrong bit sees (bits of a, b, c), carry in, where:')
byc = collections.Counter(); [byc.update({k[1]: v}) for k, v in tally.items()]; print('    by carry in:', dict(byc))
for k, v in tally.most_common(8): print('   ', k, v)
