"""Which way of sharing do the examples kept out choose, and how good is it? python batches/choose.py batches/logs/choose_*.txt"""
import collections
import re
import sys

runs = collections.defaultdict(list)
for file in sys.argv[1:]:
    order = {x.strip(): i for i, x in enumerate(open(file.replace('logs/', '')))}
    for line in sorted(open(file), key=lambda x: order[x.split(' || ')[0]]):
        kind = 'two regions' if '--half-mirrored' in line else 'scrambled' if '--shuffled' in line else 'in order'
        way = 'fixed' if '--price 1000' in line else 'learned' if '--price 0.3' in line else 'released' if '--release' in line else 'free'
        kept, test = (float(re.search(w + r' +([\d.]+)%', line)[1]) for w in ('kept out', 'test'))
        runs[kind, re.search(r'--data (\d+)', line)[1]].append((kept, test, way))
total = collections.defaultdict(list)
for (kind, data), r in runs.items():
    chosen, best = min(r, key=lambda x: x[0]), min(r, key=lambda x: x[1])
    total[kind].append((chosen[1], best[1], *(next(t for _, t, w in r if w == way) for way in ('fixed', 'learned', 'released', 'free'))))
    print(f'{kind:12s} data {data}: chosen {chosen[2]:9s}{chosen[1]:5.1f}   best {best[2]:9s}{best[1]:5.1f}')
print(f'{"mean":12s}' + ''.join(f'{x:>10s}' for x in ('chosen', 'best', 'fixed', 'learned', 'released', 'free')))
for kind, v in [*total.items(), ('all', [x for v in total.values() for x in v])]:
    print(f'{kind:12s}' + ''.join(f'{sum(c) / len(c):10.2f}' for c in zip(*v)))
