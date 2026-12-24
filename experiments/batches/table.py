"""Mean test error by size for the scale batches: python batches/table.py batches/logs/NAME.txt ..."""
import collections
import re
import sys

d = collections.defaultdict(list)
for line in (x for f in sys.argv[1:] for x in open(f)):
    kind = 'fixed' if '--price 1000' in line else 'released' if '--release' in line else 'learned' if '--together' in line else 'free'
    d[kind, int(re.search(r'--gates (\d+)', line)[1])].append(float(re.search(r'test +([\d.]+)%', line)[1]))
sizes = sorted({g for _, g in d})
print('gates   ', *(f'{g:>16}' for g in sizes))
for kind in [k for k in ('fixed', 'learned', 'released', 'free') if any(k == q for q, _ in d)]:
    print(f'{kind:<8}', *(f'{sum(v) / len(v):6.2f} {"/".join(map(str, v)):>9}' if (v := d[kind, g]) else ' ' * 16 for g in sizes))
