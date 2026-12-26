"""
Which ARC-AGI-1 tasks count as simple, fixed before any learner has seen them.

simple: every output has the size of its input, and every colour of a test INPUT occurs
        in some training grid (test outputs are never looked at here).
Halves: by the hash of the task's name, "tune" may be looked at, "score" may not.
The 400 evaluation tasks are kept for one last run.

  python arc_tasks.py PATH_TO/arc-agi/data
"""
import collections, glob, hashlib, json, os, sys

def shape(g): return len(g), len(g[0])
def colours(g): return {c for r in g for c in r}

def load(path, part):
    return {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(f'{path}/{part}/*.json'))}

def simple(t):
    seen = set().union(*(colours(p['input']) | colours(p['output']) for p in t['train']))
    return (all(shape(p['input']) == shape(p['output']) for p in t['train'])
            and all(colours(p['input']) <= seen for p in t['test']))

def half(name): return 'tune' if hashlib.sha256(name.encode()).digest()[0] < 128 else 'score'

def window(g, i, j, r):
    return tuple(g[a][b] if 0 <= a < len(g) and 0 <= b < len(g[0]) else -1
                 for a in range(i - r, i + r + 1) for b in range(j - r, j + r + 1))

def local(t, r):
    "is each output cell a function of the (2r+1)^2 input cells around it, on the training pairs?"
    d = {}
    return all(d.setdefault(window(p['input'], i, j, r), p['output'][i][j]) == p['output'][i][j]
               for p in t['train'] for i in range(len(p['input'])) for j in range(len(p['input'][0])))

def tasks(path, part='training'): return {n: t for n, t in load(path, part).items() if simple(t)}

if __name__ == '__main__':
    for part in 'training', 'evaluation':
        T = tasks(sys.argv[1], part); n = collections.Counter()
        for name, t in T.items():
            h = half(name) if part == 'training' else 'all'
            n[h, 'tasks'] += 1
            for r in 0, 1, 2: n[h, f'local {2*r+1}x{2*r+1}'] += local(t, r)
        for h in sorted({k[0] for k in n}): print(part, h, {k[1]: v for k, v in n.items() if k[0] == h})
        print(part, 'names', hashlib.sha256(' '.join(T).encode()).hexdigest()[:16])
