"""
A benchmark where structure should be essential: many regions, each with its own exact renaming of the bits.

The curves of MNIST-1D are read through windows of 8 at 33 positions (608 prepared bits each, as in known_structure.py). The
positions are divided into K contiguous regions with random borders, and in every region a hidden RULE, an exact signed
permutation of the 608 bits, renames them. So one circuit with other wires in every region says exactly what it says on
the plain curves: the error that is reachable is that of the plain task, whatever K is.

RULES (--family)
  turns    parts of the known rules: each of the 7 filters upside down or not, the whole window backwards or not. The regions
           take different words of the extended Hamming code, so two rules differ in at least 4 of these 8 choices. Up to 16.
           Every single bit has only 4 versions, whatever K is
  random   a random signed permutation of all 608 bits: every bit has K versions
LEARNERS (--method)
  told        one circuit, the rules undone: the bound                       net_told      the same for a network
  place       one circuit that can also read 32 bits that say where it is    net_place     one network with these bits
  separate    a circuit for every region (borders told), votes added up      net_separate  a network for every region
                                                                             net_first     only the first layer for every region
                                                                             net_routed    K first layers, borders NOT told: every
  position learns which one it uses (as in Dryden and Hoefler 2022, arXiv 2211.13491, but without their extra losses). First a
  mixture with weights softmax(route / T), T falling from 1 to .1; after half of the steps only the strongest
Circuits are learned with fast_place.py: a change is proposed on a batch and made only if the loss on all examples does not
go up. All circuits have --gates gates, also every separate one. Networks are the window network of real_net.py.

TASK B (`change`): after learning on --examples curves (at most 15000) the largest region gets a rule that was never seen, and --few
curves show it. These are curves that were not learned from: the first ones of the 1000 before the 2000 that choose settings.
  same circuit, right translation: the error before the change, the bound
  opponents: learning goes on from what was learned, on the few curves alone. place, net_place: all of it; separate, net_separate:
  the part of the changed region; net_first: the first layer of the changed region. How long (and for networks how fast) is chosen on
  2000 further curves of the new world, which is generous to them
  references: nothing is done; the votes of the changed region are left out

UNEVEN REGIONS (learn --rare N): much data, but only the first N curves to learn from show the largest region. In all others every
bit of its windows is 0, for every method, told too. The curves that choose and test show everything. --share S: networks take
this share of every batch from the N complete curves (without it a rare region is hardly ever seen).

HIDDEN IN THE LABELS (learn --labels looks or says). In the worlds above the rules can be found without labels (frames.py). Here every
learner reads the plain curves, the same bytes in every world, and a fixed hidden TEACHER gives the class: a circuit of 512 gates, learned
once on real labels of other curves (data 1007), whose votes over all positions are counted. A tie goes to the lower class; `clear` in the
results is the error on the test curves without a tie. --teacher 2 is another one (data 1008). hidden_world() gives such a world to any learner.
  looks   the teacher reads the windows of a region through the rule of the region (--family turns). told reads what the teacher reads
  says    what the teacher says in a region is for renamed classes, a hidden permutation. net_told undoes it. New opponent: net_last,
          only the last layer for every region
Thresholds of the bits come from the teacher's curves, so that classes do not depend on --examples.
Outcome (networks, data 7): neither is a good benchmark. looks: told is no better than own first layers from 4000 curves on. says: with 16
regions told is ahead, but itself 35 to 50% wrong, and the lead shrinks with more curves.

Curves: a pool of 18000 (the first --examples learn, 15000 to 15999 are the few curves of task B, the last 2000 choose settings) and
10000 fixed test curves.

  python many_regions.py check
  python many_regions.py rules --family turns              how different are the rules on real curves?
  python many_regions.py learn --family random --regions 4 --examples 4000 --method place --seconds 240
  python many_regions.py learn --labels looks --family turns --regions 16 --examples 4000 --method net_first --steps 4000 --rate .003 --drop .3
  python many_regions.py change --family random --regions 2 --method separate --seconds 600
"""
import argparse
import base64
import collections
import hashlib
import itertools
import json
import os
import sys
import time

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import numpy as np

import fast_place as fp
import known_structure as ks
from input_bits import curves, encode, window_bits
from scaling import Circuit

P, D, POOL, HELD, TESTS, FRESH = ks.P, 608, 18000, 2000, 10000, 1000
TEACHERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'many_regions_teachers.txt')  # a line for each: number, sha256, wires and tables in base64
AFTER = (np.arange(P) > np.arange(P - 1)[:, None]).astype(np.uint8)  # bit t: the window is at position t + 1 or later
START = np.cumsum([0] + [ks.BINS * (ks.WINDOW - w + 1) for _, w in ks.FILTERS])


# ---------------------------------------------------------------- rules and regions

def compose(one, two):
    """First rule one, then rule two"""
    return one[0][two[0]], one[1][two[0]] ^ two[1]


def inverse(r):
    back = np.argsort(r[0])
    return back, r[1][back]


def turns(word):
    """word: 7 choices upside down or not, one for each filter, and backwards or not"""
    source, invert = np.arange(D), np.zeros(D, np.uint8)
    up = ks.rule('upside')
    for i in np.flatnonzero(word[:7]):
        s = slice(START[i], START[i + 1])
        source[s], invert[s] = up[0][s], up[1][s]
    return compose(ks.rule('backwards'), (source, invert)) if word[7] else (source, invert)


def code():
    """The 16 words of the extended Hamming code: 8 bits, any two differ in at least 4"""
    out = []
    for a, b, c, d in itertools.product((0, 1), repeat=4):
        w = [a, b, c, d, a ^ b ^ c, a ^ b ^ d, a ^ c ^ d]
        out.append(w + [sum(w) % 2])
    return np.array(out)


def make_rules(family, K, world):
    """K rules and one more that no region has"""
    rng = np.random.default_rng((9100, world, K))
    if family == 'random':
        return [(rng.permutation(D), rng.integers(0, 2, D).astype(np.uint8)) for _ in range(K + 1)]
    words = code()[rng.permutation(16)]
    return [turns(w) for w in words[:K]] + ([turns(words[K])] if K < 16 else [])


def make_regions(K, world):
    """The region of every position: K contiguous ones, all allowed borders equally likely"""
    rng, least = np.random.default_rng((9200, world, K)), max(2, P // (2 * K))
    spare = P - K * (least - 1)  # borders in a line where every region has lost least - 1 positions
    cut = np.sort(rng.choice(np.arange(1, spare), K - 1, replace=False)) + (least - 1) * np.arange(1, K)
    region = np.searchsorted(cut, np.arange(P), side='right')
    assert np.bincount(region).min() >= least and region.max() == K - 1
    return region


def translate(W, region, rules):
    out = np.empty_like(W)
    for r in np.unique(region):
        on = np.flatnonzero(region == r)
        out[:, :, on] = W[rules[r][0]][:, :, on] ^ rules[r][1][:, None, None]
    return out


def bits(examples, data, pool=POOL, held=HELD, tests=TESTS, fresh=0, like=None):
    """[(bits (608, curves, positions), classes)] to learn, to choose settings, to test, and so many further curves just before those
    that choose. Thresholds come from the curves to learn, or from the curves `like`"""
    x, y, xt, yt = curves(pool, data, pool, tests)
    assert examples <= pool - held - fresh, 'curves to learn from and further ones must not overlap'
    parts = [(x[:examples], y[:examples]), (x[pool - held:], y[pool - held:]), (xt, yt)]
    if fresh:
        parts.append((x[pool - held - fresh:pool - held], y[pool - held - fresh:pool - held]))
    out = []
    for b, (_, z) in zip(encode(ks.ENCODING, parts[0][0] if like is None else like, [p[0] for p in parts]), parts):
        w, n = window_bits(b, ks.WINDOW, 1)
        assert n == P and len(w) == D
        out.append((w.reshape(D, -1, P), z.astype(int)))
    return out


def pack_teacher(c):
    raw = b''.join(v.astype(k).tobytes() for v, k in ((c.A, '<u2'), (c.B, '<u2'), (c.T, 'u1')))
    return hashlib.sha256(raw).hexdigest(), base64.b64encode(raw).decode()


def teacher(which=1, gates=512, steps=40000, examples=8000):
    """The hidden circuit and the curves of its thresholds. It is read from a file; if it is not there, it is learned again, with a fixed number
    of steps, but another machine may then get another circuit"""
    x, y, *_ = curves(examples, 1006 + which, examples, 10)
    c = Circuit(D, 10, gates // 4, 4, np.random.default_rng(9298 + 2 * which))
    kept = {n: (sha, text) for n, sha, text in (line.split() for line in open(TEACHERS))} if os.path.exists(TEACHERS) else {}
    if str(which) in kept:
        sha, text = kept[str(which)]
        raw, n = base64.b64decode(text), c.K
        assert hashlib.sha256(raw).hexdigest() == sha and len(raw) == 5 * n, f'teacher {which} is damaged'
        c.A[:], c.B[:], c.T[:] = np.frombuffer(raw[:2 * n], '<u2'), np.frombuffer(raw[2 * n:4 * n], '<u2'), np.frombuffer(raw[4 * n:], 'u1')
        return c, x
    print(f'\n*** WARNING: TEACHER {which} IS NOT IN {TEACHERS}. IT IS LEARNED AGAIN. ITS LABELS MAY DIFFER FROM THOSE OF OTHER MACHINES ***\n', file=sys.stderr, flush=True)
    W, _ = window_bits(encode(ks.ENCODING, x, (x,))[0], ks.WINDOW, 1)
    rng = np.random.default_rng(9299 + 2 * which)
    s = Parts([c], [np.arange(P)], W.reshape(D, -1, P), y.astype(int), 1.4, 2048)
    for _ in range(steps):
        s.step(rng)
    with open(TEACHERS, 'a') as f:
        f.write(' '.join((str(which), *pack_teacher(c))) + '\n')
    return c, x


def says(K, world):
    """The votes for class j in region r are the teacher's votes for class says[r, j]"""
    rng = np.random.default_rng((9400, world, K))
    return np.array([rng.permutation(10) for _ in range(K)])


def taught(kind, c, W, region, rules, names):
    """The hidden classes of the curves with plain bits W, and whether they are clear (no tie for the most votes)"""
    W, Z = translate(W, region, rules) if kind == 'looks' else W, 0
    for r in np.unique(region):
        z = count(c, fp.pack(W[:, :, region == r]))[:, :W.shape[1]]
        Z = Z + (z[names[r]] if kind == 'says' else z)
    top = np.sort(Z, 0)
    return Z.argmax(0), top[-1] > top[-2]


Hidden = collections.namedtuple('Hidden', 'learn hold test clear region rules names')


def hidden_world(K, world=1, which=1, examples=4000, data=7, kind='looks', **sizes):
    """A world whose structure is only in the labels, for any learner. learn, hold, test: (plain bits (608, curves, positions), classes);
    clear: test curves without a tie; region of every position; rules of the regions (looks), what they say (says). Labels cost nothing here:
    whoever learns must use only `learn`, and `hold` to choose settings"""
    c, x = teacher(which)
    region, rules, names = make_regions(K, world), make_rules('turns', K, world), says(K, world)
    sets = [(W, *taught(kind, c, W, region, rules, names)) for W, _ in bits(examples, data, like=x, **sizes)]
    return Hidden(*((W, y) for W, y, _ in sets), sets[2][2], region, rules, names)


def with_place(W):
    return np.concatenate([W, np.broadcast_to(AFTER[:, None], (P - 1, W.shape[1], P))])


# ---------------------------------------------------------------- circuits

class Parts:
    """Circuits that each work at some of the positions and learn together: one loss for the sum of all their votes"""

    def __init__(self, circuits, where, W, y, sharp, batch):
        self.where = where
        self.f = [fp.Fast(c, fp.pack(W[:, :, on]), y, sharp, batch) for c, on in zip(circuits, where)]
        n = sum(len(on) for on in where)
        for f in self.f:
            m = f.c.votes * n
            f.scale = sharp / m ** .5
            f.power = np.exp(np.arange(-m, m + 1) * f.scale)
            f.G = (np.exp(2 * f.scale * np.arange(-f.c.votes, f.c.votes + 1)) - 1).astype(np.float32)
        first = self.f[0]
        first.Z = sum(f.Z for f in self.f)
        first.loss = first.measure(first.Z, first.total, first.each)
        self.share(first)

    def share(self, f):
        for g in self.f:
            g.Z, g.new, g.total, g.total2, g.each, g.each2, g.loss = f.Z, f.new, f.total, f.total2, f.each, f.each2, f.loss

    def step(self, rng, only=None):
        """One gate, all gates at work are equally likely. only: the part that may change"""
        size = np.array([len(f.at_work) * (only is None or i == only) for i, f in enumerate(self.f)])
        f = self.f[rng.choice(len(size), p=size / size.sum())] if len(size) > 1 else self.f[0]
        before = f.accepted
        f.step(rng)
        if f.accepted > before and len(self.f) > 1:
            self.share(f)


def count(c, W):
    V = np.zeros((c.at[-1],) + W.shape[1:], np.uint64)
    V[:c.d] = W
    for k in range(c.d, len(V)):
        fp.compute_whole(V, k, c.A[k - c.d], c.B[k - c.d], c.T[k - c.d])
    Z = np.zeros((c.J, 64 * W.shape[2]), np.int32)
    fp.count_votes(V, c.at[-2], c.votes, Z, np.ones(len(V), bool))
    return Z


def wrong(circuits, packed, y):
    """Errors in percent. packed: the words that each circuit reads"""
    return 100 * float((sum(count(c, W) for c, W in zip(circuits, packed))[:, :len(y)].argmax(0) != y).mean())


def learn_circuits(circuits, where, sets, a, rng, seconds, marks, only=None):
    """Learn on sets[0]; errors on all sets at these times (not counted as learning)"""
    (W, y), packed = sets[0], [[fp.pack(W[:, :, on]) for on in where] for W, _ in sets]
    s, start, away, track, marks = Parts(circuits, where, W, y, a.sharp, a.batch), time.perf_counter(), 0., [], list(marks)
    while True:
        now = time.perf_counter() - start - away
        if marks and now >= marks[0]:
            pause = time.perf_counter()
            track.append((marks.pop(0), *(wrong(circuits, p, z) for p, (_, z) in zip(packed, sets))))
            away += time.perf_counter() - pause
        if now >= seconds:
            break
        s.step(rng, only)
    return track, s


# ---------------------------------------------------------------- networks

def make_net(method, region, d, width):
    import torch
    from torch import nn
    K = int(region.max()) + 1
    many = {'net_separate': (K, K, K), 'net_first': (K, 1, 1), 'net_last': (1, 1, K)}.get(method, (1, 1, 1))
    if method == 'net_routed':
        many = (K, 1, 1)
    where = [torch.tensor(np.flatnonzero(region == r)) for r in range(K)] if max(many) > 1 and method != 'net_routed' else [torch.arange(P)]

    class Net(nn.Module):
        """The window network of real_net.py; each layer is there once, or once for every region"""

        def __init__(self):
            super().__init__()
            self.l = nn.ModuleList(nn.ModuleList(nn.Linear(i, o) for _ in range(n)) for n, i, o in zip(many, (d, width, width), (width, width, 10)))
            self.drop, self.progress, self.names = 0., 1., None
            if method == 'net_routed':
                self.route = nn.Parameter(.01 * torch.randn(P, K))

        def choice(self):
            """The share of every first layer at every position"""
            if self.progress >= .5:
                return nn.functional.one_hot(self.route.argmax(1), K).float()
            return (self.route / .1 ** (2 * self.progress)).softmax(1)

        def routed(self, z):
            c = self.choice()
            w, b = torch.stack([l.weight for l in self.l[0]]), torch.stack([l.bias for l in self.l[0]])
            w = (c @ w.flatten(1)).view(P, width, d)
            return torch.baddbmm((c @ b)[:, None], z.transpose(0, 1), w.transpose(1, 2)).transpose(0, 1)

        def forward(self, z, without=None):
            z, out = z.transpose(1, 2), 0.
            for r, on in enumerate(where):
                if r == without:
                    continue
                h = z[:, on] if len(where) > 1 else z
                for i, l in enumerate(self.l):
                    if i == 0 and method == 'net_routed':
                        h = self.routed(h)
                    else:
                        h = l[r if len(l) > 1 else 0](nn.functional.dropout(h, self.drop, self.training) if i else h)
                    h = h.relu() if i < 2 else h
                if self.names is not None:  # told what every region says
                    h = h[:, torch.arange(P)[:, None], self.names]
                out = out + h.sum(1)
            return out / P ** .5
    return Net()


def net_wrong(m, x, y, without=None):
    import torch
    m.eval()
    with torch.no_grad():
        z = torch.cat([m(p.float(), without) for p in x.split(500)])
    m.train()
    return 100 * float((z.argmax(1).numpy() != y).mean())


def learn_net(m, sets, rate, steps, decay, params=None, watch=None, flat=False, look=None, often=None):
    """As in real_net.py. sets: [(x (curves, bits, positions) as tensor, classes)]. watch: steps at which all errors are measured, or look(step) is called.
    often = (N, share): this share of every batch comes from the first N curves"""
    import torch
    (x, y), track = sets[0], []
    y, params = torch.tensor(y).long(), list(params or m.parameters())
    for p in m.parameters():
        p.requires_grad_(any(p is q for q in params))
    route = [p for p in params if p is getattr(m, 'route', None)]  # which layer a position uses: learned 10 times as fast, no decay
    groups = [dict(params=[p for p in params if not any(p is q for q in route)], times=1.)] + [dict(params=route, times=10., weight_decay=0.)] * bool(route)
    o, order = torch.optim.AdamW(groups, rate, weight_decay=decay), torch.randperm(len(x))
    m.train()
    at = 0
    for step in range(steps + 1):
        if watch and step in watch:
            m.progress = max(m.progress, step / steps)
            track.append(look(step) if look else (step, *(net_wrong(m, u, v) for u, v in sets)))
        if step == steps:
            break
        if at >= len(x):
            order, at = torch.randperm(len(x)), 0
        i, at, f = order[at:at + 100], at + 100, step / steps
        if often:
            i = torch.cat([i[:round(100 * (1 - often[1]))], torch.randint(often[0], (round(100 * often[1]),))])
        for g in o.param_groups:
            g['lr'] = g['times'] * rate * (1. if flat else min(1, f / .05 + .01) * (.5 + .5 * np.cos(np.pi * f)))
        m.progress = f
        o.zero_grad()
        torch.nn.functional.cross_entropy(m(x[i].float()), y[i]).backward()
        o.step()
    return track


def tensors(sets):
    import torch
    return [(torch.from_numpy(np.ascontiguousarray(W.transpose(1, 0, 2))), y) for W, y in sets]


# ---------------------------------------------------------------- runs

def start(a, world, sets, rules, region):
    """What each method reads"""
    told = a.method.endswith('told')
    if a.labels == 'real':
        out = [(W.copy() if told else translate(W, region, rules), y) for W, y in sets]
    else:
        out = [(translate(W, region, rules) if told and a.labels == 'looks' else W.copy(), y) for W, y in sets]
    if a.rare:
        W, r = out[0][0], np.bincount(region).argmax()
        W[:, a.rare:, region == r] = 0
    return [(with_place(W), y) for W, y in out] if a.method.endswith('place') else out


def first_learning(a, seed, sets, region):
    """Learn from nothing. Returns the learned thing, its places and the errors"""
    d = len(sets[0][0])
    if a.method.startswith('net'):
        import torch
        torch.set_num_threads(1), torch.manual_seed(seed)
        m = make_net(a.method, region, d, a.width)
        m.drop = a.drop
        if a.labels == 'says' and a.method == 'net_told':
            m.names = torch.tensor(says(a.regions, seed)[region])
        t = tensors(sets)
        steps = max(a.steps, a.epochs * len(sets[0][1]) // 100)
        track = learn_net(m, t, a.rate, steps, a.decay, watch=(steps,), often=(a.rare, a.share) if a.rare and a.share else None)
        return m, None, track
    rng = np.random.default_rng(seed)
    where = [np.flatnonzero(region == r) for r in range(region.max() + 1)] if a.method == 'separate' else [np.arange(P)]
    circuits = [Circuit(d, 10, a.gates // 4, 4, rng) for _ in where]
    return circuits, where, learn_circuits(circuits, where, sets, a, rng, a.seconds, [a.seconds / 4, a.seconds / 2, a.seconds])[0]


def tell(a, seed, start_time, **more):
    if a.labels != 'real':
        more = dict(labels=a.labels, teacher=a.teacher, **more)
    if a.rare:
        more = dict(rare=a.rare, share=a.share, **more)
    keys = ['mode', 'family', 'regions', 'examples', 'method', 'data'] + (['width', 'rate', 'epochs', 'steps', 'decay', 'drop'] if a.method.startswith('net') else ['gates', 'seconds'])
    print(json.dumps(dict({k: getattr(a, k) for k in keys}, seed=seed, **more, time=round(time.perf_counter() - start_time))), flush=True)


def learn(a):
    for seed in a.seeds:
        begin = time.perf_counter()
        if a.labels == 'real':
            region, rules, sets = make_regions(a.regions, seed), make_rules(a.family, a.regions, seed), bits(a.examples, a.data)
        else:
            assert a.family == 'turns' and (a.labels == 'looks' or a.method.startswith('net')), 'turns only; says: networks only'
            h = hidden_world(a.regions, seed, a.teacher, a.examples, a.data, a.labels)
            region, rules, sets = h.region, h.rules, [h.learn, h.hold, h.test, (h.test[0][:, h.clear], h.test[1][h.clear])]
        sets = start(a, seed, sets, rules, region)
        m, _, track = first_learning(a, seed, sets, region)
        more = dict(borders=round(ks.rand_index(m.route.argmax(1).numpy(), region), 3), used=ks.by_first(m.route.argmax(1).tolist()) if a.regions <= 7 else None) if a.method == 'net_routed' else {}
        tell(a, seed, begin, **more, train=track[-1][1], held=track[-1][2], test=track[-1][3], **(dict(clear=track[-1][4], ties=round(100 * (1 - h.clear.mean()), 2)) if a.labels != 'real' else {}), track=[[round(v, 2) for v in t] for t in track])


def change(a):
    """Task B"""
    for seed in a.seeds:
        begin = time.perf_counter()
        region, rules = make_regions(a.regions, seed), make_rules(a.family, a.regions, seed)
        assert max(a.few) <= FRESH and a.labels == 'real'
        plain = bits(a.examples, a.data, fresh=FRESH)
        old = start(a, seed, plain, rules, region)
        learned, where, track = first_learning(a, seed, old[:3], region)
        r = int(np.bincount(region).argmax())
        new = start(a, seed, plain, [rules[-1] if i == r else rules[i] for i in range(a.regions)], region)
        base = dict(before=track[-1][3], changed=r, positions=int((region == r).sum()))
        rng, fresh = np.random.default_rng((seed, 5)), {}
        if a.method.startswith('net'):
            import torch
            kept = {k: v.clone() for k, v in learned.state_dict().items()}
            t = tensors(new)
            base['nothing'] = net_wrong(learned, *t[2])
            if a.method != 'net_place':
                base['without'] = net_wrong(learned, *t[2], without=r)
            own = {'net_place': lambda: learned.parameters(), 'net_first': lambda: learned.l[0][r].parameters(), 'net_separate': lambda: [p for l in learned.l for p in l[r].parameters()]}[a.method]
            watch = (0, 10, 30, 100, 300, 1000, 2000)
            for few in a.few:
                best, some = None, (t[3][0][:few], t[3][1][:few])

                def look(step):  # the test curves are measured only where the held ones are best so far
                    nonlocal best
                    held = net_wrong(learned, *t[1])
                    if best is None or held < best[0]:
                        best = held, net_wrong(learned, *t[2]), net_wrong(learned, *some), step, rate
                for rate in (.0005, .001, .002):
                    learned.load_state_dict(kept)
                    torch.manual_seed(seed)
                    learn_net(learned, [some], rate, watch[-1], a.decay, own(), watch, True, look)
                fresh[few] = [round(v, 4) for v in best]
        else:
            packed = [[fp.pack(W[:, :, on]) for on in where] for W, _ in new]
            base['nothing'] = wrong(learned, packed[2], new[2][1])
            if a.method == 'separate':
                rest = [i for i in range(len(where)) if i != r]
                base['without'] = wrong([learned[i] for i in rest], [packed[2][i] for i in rest], new[2][1])
            kept = [(c.A.copy(), c.B.copy(), c.T.copy()) for c in learned]
            for few in a.few:
                for c, k in zip(learned, kept):
                    c.A[:], c.B[:], c.T[:] = k
                sets = [(new[3][0][:, :few], new[3][1][:few]), new[1], new[2]]
                marks = [0] + [a.again * 2. ** -i for i in range(8, -1, -1)]
                way = learn_circuits(learned, where, sets, a, rng, a.again, marks, r if a.method == 'separate' else None)[0]
                t, train, held, test = min(way, key=lambda w: w[2])
                fresh[few] = [round(v, 4) for v in (held, test, train, t)]
        tell(a, seed, begin, **base, few=fresh)


def rules(a):
    """Share of the bits of real curves that differ between the rules of two regions, and between a rule and no rule"""
    W = bits(500, a.data)[0][0]
    for K in (2, 4, 8, 16):
        for world in a.seeds:
            R = make_rules(a.family, K, world)
            seen = [W[s] ^ i[:, None, None] for s, i in R]
            apart = [100 * (seen[i] != seen[j]).mean() for i in range(len(R)) for j in range(i)]
            versions = np.mean([len({(int(s[b]), int(i[b])) for s, i in R[:K]}) for b in range(D)])
            print(f'{a.family} K {K:2} world {world} | sizes {np.bincount(make_regions(K, world)).tolist()} | bits that differ between two rules: {min(apart):.0f} to {max(apart):.0f}% | different versions of a bit: {versions:.1f}', flush=True)


# ---------------------------------------------------------------- check

def check():
    rng = np.random.default_rng(0)
    C = code()
    apart = (C[:, None] != C).sum(2)
    assert len(C) == 16 and apart[~np.eye(16, dtype=bool)].min() == 4
    for name, word in (('same', [0] * 8), ('upside', [1] * 7 + [0]), ('backwards', [0] * 7 + [1]), ('detail', [0, 1] + [0] * 6)):
        assert all((u == v).all() for u, v in zip(turns(word), ks.rule(name))), name  # the known rules are among them
    x = rng.integers(0, 2, (D, 40, P)).astype(np.uint8)
    for family in ('turns', 'random'):
        for K in (1, 2, 4, 8, 16):
            for world in (1, 2, 3):
                R, region = make_rules(family, K, world), make_regions(K, world)
                assert len(R) >= K and region.max() == K - 1 and (np.diff(region) >= 0).all() and np.bincount(region).min() >= 2
                for s, i in R:  # an exact signed permutation, and undone by its inverse
                    assert (np.sort(s) == np.arange(D)).all() and set(i) <= {0, 1}
                y = translate(x, region, R)
                assert (translate(y, region, [inverse(r) for r in R]) == x).all()
                differ = min([((s != u) | (i != v)).sum() for n, (s, i) in enumerate(R) for u, v in R[:n]], default=D)
                assert differ >= 3 * 48, (family, K, differ)  # the three smallest filters have 48, 64 and 80 bits
    # the bound is exact: a circuit whose wires are renamed in every region gives the votes that it gives on the plain bits
    c = Circuit(D, 10, 64, 4, rng)
    region, R = make_regions(8, 1), make_rules('random', 8, 1)
    y, renamed = translate(x, region, R), 0
    for r in range(8):
        on, (s, i), e = np.flatnonzero(region == r), inverse(R[r]), Circuit(D, 10, 64, 4, rng)
        e.T[:] = c.T
        for side, (w, v) in enumerate(((c.A, e.A), (c.B, e.B))):
            v[:] = w
            v[w < D] = s[w[w < D]]
            turned = np.zeros(len(w), bool)
            turned[w < D] = i[w[w < D]] == 1
            e.T[turned] = [sum((int(t) >> (k ^ (1 << side)) & 1) << k for k in range(4)) for t in e.T[turned]]
        renamed = renamed + count(e, fp.pack(y[:, :, on]))
    assert (renamed == count(c, fp.pack(x)))[:, :40].all()  # after them: filled up
    # circuits that learn together: loss, counts and errors equal a plain evaluation, and a frozen part stays as it is
    z, a = (x[0].sum(1).astype(int) + x[1, :, 3]) % 10, argparse.Namespace(sharp=1.4, batch=0)
    where = [np.flatnonzero(region == r) for r in range(8)]
    cs = [Circuit(D, 10, 64, 4, rng) for _ in where]
    s = Parts(cs, where, y, z, 1.4, 0)
    first = s.f[0].loss
    for step in range(400):
        s.step(rng, None if step < 300 else 2)
        if step == 299:
            kept = [np.concatenate([c.A, c.B, c.T]) for c in cs]
        if step % 100 == 99:
            Z = sum(count(c, fp.pack(y[:, :, on])) for c, on in zip(cs, where))
            q = Z[:, :40] * 1.4 / (cs[0].votes * P) ** .5
            loss = (np.log(np.exp(q).sum(0)) - q[z, np.arange(40)]).sum()
            assert (Z[:, :40] == s.f[5].Z[:, :40]).all() and all(abs(f.loss - loss) < 1e-6 * loss for f in s.f)
    same = [(np.concatenate([c.A, c.B, c.T]) == k).all() for c, k in zip(cs, kept)]
    assert loss < first / 2 and sum(f.accepted for f in s.f[3:]) > 20
    live = [all((c.T[f.at_work - D] == k[2 * c.K:][f.at_work - D]).all() for _ in (0,)) for c, k, f in zip(cs, kept, s.f)]
    assert all(l for i, l in enumerate(live) if i != 2) and not same[2]
    # the same curves whatever the number to learn from; told does not depend on the world; the network's parts
    (u, v), h, t = bits(300, 7, 1000, 200, 500)
    (u2, v2), h2, t2 = bits(800, 7, 1000, 200, 500)
    assert (v == v2[:300]).all() and (h[1] == h2[1]).all() and (t[1] == t2[1]).all() and len(h[1]) == 200 and len(t[1]) == 500
    assert (u2[:, :300] == u).mean() > .97  # thresholds from other curves
    # the few curves of task B are none of the others, and asking for them changes nothing else
    more, raw = bits(700, 7, 1000, 200, 500, fresh=100), curves(1000, 7, 1000, 500)
    assert all((p[0] == q[0]).all() and (p[1] == q[1]).all() for p, q in zip(more, bits(700, 7, 1000, 200, 500))) and len(more) == 4
    w, _ = window_bits(encode(ks.ENCODING, raw[0][:700], (raw[0][700:800],))[0], ks.WINDOW, 1)
    assert (w.reshape(D, -1, P) == more[3][0]).all() and (raw[1][700:800] == more[3][1]).all() and len(np.unique(np.concatenate(raw[::2]), axis=0)) == 1500
    region, R = make_regions(4, 1), make_rules('random', 4, 1)  # uneven: only the largest region, only later curves to learn from
    big = region == np.bincount(region).argmax()
    for method in ('told', 'separate', 'place'):
        o = argparse.Namespace(method=method, rare=100, labels='real')
        got, full = (start(o, 1, [(u, v), h, t], R, region) for o.rare in (100, 0))
        assert (got[0][0][:, :100] == full[0][0][:, :100]).all() and not got[0][0][:D, 100:][:, :, big].any() and (got[0][0][:, 100:][:, :, ~big] == full[0][0][:, 100:][:, :, ~big]).all()
        assert all((p[0] == q[0]).all() for p, q in zip(got[1:], full[1:])) and (full[0][0][:D] == (u if method == 'told' else translate(u, region, R))).all()
    region, R = make_regions(8, 1), make_rules('random', 8, 1)
    raw, *_ = curves(800, 7, 1000, 500)
    w, _ = window_bits(encode(ks.ENCODING, raw, (raw,))[0], ks.WINDOW, 1)
    assert (w.reshape(D, -1, P) == u2).all()
    import torch
    torch.manual_seed(0)
    m = make_net('net_separate', region, D, 16)
    X = tensors([(y, z)])[0][0]
    whole = m(X.float())
    byhand = sum(m.l[2][region[p]](m.l[1][region[p]](m.l[0][region[p]](X[:, :, p].float()).relu()).relu()) for p in range(P)) / P ** .5
    assert torch.allclose(whole, byhand, atol=1e-5)
    # a network with its own first layer can do the translation exactly
    one, many = make_net('net_told', region, D, 16), make_net('net_first', region, D, 16)
    many.l[1].load_state_dict(one.l[1].state_dict()), many.l[2].load_state_dict(one.l[2].state_dict())
    with torch.no_grad():
        for r in range(8):
            s_, i_ = R[r]  # bit k of the region is bit s[k] of the plain curve, inverted or not
            sign, w0 = torch.tensor(1. - 2 * i_).float(), one.l[0][0].weight
            many.l[0][r].weight[:] = w0[:, s_] * sign
            many.l[0][r].bias[:] = one.l[0][0].bias + (w0[:, s_] * torch.tensor(i_).float()).sum(1)
        assert torch.allclose(many(X.float()), one(tensors([(x, z)])[0][0].float()), atol=1e-4)
        routed = make_net('net_routed', region, D, 16)  # the true map, chosen by hand, is the network with told borders
        routed.l.load_state_dict(many.l.state_dict())
        routed.route[:] = torch.nn.functional.one_hot(torch.tensor(region), 8).float()
        assert torch.allclose(routed(X.float()), many(X.float()), atol=1e-4)
        routed.progress = 0.  # and a mixture is one
        c = routed.route.softmax(1)
        h = sum(c[:, k][None, :, None] * routed.l[0][k](X.float().transpose(1, 2)) for k in range(8)).relu()
        assert torch.allclose(routed(X.float()), routed.l[2][0](routed.l[1][0](h).relu()).sum(1) / P ** .5, atol=1e-4)
    before = [p.clone() for p in many.parameters()]
    learn_net(many, [(X, z)], .01, 5, 1., many.l[0][3].parameters(), flat=True)
    moved = [not torch.equal(p, q) for p, q in zip(many.parameters(), before)]
    assert [i for i, m_ in enumerate(moved) if m_] == [6, 7]
    check_labels()
    print('rules are exact signed permutations, differ, and undo; the known rules are among them; a circuit with renamed wires votes as on plain curves (the bound is reachable);'
          ' circuits that learn together have the right loss and frozen ones stay; test curves are fixed; a network with own first layers can translate exactly, and only what may learn moves')


def check_labels():
    import torch
    small = dict(pool=1000, held=200, tests=500)
    for which, K, world in ((1, 2, 1), (1, 4, 2), (1, 16, 1), (2, 4, 1), (2, 16, 2)):
            c, x = teacher(which)
            plain = bits(300, 7, like=x, **small)
            for kind in ('looks', 'says'):
                h, more = (hidden_world(K, world, which, n, kind=kind, **small) for n in (300, 800))
                region, R, names, y = h.region, h.rules, h.names, h.test[1]
                assert all((g[0] == p[0]).all() for g, p in zip(h[:3], plain))  # the same inputs in every world
                assert all((g[0] == m[0][:, :g[0].shape[1]]).all() and (g[1] == m[1][:len(g[1])]).all() for g, m in zip(h[:3], more[:3]))  # more curves change nothing
                assert len(np.unique(y)) >= 8 and (y != count(c, fp.pack(plain[2][0]))[:, :500].argmax(0)).mean() > .2  # and other classes
                Z = sum(count(c, fp.pack(plain[2][0][R[region[p]][0]][:, :, p:p + 1] ^ R[region[p]][1][:, None, None])) if kind == 'looks'
                        else count(c, fp.pack(plain[2][0][:, :, p:p + 1]))[names[region[p]]] for p in range(P))[:, :500]  # position by position
                assert (Z.argmax(0) == y).all() and (((Z == Z.max(0)).sum(0) == 1) == h.clear).all()
                for method in ('net_first', 'net_told'):
                    o = argparse.Namespace(method=method, rare=0, labels=kind)
                    got = start(o, world, h[:3], R, region)
                    assert all((g[1] == p[1]).all() for g, p in zip(got, h[:3]))
                    if method == 'net_first' or kind == 'says':
                        assert all((g[0] == p[0]).all() for g, p in zip(got, plain))
                    else:  # the teacher, told, is always right
                        assert wrong([c], [fp.pack(got[2][0])], y) == 0
            # a network with own first layers can look as told, one with own last layers can say as told
            X, one = tensors(plain[2:3])[0][0], make_net('net_told', region, D, 16)
            first, last = make_net('net_first', region, D, 16), make_net('net_last', region, D, 16)
            with torch.no_grad():
                for m, own in ((first, 0), (last, 2)):
                    for i in range(3):
                        if i != own:
                            m.l[i].load_state_dict(one.l[i].state_dict())
                for r in range(K):
                    back, no = inverse(R[r])
                    w = one.l[0][0].weight[:, back] * torch.tensor(1. - 2 * no).float()
                    first.l[0][r].weight[:] = w
                    first.l[0][r].bias[:] = one.l[0][0].bias + (one.l[0][0].weight[:, back] * torch.tensor(no).float()).sum(1)
                    last.l[2][r].weight[:], last.l[2][r].bias[:] = one.l[2][0].weight[names[r]], one.l[2][0].bias[names[r]]
                look = tensors([(translate(plain[2][0], region, R), y)])[0][0]
                assert torch.allclose(first(X.float()), one(look.float()), atol=1e-4)
                one.names = torch.tensor(names[region])
                assert torch.allclose(last(X.float()), one(X.float()), atol=1e-4)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'rules', 'learn', 'change'])
    p.add_argument('--family', default='random', choices=['turns', 'random'])
    p.add_argument('--regions', type=int, default=4)
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--method', default='place', choices=['told', 'place', 'separate', 'net_told', 'net_place', 'net_separate', 'net_first', 'net_last', 'net_routed'])
    p.add_argument('--teacher', type=int, default=1, help='which hidden teacher (looks, says)')
    p.add_argument('--labels', default='real', choices=['real', 'looks', 'says'], help='looks and says: the rules are hidden in the labels only')
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--gates', type=int, default=2048)
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--sharp', type=float, default=1.4)
    p.add_argument('--seconds', type=float, default=240.)
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--rate', type=float, default=.001)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--steps', type=int, default=0, help='at least so many')
    p.add_argument('--decay', type=float, default=1.)
    p.add_argument('--drop', type=float, default=0.)
    p.add_argument('--rare', type=int, default=0, help='only so many curves to learn from show the largest region. 0: all')
    p.add_argument('--share', type=float, default=0., help='with --rare, for networks: share of every batch that is drawn from those curves')
    p.add_argument('--few', type=int, nargs='*', default=[50, 200, 1000])
    p.add_argument('--again', type=float, default=60., help='seconds of further learning for circuits in task B')
    p.add_argument('--seeds', type=int, nargs='*', default=[1], help='of the world (borders, rules) and of the learner')
    a = p.parse_args()
    {'check': check, 'rules': lambda: rules(a), 'learn': lambda: learn(a), 'change': lambda: change(a)}[a.mode]()
