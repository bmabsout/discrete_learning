"""
Regions whose combination was never shown. What a region does has two hidden parts, and new regions combine parts known from others.

WORLD. 16 regions, numbers shuffled, each in one of 4 rows and one of 4 columns. The row turns the input (a word of 8 choices: each of the 7
filters upside down or not, windows backwards or not), the column renames the 10 classes. A curve lies in one region: all its windows are
turned, its class is renamed. 6 regions are left out so that every row and column keeps at least 2 of the 10 shown ones, and these are connected.
GIVEN  the region's NUMBER with every curve; 400 labelled curves for each of the 10; for each of the 6: 200 curves without labels and n labelled
       ones (n = 0, 1, 2, 5, 10; several draws). Not given: rows, columns, how many there are
TEST   10000 fixed curves, each in one of the 6 (test) and once more in one of the 10 (shown)
METHODS
  told      turn and renaming undone, one network: the bound
  own       first and last layer for every region number, the middle is shared. A new region starts from the mean of the 10
  codes     first layer = mixture of --base layers, weights = the region's input code; last layer = the same with its output code. In a new
            region only the codes are learned, from the best of the 10 x 10 known pairs of codes, for 0 or more steps (0: a choice from a list)
              labels     both codes from the n labels
              unlabelled the input code from the curves without labels: known code, or steps, for which the first layer's outputs have
                         the means and covariances that they have in the shown regions. The output code from the labels
  words     codes, but the first layer is told the language of turns: one first layer, and the input code is a weight (softmax) for each of
            the 256 words; the layer reads the mean of the bits as undone by all words with these weights. Last layers as in codes
  discrete  every region's turn against the first shown region, by the Gaussian likelihood of the bits over all 256 words; its renaming
            by one assignment on the predictions of a network; both kept in lists, a new entry costs ln 256 or ln 10!, a known one the ln of
            the list's length. One network on all curves in one frame. New regions: turn from the curves without labels, renaming by
            predicted nats of the n labels; without labels the mean over the list. It is given the language of turns
Settings for own and codes (steps, rate) are chosen for every n on 2000 held curves of the 6 regions, which is generous to them.

  python unseen_pairs.py check
  python unseen_pairs.py run --method discrete --data 7 --world 1
"""
import argparse
import itertools
import json
import os
import time

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import gammaln

import many_regions as mr

P, D, SHOWN, EACH, FREE, FEW = mr.P, mr.D, 10, 400, 200, (0, 1, 2, 5, 10)
DRAWS, POOL, HELD, TESTS = 10, 10000, 2000, 10000
WORDS = [np.array(w) for w in itertools.product((0, 1), repeat=8)]
OVERLAP = 16  # neighbour windows repeat what a bit says about so many times


def make_world(world):
    """row, column of the 16 numbers; the 10 shown numbers, the 6 new ones; 4 turns; 4 renamings: class c is called names[column][c]"""
    rng = np.random.default_rng((9500, world))
    cell = rng.permutation(16)
    row, col = cell // 4, cell % 4
    while True:
        new = np.sort(rng.choice(16, 16 - SHOWN, replace=False))
        shown = np.setdiff1d(np.arange(16), new)
        if min(np.bincount(row[shown], minlength=4).min(), np.bincount(col[shown], minlength=4).min()) < 2:
            continue
        group = {shown[0]}  # connected by common rows or columns
        for _ in range(SHOWN):
            group |= {s for s in shown for g in group if row[s] == row[g] or col[s] == col[g]}
        if len(group) == SHOWN:
            break
    words = mr.code()[rng.permutation(16)[:4]]
    return dict(row=row, col=col, shown=shown, new=new, words=words, names=np.array([rng.permutation(10) for _ in range(4)]))


def turn(W, region, rule):
    """Curves W (bits, curves, positions), curve i under the rule of its region"""
    out = np.empty_like(W)
    for r in np.unique(region):
        on, (s, v) = region == r, rule[r]
        out[:, on] = W[s][:, on] ^ v[:, None, None]
    return out


def make_data(w, data, sizes=(POOL, HELD, TESTS), each=EACH, free=FREE, draws=DRAWS):
    """Parts (bits, called classes, region number): learn, free (classes are for the check only), few (draws x 10 for every new region, in order), held, test, seen"""
    (pool, held, tests), few = sizes, max(FEW) * draws
    n = [each * SHOWN, free * len(w['new']), few * len(w['new'])]
    assert sum(n) <= pool - held
    (W, y), (H, yh), (T, yt) = mr.bits(sum(n), data, pool, held, tests)
    rng = np.random.default_rng((9600, data, tests))
    cut = np.cumsum([0] + n)
    parts = dict(learn=(W[:, :cut[1]], y[:cut[1]], np.tile(w['shown'], each)), free=(W[:, cut[1]:cut[2]], y[cut[1]:cut[2]], np.tile(w['new'], free)),
                 few=(W[:, cut[2]:], y[cut[2]:], np.repeat(w['new'], few)), held=(H, yh, rng.choice(w['new'], len(yh))),
                 test=(T, yt, rng.choice(w['new'], len(yt))), seen=(T, yt, rng.choice(w['shown'], len(yt))))
    rule = [mr.turns(w['words'][r]) for r in w['row']]
    return {k: (turn(W, r, rule), w['names'][w['col'][r], y], r) for k, (W, y, r) in parts.items()}


def pick(w, i, draw, n, draws=DRAWS):
    """Which curves of `few` are the n labelled ones of new region number i in this draw"""
    return (i * draws + draw) * max(FEW) + np.arange(n)


# ---------------------------------------------------------------- networks

def torch_():
    import torch
    torch.set_num_threads(1)
    return torch


def make_net(regions, kind, base, width, start=1., times=30., soft=False, noise=0.):
    """kind own: a layer for each of the regions; codes: mixtures of base layers; one: one layer. Regions are given as indices 0 to regions - 1"""
    torch = torch_()
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            many = {'own': regions, 'codes': base, 'words': base, 'one': 1}[kind]
            first = [nn.Linear(D, width) for _ in range(1 if kind == 'words' else many)]
            last = [nn.Linear(width, 10) for _ in range(many)]
            self.W, self.b = (nn.Parameter(torch.stack([getattr(l, k).detach() for l in first])) for k in ('weight', 'bias'))
            self.V, self.c = (nn.Parameter(torch.stack([getattr(l, k).detach() for l in last])) for k in ('weight', 'bias'))
            self.middle, self.drop, self.times = nn.Linear(width, width), 0., times
            self.soft, self.noise = soft, noise
            if kind == 'codes':
                self.input, self.output = (nn.Parameter(torch.randn(regions, base) * (start if soft else base ** -.5)) for _ in range(2))
            if kind == 'words':
                self.input, self.output = nn.Parameter(start * torch.randn(regions, 256)), nn.Parameter(torch.randn(regions, base) * (start if soft else base ** -.5))
                # bit i undone by a word depends on two of its choices: its filter upside down or not, backwards or not
                kind_of = np.repeat(np.arange(7), np.diff(mr.START))
                some = [undo([up] * 7 + [back]) for back in (0, 1) for up in (0, 1)]
                self.source, self.no = (torch.tensor(np.array([s[k] for s in some])) for k in (0, 1))
                W = np.array(WORDS)
                self.uses = torch.tensor(np.array([[(W[:, f] == up) & (W[:, 7] == back) for f in range(7)] for back in (0, 1) for up in (0, 1)])).float()  # (4, filters, words)
                self.filter = torch.tensor(kind_of)

        def mix(self, code):
            """Weights of the base layers: the code itself or its softmax"""
            return code.softmax(0) if self.soft else code

        def noisy(self, code):
            return code + self.noise * torch.randn_like(code) if self.training and self.noise else code

        def fast(self, p):
            """How many times faster a code is learned: logits only"""
            logits = p is self.input and kind == 'words' or self.soft
            return self.times if logits else 1.

        def first(self, x, r, code=None):
            """x (curves, bits, positions), all of region r. Outputs (curves, positions, width) before the threshold"""
            if kind == 'codes':
                code = self.mix(self.noisy(self.input[r]) if code is None else code)
                W, b = torch.tensordot(code, self.W, 1), code @ self.b
            elif kind == 'words':
                q = (self.uses @ (self.noisy(self.input[r]) if code is None else code).softmax(0))[:, self.filter]  # (4, bits)
                x = sum(q[k][:, None] * (x[:, self.source[k]] - self.no[k][:, None].float()).abs() for k in range(4))
                W, b = self.W[0], self.b[0]
            else:
                W, b = (self.W[r], self.b[r]) if kind == 'own' else (self.W[0], self.b[0])
            return torch.nn.functional.linear(x.transpose(1, 2), W, b)

        def parts(self, code):
            """The first layer is linear in these few numbers: weights of the base layers, or of the ways (4) to undo each of the 7 filters"""
            return self.mix(code) if kind == 'codes' else (self.uses @ code.softmax(0)).flatten()

        def pieces(self, x):
            """(parts, curves, positions, width): the first layer's outputs for each of the parts alone, and what is always added"""
            f = torch.nn.functional
            if kind == 'codes':
                return torch.stack([f.linear(x.transpose(1, 2), W, b) for W, b in zip(self.W, self.b)]), 0.
            out = []
            for k in range(4):
                z = (x[:, self.source[k]] - self.no[k][:, None].float()).abs()
                out += [f.linear(z[:, self.filter == i].transpose(1, 2), self.W[0][:, self.filter == i]) for i in range(7)]
            return torch.stack(out), self.b[0]

        def layer(self, code):
            """The first layer of a region with this input code, as weights and bias on the bits that the region shows"""
            if kind == 'codes':
                code = self.mix(code)
                return torch.tensordot(code, self.W, 1), code @ self.b
            q = (self.uses @ code.softmax(0))[:, self.filter]
            W, b = torch.zeros_like(self.W[0]), self.b[0]
            for k in range(4):
                part = self.W[0] * q[k]
                W, b = W.index_add(1, self.source[k], part * (1. - 2 * self.no[k])), b + part @ self.no[k].float()
            return W, b

        def pooled(self, h):
            f = torch.nn.functional
            h = self.middle(f.dropout(h.relu(), self.drop, self.training)).relu()
            return f.dropout(h, self.drop, self.training).sum(1) / P ** .5

        def rest(self, h, r, code=None):
            return self.last(self.pooled(h), r, code)

        def last(self, h, r, code=None):
            if kind in ('codes', 'words'):
                code = self.mix(self.noisy(self.output[r]) if code is None else code)
                V, c = torch.tensordot(code, self.V, 1), code @ self.c
            else:
                V, c = (self.V[r], self.c[r]) if kind == 'own' else (self.V[0], self.c[0])
            return torch.nn.functional.linear(h, V, P ** .5 * c)

        def forward(self, x, region):
            out = x.new_zeros(len(x), 10)
            for r in region.unique().tolist():
                on = region == r
                out[on] = self.rest(self.first(x[on], r), r)
            return out
    return Net()


def as_tensor(W):
    return torch_().from_numpy(np.ascontiguousarray(W.transpose(1, 0, 2)))


def learn(m, x, y, region, rate, steps, drop, seed=1, decay=1., params=None, flat=False, watch=None, batch=100):
    torch = torch_()
    torch.manual_seed(seed + 1000)
    params = list(params or m.parameters())
    code = [p for p in params if any(p is q for q in (getattr(m, 'input', None), getattr(m, 'output', None)))]
    groups = [dict(params=[p for p in params if not any(p is q for q in code)], times=1.)] + [dict(params=[p], weight_decay=0., times=m.fast(p)) for p in code]
    o = torch.optim.AdamW(groups, rate, weight_decay=decay)
    y, region, order, at = torch.as_tensor(y).long(), torch.as_tensor(region).long(), torch.randperm(len(x)), 0
    m.drop = drop
    m.train()
    for step in range(steps):
        if at >= len(x):
            order, at = torch.randperm(len(x)), 0
        i, at, f = order[at:at + batch], at + batch, step / steps
        for g in o.param_groups:
            g['lr'] = g['times'] * rate * (1. if flat else min(1, f / .05 + .01) * (.5 + .5 * np.cos(np.pi * f)))
        o.zero_grad()
        torch.nn.functional.cross_entropy(m(x[i].float(), region[i]), y[i]).backward()
        o.step()
    m.eval()
    return m


def predict(m, x, region):
    """Log probabilities"""
    torch = torch_()
    region = torch.as_tensor(region).long()
    with torch.no_grad():
        return torch.cat([m(x[i:i + 500].float(), region[i:i + 500]) for i in range(0, len(x), 500)]).double().log_softmax(1).numpy()


def error(L, y):
    return 100 * float((L.argmax(1) != y).mean())


# ---------------------------------------------------------------- discrete

def moments(W):
    X = 2 * W.reshape(D, -1).astype(np.float32) - 1
    return (X @ X.T).astype(np.float64) / X.shape[1], X.mean(1).astype(np.float64)


class Gauss:
    """Likelihood of windows, nats for all windows of one curve divided by OVERLAP"""

    def __init__(self, M, mean, ridge=.05):
        C = M - np.outer(mean, mean) + ridge * np.eye(D)
        self.I, self.mean, self.size = np.linalg.inv(C), mean, np.linalg.slogdet(C)[1]
        self.ridge = ridge

    def __call__(self, M, mean, word):
        """Curves with these moments, their turn undone"""
        s, v = undo(word)
        sign = 1. - 2 * v
        M, mean = M[np.ix_(s, s)] * np.outer(sign, sign), mean[s] * sign
        square = (self.I * M).sum() - 2 * mean @ self.I @ self.mean + self.mean @ self.I @ self.mean
        return -.5 * (square + self.size) * P / OVERLAP


UNDO = {}


def undo(word):
    key = tuple(int(b) for b in word)
    if key not in UNDO:
        UNDO[key] = mr.inverse(mr.turns(key))
    return UNDO[key]


def renaming(L, y):
    """The best names for frame classes: name[c] is the called class. L: log probabilities of frame classes"""
    gain = np.zeros((10, 10))
    np.add.at(gain.T, y, L)
    return linear_sum_assignment(-gain)[1], gain


def nats(L, y, name):
    """-ln probability of the called classes y"""
    return -L[np.arange(len(y)), np.argsort(name)[y]].sum()


NEW_WORD, NEW_NAMES = np.log(256), gammaln(11)


def frame(W, word):
    s, v = undo(word)
    return W[s] ^ v[:, None, None]


def discrete_shown(W, y, region, shown, train, say=lambda *_: None):
    """Lists of turns and renamings, which one each shown region uses (frame: the first shown region), and the network of the frame"""
    M = {r: moments(W[:, region == r]) for r in shown}
    n = {r: int((region == r).sum()) for r in shown}
    first = shown[0]
    # turns: greedy, the region that is clearest joins; the likelihood of the frame is fitted again to all that have joined
    word = {first: WORDS[0]}
    while len(word) < len(shown):
        g = pooled(M, word)
        best = {}
        for r in shown:
            if r not in word:
                L = np.array([g(*M[r], u) for u in WORDS]) * n[r]
                a = np.argsort(-L)[:2]
                best[r] = (L[a[0]] - L[a[1]], WORDS[a[0]])
        r = max(best, key=lambda r: best[r][0])
        word[r] = best[r][1]
        say('turn of', int(r), word[r].tolist(), 'ahead by', round(best[r][0], 1), 'nats')
    # one entry for equal turns; again with everything known, an entry of the list is cheaper than a new one
    g = pooled(M, word)
    turns_ = [WORDS[0]]
    for r in shown[1:]:
        L = np.array([g(*M[r], u) for u in WORDS]) * n[r]
        cost = np.array([np.log(len(turns_)) if any((u == t).all() for t in turns_) else NEW_WORD for u in WORDS])
        word[r] = WORDS[(L - cost).argmax()]
        if not any((word[r] == t).all() for t in turns_):
            turns_.append(word[r])
    F = {r: frame(W[:, region == r], word[r]) for r in shown}
    # renamings: a network on the regions that have joined reads the others. The whole curve upside down may look alike, so labels test it too
    names, joined = {first: np.arange(10)}, [first]
    while len(joined) < len(shown):
        m = train(np.concatenate([F[r] for r in joined], 1), np.concatenate([np.argsort(names[r])[y[region == r]] for r in joined]), len(joined))
        scores = {}
        for r in shown:
            if r not in joined:
                L = m(F[r])
                name, _ = renaming(L, y[region == r])
                scores[r] = nats(L, y[region == r], name) / n[r], name
        ok = sorted(scores, key=lambda r: scores[r][0])[:max(1, len(joined))]  # the clearest first, twice as many every time
        for r in ok:
            names[r] = scores[r][1]
            joined.append(r)
            say('names of', int(r), names[r].tolist(), 'nats per curve', round(scores[r][0], 2))
    called = [names[first]]
    m = train(np.concatenate([F[r] for r in shown], 1), np.concatenate([np.argsort(names[r])[y[region == r]] for r in shown]), len(shown))
    for r in shown[1:]:
        L = m(F[r])
        tries = [(nats(L, y[region == r], c) + np.log(len(called)), i) for i, c in enumerate(called)]
        own, _ = renaming(L, y[region == r])
        if min(tries)[0] <= nats(L, y[region == r], own) + NEW_NAMES:
            names[r] = called[min(tries)[1]]
        else:
            names[r] = own
            called.append(own)
    m = train(np.concatenate([F[r] for r in shown], 1), np.concatenate([np.argsort(names[r])[y[region == r]] for r in shown]), len(shown), last=True)
    return dict(turns=turns_, called=called, word=word, names=names, net=m, gauss=pooled(M, word))


def pooled(M, word):
    A, b = 0., 0.
    for r, u in word.items():
        s, v = undo(u)
        sign = 1. - 2 * v
        A, b = A + M[r][0][np.ix_(s, s)] * np.outer(sign, sign), b + M[r][1][s] * sign
    return Gauss(A / len(word), b / len(word))


def choose_turn(g, turns_, W):
    """From curves without labels. Returns the word and whether it is new"""
    M, n = moments(W), W.shape[1]
    L = np.array([g(*M, u) for u in WORDS]) * n
    known = np.array([any((u == t).all() for t in turns_) for u in WORDS])
    best = (L - np.where(known, np.log(len(turns_)), NEW_WORD)).argmax()
    return WORDS[best], not known[best]


def choose_names(L, y, called):
    """Probabilities of the renamings [(share, name)] from labelled curves (L of the frame classes): known ones, and the best new one at its length"""
    options = [(-nats(L, y, c) - np.log(len(called)), c) for c in called]
    own, _ = renaming(L, y)
    if len(y) and not any((own == c).all() for c in called):
        options.append((-nats(L, y, own) - NEW_NAMES, own))
    v = np.array([o[0] for o in options])
    p = np.exp(v - v.max())
    return [(a, c) for a, (_, c) in zip(p / p.sum(), options)]


def renamed(L, name):
    """Log probabilities of called classes"""
    return L[:, np.argsort(name)]


# ---------------------------------------------------------------- runs

def summary(E):
    """E[n] = errors of the draws"""
    return {n: [round(float(np.mean(e)), 2), round(float(np.max(e)), 2)] for n, e in E.items()}


def run_told(a, w, S):
    rule = {r: undo(w['words'][w['row'][r]]) for r in range(16)}
    get = lambda k: (as_tensor(turn(S[k][0], S[k][2], rule)), np.array([np.argsort(w['names'][w['col'][r]])[c] for c, r in zip(S[k][1], S[k][2])]))
    x, y = get('learn')
    torch_().manual_seed(a.seed)
    m = learn(make_net(1, 'one', 1, a.width), x, y, np.zeros(len(y)), a.rate, a.steps, a.drop, a.seed)
    out = {k: error(predict(m, X, np.zeros(len(Y))), Y) for k in ('held', 'test', 'seen') for X, Y in (get(k),)}
    return dict(seen=out['seen'], held=out['held'], few={n: [out['test']] * 2 for n in FEW})


def run_discrete(a, w, S):
    notes = []

    def train(W, y, parts, last=False):
        torch_().manual_seed(a.seed)
        m = learn(make_net(1, 'one', 1, a.width), as_tensor(W), y, np.zeros(len(y)), a.rate, a.steps if last else 1000, a.drop, a.seed)
        return lambda V: predict(m, as_tensor(V), np.zeros(V.shape[1]))
    W, y, region = S['learn']
    d = discrete_shown(W, y, region, w['shown'], train, lambda *t: notes.append(' '.join(map(str, t))))
    same = lambda found, true: all((found[r] == found[s]) == (true[r] == true[s]) for r in w['shown'] for s in w['shown'])
    key_w, key_n = {r: tuple(d['word'][r]) for r in w['shown']}, {r: tuple(d['names'][r]) for r in w['shown']}
    out = dict(rows=same(key_w, w['row']), columns=same(key_n, w['col']), turns=len(d['turns']), called=len(d['called']))
    seen, (T, yt, rt) = [], S['seen']
    for r in w['shown']:
        on = rt == r
        seen.append((renamed(d['net'](frame(T[:, on], d['word'][r])), d['names'][r]).argmax(1) != yt[on]).sum())
    out['seen'] = 100 * float(sum(seen)) / len(yt)
    wrong_, right_turn, right_name = {n: np.zeros(DRAWS) for n in FEW}, 0, {n: 0. for n in FEW}
    T, yt, rt = S['test']
    first = w['shown'][0]
    for i, r in enumerate(w['new']):
        U, _, u = S['free']
        word, fresh = choose_turn(d['gauss'], d['turns'], U[:, u == r])
        true = (np.array(w['words'][w['row'][r]]) + w['words'][w['row'][first]]) % 2
        right_turn += int(matches(word, w['words'][w['row'][r]], w['words'][w['row'][first]]))
        on = rt == r
        L = d['net'](frame(T[:, on], word))
        for draw in range(DRAWS):
            for n in FEW:
                j = pick(w, i, draw, n)
                Lj = d['net'](frame(S['few'][0][:, j], word)) if n else np.zeros((0, 10))
                share = choose_names(Lj, S['few'][1][j], d['called'])
                p = sum(q * np.exp(renamed(L, c)) for q, c in share)
                wrong_[n][draw] += (p.argmax(1) != yt[on]).sum()
                truth = names_between(w, first, r)
                right_name[n] += (max(share, key=lambda s: s[0])[1] == truth).all() / DRAWS / len(w['new'])
    return dict(**out, few=summary({n: 100 * v / len(yt) for n, v in wrong_.items()}), turn_right=right_turn, names_right={n: round(v, 2) for n, v in right_name.items()}, notes=notes)


def names_between(w, first, r):
    """How region r calls what the first shown region calls c"""
    return w['names'][w['col'][r]][np.argsort(w['names'][w['col'][first]])]


def matches(word, new, first):
    """Undoing `word` in a region with turn `new` must give the bits as the region with turn `first` shows them"""
    x = np.arange(D)
    (s, v), (u, z), (q, k) = undo(word), mr.turns(new), mr.turns(first)
    return (u[s] == q).all() and ((z[s] ^ v) == k).all()


def run_net(a, w, S):
    """own and codes"""
    torch = torch_()
    index = {r: i for i, r in enumerate([*w['shown'], *w['new']])}  # the 6 new ones come after the 10
    at = lambda r: np.array([index[s] for s in r])
    x, y, region = as_tensor(S['learn'][0]), S['learn'][1], at(S['learn'][2])
    torch.manual_seed(a.seed)
    m = learn(make_net(16, a.method, a.base, a.width, a.start, a.times, a.soft, a.noise), x, y, region, a.rate, a.steps, a.drop, a.seed)
    out = dict(seen=error(predict(m, as_tensor(S['seen'][0]), at(S['seen'][2])), S['seen'][1]), train=error(predict(m, x, region), y))
    X = {k: as_tensor(S[k][0]) for k in ('free', 'few', 'held', 'test')}
    where = {k: {i: np.flatnonzero(S[k][2] == r) for i, r in enumerate(w['new'])} for k in ('free', 'held', 'test')}
    f = torch.nn.functional
    for p in m.parameters():
        p.requires_grad_(False)
    m.eval()
    if a.method == 'own':
        return dict(**out, **own_new(a, w, S, m, X, where))
    return dict(**out, **codes_new(a, w, S, m, x, region, X, where))


def best_settings(held, test):
    """held, test [setting][n]: wrong answers of every draw. The setting is chosen for every n by the held curves"""
    few, used = {}, {}
    for n in FEW:
        s = min(held, key=lambda s: held[s][n].mean())
        few[n], used[n] = test[s][n], s
    return dict(few=summary(few), used={n: str(s) for n, s in used.items()}, held={n: round(float(held[used[n]][n].mean()), 2) for n in FEW})


def own_new(a, w, S, m, X, where):
    torch = torch_()
    mean = [p[:SHOWN].mean(0, keepdim=True) for p in (m.W, m.b, m.V, m.c)]
    marks, held, test = (0, 10, 30, 100, 300), {}, {}
    draws = min(a.draws, 3)  # slow: every draw learns two whole layers
    for rate in (.0003, .001, .003):
        for t in marks:
            held[rate, t], test[rate, t] = ({n: np.zeros(draws) for n in FEW} for _ in range(2))
        for i in range(len(w['new'])):
            for draw in range(draws):
                for n in FEW:
                    q = make_net(1, 'one', 1, a.width)
                    q.middle.load_state_dict(m.middle.state_dict())
                    with torch.no_grad():
                        for p, v in zip((q.W, q.b, q.V, q.c), mean):
                            p.copy_(v)
                    j, before = pick(w, i, draw, n), 0
                    x, y = X['few'][j], S['few'][1][j]
                    for t in marks:
                        if t and n:
                            learn(q, x, y, np.zeros(n), rate, t - before, 0., decay=0., params=[q.W, q.b, q.V, q.c], flat=True)
                        q.eval()
                        for k, to in (('held', held), ('test', test)):
                            if k == 'test' and draw >= draws:
                                continue
                            o = where[k][i][:400]  # a part of the curves is enough here
                            to[rate, t][n][draw] += error(predict(q, X[k][o], np.zeros(len(o))), S[k][1][o]) / len(w['new'])
                        before = t
    return best_settings(held, test)


def codes_new(a, w, S, m, x, region, X, where):
    torch = torch_()
    f = torch.nn.functional
    known_in, known_out = m.input[:SHOWN].clone(), m.output[:SHOWN].clone()

    def shape(h):
        """Means and covariances of the first layer's outputs, over curves and positions"""
        h = h.reshape(-1, h.shape[-1])
        u = h.mean(0)
        return u, (h - u).T @ (h - u) / len(h)
    with torch.no_grad():
        shapes = [shape(m.first(x[region == i].float(), i)) for i in range(SHOWN)]
    unit = torch.stack([s[1].diagonal() for s in shapes]).mean(0).sqrt()
    goal = [torch.stack([s[k] for s in shapes]).mean(0) for k in (0, 1)]

    def apart(M, code):
        """M: mean and covariance of the bits of a region"""
        W, b = m.layer(code)
        u, C = W @ M[0] + b, W @ M[1] @ W.T
        return (((u - goal[0]) / unit) ** 2).mean() + ((C - goal[1]) / torch.outer(unit, unit)).pow(2).mean()

    def features(Z, code):
        """Everything before the last layer, for curves of a region with this input code"""
        with torch.no_grad():
            W, b = m.layer(code)
            return torch.cat([m.pooled(f.linear(q.transpose(1, 2), W, b)) for q in Z.split(500)])
    out = {}
    marks = (0, 10, 30) if a.quick else (0, 10, 30, 100, 300, 1000)
    for way in ('labels', 'unlabelled'):
        averaged = {n: np.zeros(a.draws) for n in FEW}
        by_region = np.zeros(len(w['new']))  # average, all labels, %
        held, codes = {}, {}  # test curves are read only for the settings that the held ones choose
        options = [(lr, t, pull) for lr in (.01, .03) for t in marks for pull in (0., 1.)]
        for s in options:
            held[s] = {n: np.zeros(a.draws) for n in FEW}
        for i in range(len(w['new'])):
            U = X['free'][where['free'][i]].float()
            if way == 'unlabelled':
                with torch.no_grad():
                    U = shape(U.transpose(1, 2))
                    far = torch.stack([apart(U, c) for c in known_in])
                start = known_in[far.argmin()].clone()
                code = start.clone().requires_grad_()
                o, best = torch.optim.Adam([code], .01 * m.fast(m.input)), (float(far.min()), start)
                for _ in range(200):
                    o.zero_grad()
                    v = apart(U, code)
                    if float(v.detach()) < best[0]:
                        best = float(v.detach()), code.detach().clone()
                    v.backward()
                    o.step()
                inputs = [start, best[1]]  # a known code, or one of its own; which is better is chosen like the other settings
            else:
                inputs = None
            Xh, yh = X['held'][where['held'][i]].float(), S['held'][1][where['held'][i]]
            # no choice and no steps: all pairs of known codes, weighted by how well they predict the n labels
            cand = known_in if inputs is None else inputs[0][None]
            o = where['test'][i]
            Z = X['test'][o].float()
            all_ = lambda F: torch.stack([m.last(F, 0, c).double().log_softmax(1) for c in known_out])
            with torch.no_grad():
                far_ = torch.stack([all_(features(Z, c)) for c in cand]).flatten(0, 1).exp()
                for draw in range(a.draws):
                    j = pick(w, i, draw, max(FEW))
                    near = torch.stack([all_(features(X['few'][j].float(), c)) for c in cand]).flatten(0, 1)
                    gain = near[:, range(len(j)), S['few'][1][j]]
                    for n in FEW:
                        guess = torch.tensordot(gain[:, :n].sum(1).softmax(0), far_, 1).argmax(1).numpy()
                        if n == max(FEW):
                            by_region[i] += 100 * float((guess != S['test'][1][o]).mean()) / a.draws
                        averaged[n][draw] += 100 * float((guess != S['test'][1][o]).sum()) / len(S['test'][1])
            fixed = {}  # features of the held curves for input codes that do not learn
            memory = {}
            for draw in range(a.draws):
                for n in FEW:
                    j = pick(w, i, draw, n)
                    z, y = X['few'][j].float(), torch.as_tensor(S['few'][1][j]).long()
                    for own in ((0, 1) if inputs else (0,)):
                        cand = inputs[own][None] if inputs else known_in
                        if inputs and own not in fixed:
                            fixed[own] = features(Xh, inputs[own])
                        if n:
                            with torch.no_grad():
                                H = [features(z, c) for c in cand]
                                loss = torch.stack([torch.stack([f.cross_entropy(m.last(h, 0, o), y, reduction='sum') for o in known_out]) for h in H])
                            b = int(loss.argmin())
                            small, add = m.pieces(z)
                            ci, co = cand[b // SHOWN].clone(), known_out[b % SHOWN].clone()
                        else:  # nothing says which: the mean of the known ones
                            ci, co = (cand.mean(0), known_out.mean(0))
                        for lr in (.01, .03):
                            for pull in (0., 1.):
                                if inputs and (pull > 0) != bool(own):
                                    continue  # here the last setting says: own input code or a known one
                                u, v = ci.clone().requires_grad_(inputs is None), co.clone().requires_grad_()
                                o, before = torch.optim.Adam([dict(params=[p], lr=lr * m.fast(m.input if p is u else m.output)) for p in (u, v) if p.requires_grad]), 0
                                for t in marks:
                                    if n:
                                        for _ in range(t - before):
                                            o.zero_grad()
                                            value = f.cross_entropy(m.last(H[0].clone() if inputs else m.pooled(torch.tensordot(m.parts(u), small, 1) + add), 0, v), y)
                                            if not inputs:
                                                value = value + pull * ((u - ci).pow(2).sum() + (v - co).pow(2).sum())
                                            value.backward()
                                            o.step()
                                    before = t
                                    now = u.detach().clone(), v.detach().clone()
                                    key = tuple(torch.cat(now).tolist())
                                    if key not in memory:
                                        memory[key] = 100 * float((m.last(fixed[own] if inputs else features(Xh, u.detach()), 0, now[1]).argmax(1).numpy() != yh).sum()) / len(S['held'][1])
                                    held[lr, t, pull][n][draw] += memory[key]
                                    codes[(lr, t, pull), n, i, draw] = now

        def score(some):
            """The setting is chosen for every n by the held curves"""
            few, used = {}, {}
            for n in FEW:
                used[n] = min(some, key=lambda s: held[s][n].mean())
                few[n] = np.zeros(a.draws)
                for i in range(len(w['new'])):
                    o, seen = where['test'][i], {}
                    Z = X['test'][o].float()
                    for draw in range(a.draws):
                        ci, co = codes[used[n], n, i, draw]
                        k = tuple(ci.tolist())
                        if k not in seen:
                            seen[k] = features(Z, ci)
                        few[n][draw] += 100 * float((m.last(seen[k], 0, co).argmax(1).numpy() != S['test'][1][o]).sum()) / len(S['test'][1])
            return dict(few=summary(few), used={n: str(s) for n, s in used.items()}, held={n: round(float(held[used[n]][n].mean()), 2) for n in FEW})
        got, zero = score(options), score([s for s in options if s[1] == 0])
        out[way] = dict(**got, choice=zero, average=dict(few=summary(averaged), regions=by_region.round(1).tolist()))  # choice: 0 steps; average: all known pairs weighted by the labels
    # which layers the shown regions use, beside the hidden rows and columns; the same of the new regions
    use = lambda q: [m.mix(c).numpy().round(2).tolist() for c in q] if a.method == 'codes' else None
    out['learned'] = dict(row=w['row'][w['shown']].tolist(), col=w['col'][w['shown']].tolist(), input=use(known_in), output=use(known_out), new=[w['row'][w['new']].tolist(), w['col'][w['new']].tolist()])
    return out


def run(a):
    begin = time.perf_counter()
    w = make_world(a.world)
    S = make_data(w, a.data)
    got = {'told': run_told, 'discrete': run_discrete}.get(a.method, run_net)(a, w, S)
    print(json.dumps(dict(method=a.method, data=a.data, world=a.world, base=a.base if a.method in ('codes', 'words') else None, width=a.width, **(dict(start=a.start, times=a.times) if a.method == 'words' or a.soft else {}), **(dict(soft=a.soft, noise=a.noise, quick=a.quick) if a.soft or a.noise or a.quick else {}), rate=a.rate, steps=a.steps, drop=a.drop, seed=a.seed, **got, time=round(time.perf_counter() - begin)),
                     default=lambda v: v.item()), flush=True)


# ---------------------------------------------------------------- check

def check():
    for world in range(1, 21):
        w = make_world(world)
        row, col, shown, new = (w[k] for k in ('row', 'col', 'shown', 'new'))
        assert len({(r, c) for r, c in zip(row, col)}) == 16 and len(shown) == 10 and not set(shown) & set(new)
        assert np.bincount(row[shown], minlength=4).min() >= 2 and np.bincount(col[shown], minlength=4).min() >= 2
        assert len({tuple(v) for v in w['words']}) == 4 and len({tuple(v) for v in w['names']}) == 4
    w = make_world(1)
    S = make_data(w, 7, (1500, 300, 400), 40, 20, 5)
    plain = mr.bits(400 + 120 + 300, 7, 1500, 300, 400)
    rule = [mr.turns(w['words'][r]) for r in w['row']]
    for k, (W, y) in (('test', plain[2]), ('held', plain[1])):
        X, c, r = S[k]
        for i in range(0, 300, 7):  # curve by curve
            s, v = rule[r[i]]
            assert (X[:, i] == W[s, i] ^ v[:, None]).all() and c[i] == w['names'][w['col'][r[i]]][y[i]] and r[i] in w['new']
    assert set(S['learn'][2]) == set(w['shown']) == set(S['seen'][2]) and set(S['free'][2]) == set(w['new']) and (np.bincount(S['learn'][2])[w['shown']] == 40).all()
    for i, r in enumerate(w['new']):
        assert all((S['few'][2][pick(w, i, d, 10, 5)] == r).all() for d in range(5))
    # turns: undone exactly, and `matches` knows the right one from all others
    for u in WORDS[::17]:
        x = np.random.default_rng(0).integers(0, 2, (D, 3, P)).astype(np.uint8)
        s, v = mr.turns(u)
        assert (frame(x[s] ^ v[:, None, None], u) == x).all()
    A, B = w['words'][0], w['words'][1]
    assert sum(matches(u, A, B) for u in WORDS) == 1
    # the likelihood of moments is that of the curves, and is highest for the right word
    W = plain[0][0]
    M, mean = moments(W[:, :400])
    g = Gauss(M, mean)
    X = (2 * W[:, 400:420].reshape(D, -1) - 1.).T
    by = -.5 * (np.einsum('ij,jk,ik->i', X - mean, g.I, X - mean) + g.size).mean() * P / OVERLAP
    X8 = 2 * W[:, 400:420].astype(np.float32) - 1
    assert abs(g(*moments(W[:, 400:420]), WORDS[0]) - by) < 1e-3 * abs(by) and X8.shape[0] == D
    # renamings: found from noisy predictions, and one labelled curve is worth its nats
    rng = np.random.default_rng(3)
    true = rng.permutation(10)
    c = rng.integers(0, 10, 200)
    L = np.log(np.where(np.arange(10) == c[:, None], .91, .01))
    got, _ = renaming(L, true[c])
    assert (got == true).all() and abs(nats(L, true[c], true) + 200 * np.log(.91)) < 1e-9
    other = np.roll(true, 1)
    share = choose_names(L[:1], true[c][:1], [true, other])
    assert abs(share[0][0] / share[1][0] - 91) < 1e-6 and (renamed(L, true).argmax(1) == true[c]).all()
    assert [round(p, 6) for p, _ in choose_names(np.zeros((0, 10)), np.zeros(0, int), [true, other])] == [.5, .5]
    # networks: a mixture whose codes are single ones is the network with own layers; told's network can be written as codes
    torch = torch_()
    torch.manual_seed(0)
    own, mix, x = make_net(4, 'own', 1, 16), make_net(5, 'codes', 4, 16), as_tensor(plain[0][0][:, :30]).float()
    with torch.no_grad():
        for k in ('W', 'b', 'V', 'c'):
            getattr(mix, k).copy_(getattr(own, k))
        mix.middle.load_state_dict(own.middle.state_dict())
        mix.input[:4], mix.output[:4] = torch.eye(4), torch.eye(4)[[1, 0, 3, 2]]
        r = torch.arange(30) % 4
        want = torch.stack([own.rest(own.first(x[i:i + 1], int(r[i])), int(r[i]) ^ 1)[0] for i in range(30)])
        assert torch.allclose(mix(x, r), want, atol=1e-4)
        # the weights of one word undo it
        say = make_net(3, 'words', 4, 16)
        for k in range(0, 256, 23):
            code = torch.full((256,), -50.)
            code[k] = 50.
            s, v = mr.turns(WORDS[k])
            moved = torch.tensor(np.ascontiguousarray((plain[0][0][:, :30][s] ^ v[:, None, None]).transpose(1, 0, 2))).float()
            assert torch.allclose(say.first(moved, 0, code), torch.nn.functional.linear(x.transpose(1, 2), say.W[0], say.b[0]), atol=1e-4)
        # three ways to the same first layer
        for q in (mix, say):
            code = q.input[0]
            (W, b), (small, add) = q.layer(code), q.pieces(x)
            for h in (torch.nn.functional.linear(x.transpose(1, 2), W, b), torch.tensordot(q.parts(code), small, 1) + add):
                assert torch.allclose(h, q.first(x, 0), atol=1e-4)
    before = [p.clone() for p in own.parameters()]
    learn(own, x, np.arange(30) % 10, np.full(30, 2), .01, 5, 0., params=[own.W, own.V], decay=0.)
    moved = [(p != q).flatten(1).any(1).tolist() if p.dim() == 3 else bool((p != q).any()) for p, q in zip(own.parameters(), before)]
    assert moved[0] == [False, False, True, False] and moved[2] == moved[0] and not any(moved[i] for i in (1, 3, 4, 5))
    print('worlds are as described and connected; every curve has the bits and the name of its region; turns undo; the likelihood of moments is right; renamings are found;'
          ' mixtures contain own layers; only what may learn moves')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'run'])
    p.add_argument('--method', default='discrete', choices=['told', 'own', 'codes', 'words', 'discrete'])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--world', type=int, default=1)
    p.add_argument('--base', type=int, default=4, help='codes: so many first and last layers are mixed')
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--start', type=float, default=1., help='words: spread of the logits at the start')
    p.add_argument('--times', type=float, default=30., help='words: the logits learn so many times as fast')
    p.add_argument('--soft', action='store_true', help='codes, words: codes are logits, the layers are averaged with their softmax')
    p.add_argument('--noise', type=float, default=0., help='codes, words: noise on the codes while the network learns')
    p.add_argument('--quick', action='store_true', help='at most 30 steps in a new region')
    p.add_argument('--rate', type=float, default=.003)
    p.add_argument('--steps', type=int, default=4000)
    p.add_argument('--drop', type=float, default=.3)
    p.add_argument('--draws', type=int, default=DRAWS)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    check() if a.mode == 'check' else run(a)
