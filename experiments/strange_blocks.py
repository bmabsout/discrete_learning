"""
Controls for predict_rule.py: the same learning in growing blocks, without the search for regions.

  --method fixed   one circuit for all positions. No structure is proposed, only the unchanged copy still competes
  --method told    the true regions are given and stay. Proposed is only that a whole region reads through another setting

  python strange_blocks.py learn --method told --task strange ...     (all other arguments as for strange_predict.py)
"""
import sys

import numpy as np

import known_structure as ks
import one_rule as o

i = sys.argv.index('--method')
method = sys.argv[i + 1]
del sys.argv[i:i + 2]
assert method in ('fixed', 'told')
regions, birth, told = ks.regions, o.Evidence.birth, {}


def known(task, seed):
    out = regions_of(task, seed)
    told['zone'] = np.asarray(out[0]).copy()
    return out


def settings_only(self, m, not_again):
    """The first part of Evidence.birth: a whole zone reads through other settings"""
    best, zones = (0., None), np.unique(m.zone)
    for z in zones if len(zones) > 1 else []:
        i, j = m.zone == z, m.zone != z
        for k in range(8):
            score = (self.S[k] - self.now)[i][:, j].sum()
            if score > best[0] and (m.unit[z] != k).any() and (z, None, k) not in not_again:
                best = score, (int(z), None, k)
    return best


o.Evidence.birth = settings_only
o.Learner.border = lambda self, judge: None
import strange
import predict_rule as p

regions_of, ks.regions = ks.regions, known
source = open(p.__file__).read()
line = "if len(zones) > 1:  # the zone that can vanish"
assert source.count(line) == 1
exec(compile(source.replace(line, "if False:  # no zone vanishes").split("if __name__ == '__main__':\n")[0], p.__file__, 'exec'), p.__dict__)
Free = p.Free


def start(d, J, width, depth, rng, most):
    """The circuit at the start: with the true regions, all of them the same circuit"""
    m = Free(d, J, width, depth, rng, most)
    if method == 'told':
        for w in m.Z:
            w[:] = w[0]
        m.unit[:], m.zone = m.unit[0], told['zone'].astype(m.zone.dtype)
        m.sync()
    return m


class Start(Free):
    def __new__(cls, *x):
        return start(*x)


plain_learn = p.learn


def learn(m, X, y, rng, a, watch=None):
    zone = m.zone.copy()
    out = plain_learn(m, X, y, rng, a, watch)
    assert (m.zone == zone).all()
    return out


run_source = p.run


def run(a):
    p.Free, twin = Start, Free.twin

    def copy(self, rng):  # copies of a circuit are made as before
        p.Free = Free
        try:
            return twin(self, rng)
        finally:
            p.Free = Start
    Free.twin = copy
    run_source(a)


p.learn, p.run = learn, run
exec(compile(open('strange_predict.py').read(), 'strange_predict.py', 'exec'))
