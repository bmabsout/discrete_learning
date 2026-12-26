"""
The tasks of known_structure.py and one more, `strange`, for every method, with the same line of arguments.

strange: from a hidden place on, an exact signed permutation of the bits that no setting of one_rule.py can say. Within every
filter the places of the window are permuted at random, about half of the units are turned (threshold k becomes
"not above 15 - k"), and the thresholds of every unit are moved around by half their number (k + 8 modulo 16). The last part makes
sure that no unit can be said by a setting: without it 22 of the 38 could, by chance. Written after one_rule.py was fixed. The permutation is the same for all seeds.

  python strange.py one_rule --task strange ...      python strange.py known --method zones --task strange ...
"""
import sys

import numpy as np

import known_structure as ks
import one_rule

plain_rule, plain_regions = ks.rule, ks.regions


def rule(name):
    if name != 'strange':
        return plain_rule(name)
    rng, source, invert, start = np.random.default_rng(424242), [], [], 0
    for _, width in ks.FILTERS:
        n = ks.WINDOW - width + 1
        k, o = (x.ravel() for x in np.meshgrid(np.arange(ks.BINS), np.arange(n), indexing='ij'))
        place, turn = rng.permutation(n)[o], (rng.random(n) < .5)[o]
        source.append(start + (np.where(turn, ks.BINS - 1 - k, k) + 8) % 16 * n + place)
        invert.append(turn)
        start += ks.BINS * n
    return np.concatenate(source), np.concatenate(invert).astype(np.uint8)


def regions(task, seed):
    r, rules = plain_regions('border' if task == 'strange' else task, seed)
    return r, ['same', 'strange'] if task == 'strange' else rules


ks.rule, ks.regions = rule, regions
if __name__ == '__main__':
    which, task = sys.argv.pop(1), sys.argv[sys.argv.index('--task') + 1]
    s, i = rule('strange')
    assert sorted(s) == list(range(608))
    module = {'one_rule': one_rule, 'known': ks}[which]
    sys.argv[sys.argv.index('--task') + 1] = 'border'
    import argparse
    plain_parse = argparse.ArgumentParser.parse_args

    def parse(self, *x):
        a = plain_parse(self, *x)
        a.task = task
        return a
    argparse.ArgumentParser.parse_args = parse
    source = open(module.__file__).read().split("if __name__ == '__main__':\n")[1]
    exec(compile('if True:\n' + source, module.__file__, 'exec'), module.__dict__)
