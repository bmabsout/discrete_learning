"""Arithmetic from part of all inputs: (inputs, outputs) to learn from and unseen. The split is that of structure_descent.learn"""
import numpy as np


def arithmetic(name, share, seed):
    import structure_descent as sd
    sd.TASKS.setdefault('add 8', ([8, 8], lambda a, b: a + b, 9))
    X, Y = sd.data(name)
    order = np.random.default_rng(seed).permutation(X.shape[1])
    seen, new = np.split(order, [int(share * len(order))])
    return tuple(np.ascontiguousarray(v) for v in (X[:, seen], Y[:, seen], X[:, new], Y[:, new]))
