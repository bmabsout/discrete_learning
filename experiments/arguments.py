"""The three things adder_calls.py takes from arguments.py. A stand-in until the whole file (the search for the arguments of a call) is here"""
import math
import numpy as np
import compose


class Block:
    def __init__(self, table):
        self.F = np.asarray(table, np.int64)  # (outputs, patterns), port i is bit i of the pattern
        self.m, self.k = len(self.F), int(math.log2(self.F.shape[1]))

    def __call__(self, inputs):
        return self.F[:, (np.asarray(inputs, np.int64) << np.arange(self.k)[:, None]).sum(0)]


def block_of(bodies, b):
    n = bodies[b][0]
    return Block(np.array(compose.run_plain(bodies, b, list(compose.bits_of(np.arange(1 << n), n)))))


def values(S, refs):
    Z = np.concatenate([np.zeros((1, S.shape[1]), np.uint8), S])
    return np.array([Z[r >> 1] ^ (r & 1) for r in refs])
