"""
Composition: circuits made of definitions that call each other, learned by exact changes.

Convolution, a turned region, a loop and a library are one operation: a known block is called
with other arguments. A program is an ordered list of definitions, the last one is main. The
body of a definition is an ordered list of items, and an item is a call: of a primitive (one
of the 16 tables of two inputs) or of an earlier definition. An argument is any earlier signal
of the same body: 0, a port, an output of an item. Arguments of definitions and the lists of
outputs may be inverted (for gates the table does that).

One criterion judges every change, in nats: the exact length of the program plus an exact code
for its mistakes. For each answer bit with k mistakes in E examples this is
-ln of the mean of r^k (1-r)^(E-k) over all rates of mistakes r from 0 to 1/2. (Without the limit
of 1/2 an answer that is always wrong would cost as little as one that is always right.)

Length. A whole number n costs ln((n+1)(n+2)): the number of definitions, their ports and
outputs, the items of each body. The name of an item is adaptive, (count + 1/N) / (all + 1).
An argument first tells its class, adaptive over five: NEW, then ln(signals visible here) and
ln 2 for the inversion except in gates; the NEXT item or port after the argument before it; the
same argument of the previous call of this name MOVED on to the next item or port (a shift, and
for its own outputs a loop), or the SAME; the next OUTPUT of the item read before. Items are
counted per name. What nobody reads is free and serves as random trial structure: items, ports
and outputs alike. So a definition is paid for once, a call by its name and arguments.

Moves. Gate: all pairs of wires with all tables, from four counts of a flip if the gate is used
once, else by evaluating it in all calls at once; a new gate on a wire; two new gates that
correct a wire; an argument or output; a run of arguments (a whole number instead of its bits);
an output of a call replaced; a new call, semantic: wherever its outputs equal signals, also with
all orders of the inputs of a cone (fit), or before or after a stage; abstraction together with
all other places that match or compute the same; inlining; order of a body. Heat: exponential
noise, so at heat 1 programs are drawn with probability exp(-nats).

  python compose.py check
  python compose.py run TASK SEED [--examples 300] [--arm nested|flat|none|enumerate|chain] [--seconds 120]
                        [--start known] [--library 200]
  tasks: add4 sum3 sum4 mul4 nested single_A single_B single_C pairs_A pairs_B pairs_C
"""
import argparse
import itertools
import math
import os
import pickle
import sys
import time
from collections import namedtuple

import numpy as np
from numba import njit, types
from numba.extending import intrinsic

DEFS, SL, ARG, OUT, PORT, FMAX, CAPS = 10, 128, 12, 12, 20, 3000, 24
MAIN, ITEM = DEFS - 1, 1 + PORT
RUNS = 280 + PORT  # longest list of runs of signals
SIG = ITEM + SL * OUT
NEXT, MOVED, SAME, OUTPUT, NEW = range(5)

# K: names (-1 empty, 0..15 table, 16+e definition e). References are 2 * signal + inverted.
Prog = namedtuple('Prog', 'K A O np no top lib')
Work = namedtuple('Work', 'used outl loc cap ft fa fb V V2 U nxt LN LI LC LT LK FLIP')
Data = namedtuple('Data', 'X Y mask LF')


@intrinsic
def ctpop(typingctx, x):
    def codegen(context, builder, sig, args):
        return builder.ctpop(args[0])
    return types.uint64(types.uint64), codegen


def new_prog(nin, nout):
    P = Prog(np.full((DEFS, SL), -1), np.zeros((DEFS, SL, ARG), np.int64), np.zeros((DEFS, OUT), np.int64),
             np.zeros(DEFS, np.int64), np.zeros(DEFS, np.int64), np.zeros(DEFS, np.int64), np.zeros(DEFS, np.int64))
    P.np[MAIN], P.no[MAIN] = nin, nout
    return P


def flip_table(t, ia, ib):
    return sum(((t >> ((i ^ ia) + 2 * (j ^ ib))) & 1) << (i + 2 * j) for i in range(2) for j in range(2))


def new_work(D, price=1.):
    """price: of a nat of length, against a nat of loss (1 is the criterion, 0 fits only)"""
    W = len(D.mask)
    n = np.arange(4000.)
    LK = np.zeros((DEFS + 1, 2000))
    for d in range(DEFS + 1):
        LK[d] = -np.log(np.arange(2000) + 1 / (16 + d))
    FLIP = np.array([[[flip_table(t, i, j) for j in range(2)] for i in range(2)] for t in range(16)])
    L = Work(np.zeros((DEFS, SIG), np.bool_), np.zeros((DEFS, OUT), np.bool_), np.zeros((DEFS + 1, SIG), np.int64),
                np.zeros((CAPS, SIG), np.int64), np.zeros(FMAX, np.int64), np.zeros(FMAX, np.int64), np.zeros(FMAX, np.int64),
                np.zeros((FMAX, W), np.uint64), np.zeros((FMAX, W), np.uint64), np.zeros((SIG, W), np.uint64), np.zeros(SL, np.int64),
                price * np.log(np.maximum(n, 1)), price * np.log((n + 1) * (n + 2)), -price * np.log(n + .5), price * np.log(n + 2.5), price * LK, FLIP)
    L.V[1:1 + len(D.X)] = D.X
    return L


def pack(B):
    """(signals, cases) of 0/1 -> words"""
    B = np.asarray(B, np.uint8)
    W = (B.shape[1] + 63) // 64
    full = np.zeros((len(B), 64 * W), np.uint8)
    full[:, :B.shape[1]] = B
    return np.packbits(full, axis=1, bitorder='little').view(np.uint64).copy()


def make_data(X, Y):
    E = X.shape[1]
    choose = lambda n, k: math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    half = np.logaddexp.accumulate([choose(E + 1, j) for j in range(E + 1, 0, -1)])[::-1] - (E + 1) * math.log(2)
    lf = np.array([math.log(E + 1) + choose(E, k) - half[k] for k in range(E + 1)]) - math.log(2)
    return Data(pack(X), pack(Y), pack(np.ones((1, E)))[0], lf)


@njit(cache=True)
def kind(t):
    if t == 0 or t == 15:
        return 0
    if t == 10 or t == 5:
        return 1
    if t == 12 or t == 3:
        return 2
    return 3


@njit(cache=True)
def sig(i, o):
    return ITEM + i * OUT + o


# ------------------------------------------------------------ length and value of a program

@njit(cache=True)
def body_live(P, L, d):
    used = L.used[d]
    for o in range(P.no[d]):
        if L.outl[d, o]:
            used[P.O[d, o] >> 1] = True
    for i in range(P.top[d] - 1, -1, -1):
        k = P.K[d, i]
        if k < 0:
            continue
        if k < 16:
            if used[sig(i, 0)]:
                q = kind(k)
                if q & 1:
                    used[P.A[d, i, 0] >> 1] = True
                if q & 2:
                    used[P.A[d, i, 1] >> 1] = True
        else:
            e, some = k - 16, False
            for o in range(P.no[e]):
                if used[sig(i, o)]:
                    some = True
                    L.outl[e, o] = True
            if some:
                for p in range(P.np[e]):
                    if L.used[e, 1 + p]:
                        used[P.A[d, i, p] >> 1] = True


@njit(cache=True)
def spread(P, L, last):
    """What is needed, from the outputs marked in L.outl, for all definitions up to `last`"""
    before = -1
    while True:
        ports = 0
        for d in range(last, -1, -1):
            some = False
            for o in range(P.no[d]):
                some |= L.outl[d, o]
            if some:
                body_live(P, L, d)
                if d < last:
                    for p in range(P.np[d]):
                        ports += L.used[d, 1 + p]
        if ports == before or ports == 0:
            return
        before = ports


@njit(cache=True)
def live(P, L):
    for d in range(DEFS):
        L.used[d, :ITEM + P.top[d] * OUT] = False
    L.outl[:] = False
    L.outl[MAIN, :P.no[MAIN]] = True
    spread(P, L, MAIN)


@njit(cache=True)
def is_live(P, L, d, i):
    k = P.K[d, i]
    if k < 0:
        return False
    for o in range(1 if k < 16 else P.no[k - 16]):
        if L.used[d, sig(i, o)]:
            return True
    return False


@njit(cache=True)
def after(ports, nxt, r):
    """The reference moved on: next port, or the same output of the next item of that name. -1: none"""
    s = r >> 1
    if s == 0:
        return -1
    if s < ITEM:
        return r + 2 if s < ports else -1
    i = (s - ITEM) // OUT
    return r + 2 * OUT * (nxt[i] - i) if nxt[i] >= 0 else -1


@njit(cache=True)
def name_class(ports, nxt, r, before, other):
    if before >= 0 and after(ports, nxt, before) == r:
        return NEXT
    if other >= 0:
        if after(ports, nxt, other) == r:
            return MOVED
        if other == r:
            return SAME
    if before >= 2 * ITEM and r == before + 2 and (r >> 1) % OUT != ITEM % OUT:
        return OUTPUT
    return NEW


@njit(cache=True)
def length(P, L):
    """Nats to write down the program; needs live()"""
    c = np.zeros(5, np.int64)
    names = np.zeros(16 + DEFS, np.int64)
    last = np.empty(16 + DEFS, np.int64)
    nd = 0
    for d in range(MAIN):
        if P.lib[d]:
            nd += 1
            continue
        for o in range(P.no[d]):
            if L.outl[d, o]:
                nd += 1
                break
    cost, items, refs = L.LI[nd], 0, 0
    for d in range(DEFS):
        if P.lib[d]:
            continue
        ports = outs = n = 0
        for o in range(P.no[d]):
            outs += L.outl[d, o]
        if outs == 0:
            continue
        for p in range(P.np[d]):
            ports += L.used[d, 1 + p]
        if d < MAIN:
            cost += L.LI[ports] + L.LI[outs]
        else:
            ports = P.np[d]
        see = 1 + ports
        last[:] = -1
        for i in range(P.top[d]):
            k = P.K[d, i]
            if k < 0:
                continue
            nout = 0
            for o in range(1 if k < 16 else P.no[k - 16]):
                nout += L.used[d, sig(i, o)]
            if nout == 0:
                continue
            n += 1
            cost += L.LK[nd, names[k]]
            names[k] += 1
            other, before, q = last[k], -1, kind(k) if k < 16 else 0
            L.nxt[i] = -1
            for p in range(2 if k < 16 else P.np[k - 16]):
                if not ((q >> p) & 1 if k < 16 else L.used[k - 16, 1 + p]):
                    continue
                r = P.A[d, i, p]
                z = name_class(P.np[d], L.nxt, r, before, P.A[d, other, p] if other >= 0 else -1)
                cost += L.LC[c[z]]
                c[z] += 1
                refs += 1
                if z == NEW:
                    cost += L.LN[see] + (0. if k < 16 else L.LN[2])
                before = r
            if other >= 0:
                L.nxt[other] = i
            last[k] = i
            see += nout
        items += n
        cost += L.LI[n]
        before = -1
        for o in range(P.no[d]):
            if not L.outl[d, o]:
                continue
            r = P.O[d, o]
            z = name_class(P.np[d], L.nxt, r, before, -1)
            cost += L.LC[c[z]]
            c[z] += 1
            refs += 1
            if z == NEW:
                cost += L.LN[see] + L.LN[2]
            before = r
    for m in range(refs):
        cost += L.LT[m]
    for m in range(items):
        cost += L.LN[m + 1]
    return cost


@njit(cache=True)
def expand(P, L, root, n, full, target, count):
    """
    Writes the body of root as plain gates from number n on. L.loc[level]: gate (times 2,
    + inverted) of each signal of the body open at that level; the ports of root are set before.
    full 1: also what nobody needs. count[0]: calls of `target` that are needed (full 2: all
    calls), their signals in L.cap
    """
    loc, body, at, need = L.loc, np.zeros(DEFS + 1, np.int64), np.zeros(DEFS + 1, np.int64), np.ones(DEFS + 1, np.bool_)
    level, body[0] = 0, root
    loc[0, 0] = 0
    while True:
        d, i = body[level], at[level]
        if i == P.top[d]:  # done, back to the caller
            if d == target and (need[level] or full == 2):
                if count[0] < CAPS:
                    L.cap[count[0], :ITEM + i * OUT] = loc[level, :ITEM + i * OUT]
                count[0] += 1
            if level == 0:
                return n
            level -= 1
            c, i = body[level], at[level]
            for o in range(P.no[d]):
                r = P.O[d, o]
                loc[level, sig(i, o)] = loc[level + 1, r >> 1] ^ (r & 1) if full > 0 or L.outl[d, o] else 0
            at[level] += 1
            continue
        k = P.K[d, i]
        if k < 0:
            at[level] += 1
        elif k < 16:
            at[level] += 1
            s = sig(i, 0)
            if full == 0 and not L.used[d, s]:
                continue
            q = kind(k)
            a = loc[level, P.A[d, i, 0] >> 1] if q & 1 else 0
            b = loc[level, P.A[d, i, 1] >> 1] if q & 2 else 0
            if n >= FMAX:
                return FMAX
            L.ft[n], L.fa[n], L.fb[n] = L.FLIP[k, a & 1, b & 1], a >> 1, b >> 1
            loc[level, s] = 2 * n
            n += 1
        else:
            e, some = k - 16, False
            for o in range(P.no[e]):
                some |= L.used[d, sig(i, o)]
            if not some and full == 0:
                at[level] += 1
                continue
            for p in range(P.np[e]):
                loc[level + 1, 1 + p] = loc[level, P.A[d, i, p] >> 1] ^ (P.A[d, i, p] & 1) if full > 0 or L.used[e, 1 + p] else 0
            level += 1
            body[level], at[level], need[level] = e, 0, need[level - 1] and some
            loc[level, 0] = 0


@njit(cache=True, fastmath=True)
def evaluate(L, V, start, n, W):
    full = ~np.uint64(0)
    zero = np.uint64(0)
    for g in range(start, n):
        t = L.ft[g]
        c0 = full if t & 1 else zero
        c1 = full if (t ^ (t >> 1)) & 1 else zero
        c2 = full if (t ^ (t >> 2)) & 1 else zero
        c3 = full if (t ^ (t >> 1) ^ (t >> 2) ^ (t >> 3)) & 1 else zero
        a, b, out = V[L.fa[g]], V[L.fb[g]], V[g]
        for w in range(W):
            out[w] = c0 ^ (c1 & a[w]) ^ (c2 & b[w]) ^ (c3 & a[w] & b[w])


@njit(cache=True)
def start_main(P, L):
    n = P.np[MAIN]
    for p in range(n):
        L.loc[0, 1 + p] = 2 * (1 + p)
    return 1 + n


@njit(cache=True)
def wrong(P, L, D, V, b):
    r = L.loc[0, P.O[MAIN, b] >> 1] ^ (P.O[MAIN, b] & 1)
    inv, v, e = ~np.uint64(0) if r & 1 else np.uint64(0), V[r >> 1], 0
    for w in range(len(D.mask)):
        e += np.int64(ctpop((v[w] ^ inv ^ D.Y[b, w]) & D.mask[w]))
    return e


@njit(cache=True)
def total(P, L, D, limit=np.inf):
    """Length + loss, from nothing. inf if it is over the limit for sure"""
    live(P, L)
    z = length(P, L)
    if z + P.no[MAIN] * D.LF[0] > limit:
        return np.inf
    n = expand(P, L, MAIN, start_main(P, L), 0, -1, np.zeros(1, np.int64))
    if n >= FMAX:
        return np.inf
    evaluate(L, L.V, 1 + P.np[MAIN], n, len(D.mask))
    for b in range(P.no[MAIN]):
        z += D.LF[wrong(P, L, D, L.V, b)]
    return z


# ------------------------------------------------------------ small changes of a body

@njit(cache=True)
def gumbel(h):
    return -np.log(-np.log(np.random.random() + 1e-300)) * h


@njit(cache=True)
def redirect(P, d, s, r, but):
    """All readers of signal s in body d (except item `but`) read r instead"""
    for i in range(P.top[d]):
        k = P.K[d, i]
        if k < 0 or i == but:
            continue
        if k < 16:
            for p in range(2):
                if P.A[d, i, p] >> 1 == s:
                    P.A[d, i, p] = r & ~1
                    if r & 1:
                        t = P.K[d, i]
                        P.K[d, i] = ((t & 5) << 1) | ((t & 10) >> 1) if p == 0 else ((t & 3) << 2) | ((t & 12) >> 2)
        else:
            for p in range(P.np[k - 16]):
                if P.A[d, i, p] >> 1 == s:
                    P.A[d, i, p] = r ^ (P.A[d, i, p] & 1)
    for o in range(P.no[d]):
        if P.O[d, o] >> 1 == s:
            P.O[d, o] = r ^ (P.O[d, o] & 1)


@njit(cache=True)
def bypass(P, d, i):
    """A gate that is only a wire or a constant: its readers read the source"""
    t, r = P.K[d, i], 0
    if t == 15:
        r = 1
    elif t == 10 or t == 5:
        r = P.A[d, i, 0] | (t == 5)
    elif t == 12 or t == 3:
        r = P.A[d, i, 1] | (t == 3)
    redirect(P, d, sig(i, 0), r, i)
    P.K[d, i] = -1


@njit(cache=True)
def place(P, d, to):
    """Item i goes to slot to[i], -1: dropped (its readers read 0)"""
    n, top = P.top[d], 0
    K, A = P.K[d, :n].copy(), P.A[d, :n].copy()
    for i in range(n):
        for p in range(ARG):
            s = A[i, p] >> 1
            if s >= ITEM:
                j = (s - ITEM) // OUT
                A[i, p] = A[i, p] + 2 * OUT * (to[j] - j) if j < n and to[j] >= 0 else 0
    for o in range(P.no[d]):
        s = P.O[d, o] >> 1
        if s >= ITEM:
            j = (s - ITEM) // OUT
            P.O[d, o] = P.O[d, o] + 2 * OUT * (to[j] - j) if to[j] >= 0 else 0
    P.K[d, :n] = -1
    for i in range(n):
        if to[i] >= 0:
            P.K[d, to[i]], P.A[d, to[i]] = K[i], A[i]
            top = max(top, to[i] + 1)
    P.top[d] = top


@njit(cache=True)
def order_body(P, L, d, how, to, spare):
    """
    A valid order of the live items, without the others, into to[]. how 0: as before where
    possible, 1: random, 2: what the outputs need first comes first. False if there is a loop.
    An argument beyond the last item (copied from a place that nobody needed) is no obstacle:
    place() makes it 0
    """
    n, m = P.top[d], 0
    end = sig(n, 0)
    left = np.zeros(n, np.bool_)
    for i in range(n):
        left[i] = is_live(P, L, d, i)
        m += left[i]
    to[:] = -1
    if m > SL:
        return False
    free = max(0, min(spare, SL - m))
    want = np.zeros(n, np.bool_)
    placed, at = 0, 0
    while placed < m:
        best, score = -1, 1e18
        if how == 2:  # items that the first unmet output needs
            want[:] = False
            for o in range(P.no[d]):
                s = P.O[d, o] >> 1
                if L.outl[d, o] and ITEM <= s < end and left[(s - ITEM) // OUT]:
                    want[(s - ITEM) // OUT] = True
                    break
            for turn in range(m):
                more = False
                for i in range(n - 1, -1, -1):
                    if want[i]:
                        for p in range(2 if P.K[d, i] < 16 else P.np[P.K[d, i] - 16]):
                            s = P.A[d, i, p] >> 1
                            if ITEM <= s < end and left[(s - ITEM) // OUT] and not want[(s - ITEM) // OUT]:
                                want[(s - ITEM) // OUT] = more = True
                if not more:
                    break
        for i in range(n):
            if not left[i]:
                continue
            k, ready = P.K[d, i], True
            q = kind(k) if k < 16 else 0
            for p in range(2 if k < 16 else P.np[k - 16]):
                if (q >> p) & 1 if k < 16 else L.used[k - 16, 1 + p]:
                    s = P.A[d, i, p] >> 1
                    if ITEM <= s < end and left[(s - ITEM) // OUT]:
                        ready = False
                        break
            if ready:
                z = np.random.random() * n if how == 1 else i - (1000. if how == 2 and want[i] else 0.)
                if z < score:
                    best, score = i, z
        if best < 0:
            return False
        while free > 0 and np.random.random() < free / (free + m - placed):
            free -= 1
            at += 1
        to[best] = at
        at += 1
        placed += 1
        left[best] = False
    # a dead port may still point to a later item
    return True


@njit(cache=True)
def clean_dead(P, L, d):
    """Arguments that nobody needs must not point forward"""
    for i in range(P.top[d]):
        k = P.K[d, i]
        if k >= 0:
            for p in range(2 if k < 16 else P.np[k - 16]):
                if P.A[d, i, p] >> 1 >= sig(i, 0):
                    P.A[d, i, p] = 0


@njit(cache=True)
def random_signal(P, d, i):
    """Any signal that item i may read"""
    n = 0
    for j in range(i):
        n += P.K[d, j] >= 0
    u = np.random.randint(1 + P.np[d] + n)
    if u <= P.np[d]:
        return u
    u -= P.np[d] + 1
    for j in range(i):
        if P.K[d, j] >= 0:
            if u == 0:
                return sig(j, 0 if P.K[d, j] < 16 else np.random.randint(P.no[P.K[d, j] - 16]))
            u -= 1
    return 0


@njit(cache=True)
def some_definition(P, d):
    """One that body d may call, -1: none"""
    n = 0
    for e in range(d):
        n += P.no[e] > 0
    u = np.random.randint(n) if n else -1
    for e in range(d):
        if P.no[e] > 0:
            if u == 0:
                return e
            u -= 1
    return -1


@njit(cache=True)
def redraw(P, L, d, calls):
    """New random content for everything that is not needed; needs live()"""
    top = P.top[d]
    for i in range(top):
        if is_live(P, L, d, i):
            k = P.K[d, i]
            for p in range(2 if k < 16 else P.np[k - 16]):
                if (k < 16 and not (kind(k) >> p) & 1) or (k >= 16 and not L.used[k - 16, 1 + p]):
                    P.A[d, i, p] = 2 * random_signal(P, d, i)
            continue
        e = -1
        if calls and np.random.random() < .3:
            e = some_definition(P, d)
        P.K[d, i] = 16 + e if e >= 0 else 6 if np.random.random() < .3 else np.random.randint(1, 15)
        for p in range(2 if e < 0 else P.np[e]):
            P.A[d, i, p] = 2 * random_signal(P, d, i) + (e >= 0 and np.random.random() < .2)
    for o in range(P.no[d]):
        if not L.outl[d, o]:
            P.O[d, o] = 2 * random_signal(P, d, top) + (np.random.random() < .2)


@njit(cache=True)
def layout(P, L, D, d, how, spare, calls, now, h):
    """New order of a body and new random trial structure"""
    live(P, L)
    K, A, O, top = P.K[d].copy(), P.A[d].copy(), P.O[d].copy(), P.top[d]
    to = np.empty(SL, np.int64)
    if not order_body(P, L, d, how, to, spare):
        return now
    place(P, d, to)
    clean_dead(P, L, d)
    P.top[d] = min(SL, max(P.top[d], 1) + (1 if spare else 0))
    new = total(P, L, D)
    if new > now + 1e-9 and new - gumbel(h) > now - gumbel(h):
        P.K[d], P.A[d], P.O[d], P.top[d] = K, A, O, top
        new = total(P, L, D)
    if spare:
        redraw(P, L, d, calls)
    return new


@njit(cache=True)
def open_slot(P, L, d, j):
    """
    Frees the slot just before item j (j = top: the end). Returns the slot, -1 if full.
    Everything that is not needed may be thrown away; needs live()
    """
    top = P.top[d]
    if j == top and top < SL:
        P.top[d] += 1
        P.K[d, top] = -1
        return top
    best = -1
    for f in range(j - 1, -1, -1):
        if not is_live(P, L, d, f):
            best = f
            break
    to = np.arange(SL)
    if best >= 0:
        to[best] = -1
        to[best + 1:j] -= 1
        place(P, d, to)
        P.top[d] = max(P.top[d], j)
        return j - 1
    for f in range(j, SL):
        if f >= top or not is_live(P, L, d, f):
            if f < SL:
                to[f] = -1
                to[j:f] += 1
                if f >= top:
                    P.top[d] = f + 1
                    P.K[d, f] = -1
                place(P, d, to)
                return j
    return -1


@njit(cache=True)
def instances(P, L, d):
    """How often d is called in all; needs live()"""
    n = np.zeros(DEFS, np.int64)
    n[MAIN] = 1
    for c in range(MAIN, d, -1):
        if n[c]:
            for i in range(P.top[c]):
                if P.K[c, i] >= 16 and is_live(P, L, c, i):
                    n[P.K[c, i] - 16] += n[c]
    return n[d]


# ------------------------------------------------------------ the gate move

@njit(cache=True)
def candidates(P, d, i, refs):
    n = 1
    refs[0] = 0
    for p in range(P.np[d]):
        refs[n] = 2 * (1 + p)
        n += 1
    for j in range(i):
        k = P.K[d, j]
        if k >= 0:
            for o in range(1 if k < 16 else P.no[k - 16]):
                refs[n] = 2 * sig(j, o)
                n += 1
    return n


@njit(cache=True)
def cone_price(P, L, d, i, refs, n, wire, price):
    """About what it costs to start reading each signal, if gate i did not exist; needs live() without it"""
    for m in range(n):
        s = refs[m] >> 1
        price[s] = wire
        if s >= ITEM and not L.used[d, s]:
            j = (s - ITEM) // OUT
            k = P.K[d, j]
            if is_live(P, L, d, j):
                price[s] += 2 * wire
            else:
                price[s] += 2.5
                for p in range(2 if k < 16 else P.np[k - 16]):
                    if (kind(k) >> p) & 1 if k < 16 else L.used[k - 16, 1 + p]:
                        price[s] += price[P.A[d, j, p] >> 1]
                if k >= 16 and not L.outl[k - 16].any():
                    price[s] += 60.


TOP = 24


@njit(cache=True)
def scan_gate(P, L, D, d, i, h, dump):
    """
    All pairs of wires with all tables for gate i of body d. Returns (score, total, a, b, table,
    bypassed): the best of exact total - noise. The program is left as it was.
    dump: the exact loss of every candidate (first wire, second wire, table) for the check
    """
    W = len(D.mask)
    k0, a0, b0, top = P.K[d, i], P.A[d, i, 0], P.A[d, i, 1], P.top[d]
    K, A, O = P.K[d].copy(), P.A[d].copy(), P.O[d].copy()
    refs, price = np.empty(SIG, np.int64), np.zeros(SIG)
    n = candidates(P, d, i, refs)
    live(P, L)
    R = instances(P, L, d)
    if R == 0:
        return np.inf, np.inf, a0, b0, k0, 0
    if d < MAIN and R == 1:
        # a new wire to a port that nobody reads yet can bring in more calls of d
        L.used[d, 1:1 + P.np[d]] = True
        spread(P, L, MAIN)
        R = instances(P, L, d)
    P.K[d, i] = 0
    live(P, L)
    base = length(P, L)
    wire = L.LN[n] + 1.
    cone_price(P, L, d, i, refs, n, wire, price)
    P.K[d, i] = k0
    best = (np.inf, np.inf, a0, b0, k0, 0)
    score, ca, cb, ct, cl = np.full(TOP, np.inf), np.zeros(TOP, np.int64), np.zeros(TOP, np.int64), np.zeros(TOP, np.int64), np.zeros(TOP)
    noise = np.zeros(TOP)
    J = P.no[MAIN]
    if R == 1:
        count = np.zeros(1, np.int64)
        m = expand(P, L, MAIN, start_main(P, L), 1, d, count)
        if m >= FMAX:
            return best
        V, V2, U = L.V, L.V2, L.U
        evaluate(L, V, 1 + P.np[MAIN], m, W)
        g = L.cap[0, sig(i, 0)] >> 1
        for s in range(n):
            r = L.cap[0, refs[s] >> 1]
            U[s] = ~V[r >> 1] if r & 1 else V[r >> 1]
        more, less, touched = np.zeros((J, W), np.uint64), np.zeros((J, W), np.uint64), np.zeros(J, np.int64)
        nt, const = 0, 0.
        V2[:g] = V[:g]
        V2[g] = 0
        evaluate(L, V2, g + 1, m, W)
        zero = np.zeros(J, np.int64)
        for b in range(J):
            r = L.loc[0, P.O[MAIN, b] >> 1] ^ (P.O[MAIN, b] & 1)
            inv = ~np.uint64(0) if r & 1 else np.uint64(0)
            zero[b] = wrong(P, L, D, V2, b)
            for w in range(W):
                more[b, w] = (V2[r >> 1, w] ^ inv ^ D.Y[b, w]) & D.mask[w]
        V2[g] = ~np.uint64(0)
        evaluate(L, V2, g + 1, m, W)
        for b in range(J):
            r = L.loc[0, P.O[MAIN, b] >> 1] ^ (P.O[MAIN, b] & 1)
            inv, some = ~np.uint64(0) if r & 1 else np.uint64(0), False
            for w in range(W):
                x0, x1 = more[b, w], (V2[r >> 1, w] ^ inv ^ D.Y[b, w]) & D.mask[w]
                less[b, w], more[b, w] = x0 & ~x1, x1 & ~x0  # mistakes that a 1 removes, and makes
                some |= x0 != x1
            if some:
                touched[nt] = b
                nt += 1
            else:
                const += D.LF[zero[b]]
        one, all1 = np.zeros((nt, n), np.int64), np.zeros(nt, np.int64)
        for x in range(nt):
            b = touched[x]
            for w in range(W):
                all1[x] += np.int64(ctpop(more[b, w])) - np.int64(ctpop(less[b, w]))
            for s in range(n):
                u, z = U[s], 0
                for w in range(W):
                    z += np.int64(ctpop(more[b, w] & u[w])) - np.int64(ctpop(less[b, w] & u[w]))
                one[x, s] = z
        q = np.zeros((nt, 4), np.int64)
        worst = np.inf
        for s in range(n):
            for v in range(s):
                for x in range(nt):
                    b, z = touched[x], 0
                    us, uv, mb, lb = U[s], U[v], more[b], less[b]
                    if v > 0:
                        for w in range(W):
                            y = us[w] & uv[w]
                            z += np.int64(ctpop(mb[w] & y)) - np.int64(ctpop(lb[w] & y))
                    # bits of the table: v + 2 s
                    q[x, 3], q[x, 1], q[x, 2] = z, one[x, v] - z, one[x, s] - z
                    q[x, 0] = all1[x] - one[x, v] - one[x, s] + z
                shift = gumbel(h) if h > 0 else 0.
                for t in range(16):
                    z = kind(t)
                    if v == 0:
                        if (z & 1) or (z == 0 and s > 1):
                            continue
                    elif z < 3:
                        continue
                    loss = const
                    for x in range(nt):
                        e = zero[touched[x]]
                        for c in range(4):
                            if (t >> c) & 1:
                                e += q[x, c]
                        loss += D.LF[e]
                    if len(dump):
                        dump[v, s, t] = loss
                    near = loss + base - shift + (price[refs[s] >> 1] if z & 2 else 0.) + (price[refs[v] >> 1] if z & 1 else 0.) - (4. if z < 3 else 0.)
                    if near < worst:
                        c = np.argmax(score)
                        score[c], ca[c], cb[c], ct[c], cl[c], noise[c] = near, refs[v], refs[s], t, loss, shift
                        worst = score.max()
    else:
        # In all calls at once: only the plain gates that stand for this one are changed
        count = np.zeros(1, np.int64)
        m = expand(P, L, MAIN, start_main(P, L), 2, d, count)
        if m >= FMAX or count[0] > CAPS:
            return best
        V, R = L.V, count[0]
        evaluate(L, V, 1 + P.np[MAIN], m, W)
        g = np.empty(R, np.int64)
        for c in range(R):
            g[c] = L.cap[c, sig(i, 0)] >> 1
        pairs = n * (n - 1) // 2 * 10 <= 4000
        fixed = b0 if np.random.randint(2) else a0
        worst = np.inf
        for s in range(n):
            for v in range(s):
                if not pairs and refs[s] != fixed and refs[v] != fixed and v > 0:
                    continue
                shift = gumbel(h) if h > 0 else 0.
                for t in range(16):
                    z = kind(t)
                    if v == 0:
                        if (z & 1) or (z == 0 and s > 1):
                            continue
                    elif z < 3:
                        continue
                    for c in range(R):
                        x, y = L.cap[c, refs[v] >> 1], L.cap[c, refs[s] >> 1]
                        L.ft[g[c]], L.fa[g[c]], L.fb[g[c]] = L.FLIP[t, x & 1, y & 1], x >> 1, y >> 1
                    evaluate(L, V, g[0], m, W)
                    loss = 0.
                    for b in range(J):
                        loss += D.LF[wrong(P, L, D, V, b)]
                    if len(dump):
                        dump[v, s, t] = loss
                    near = loss + base - shift + (price[refs[s] >> 1] if z & 2 else 0.) + (price[refs[v] >> 1] if z & 1 else 0.) - (4. if z < 3 else 0.)
                    if near < worst:
                        c = np.argmax(score)
                        score[c], ca[c], cb[c], ct[c], cl[c], noise[c] = near, refs[v], refs[s], t, loss, shift
                        worst = score.max()
    # the exact total decides between the best ones
    for c in range(TOP):
        if score[c] == np.inf:
            continue
        P.K[d, i], P.A[d, i, 0], P.A[d, i, 1] = ct[c], ca[c], cb[c]
        live(P, L)
        z = cl[c] + length(P, L)
        if z - noise[c] < best[0]:
            best = (z - noise[c], z, ca[c], cb[c], ct[c], 0)
        if kind(ct[c]) < 3:
            bypass(P, d, i)
            live(P, L)
            z = cl[c] + length(P, L)
            if z - noise[c] < best[0]:
                best = (z - noise[c], z, ca[c], cb[c], ct[c], 1)
            P.K[d], P.A[d], P.O[d] = K, A, O
    P.K[d], P.A[d], P.O[d], P.top[d] = K, A, O, top
    return best


@njit(cache=True)
def set_gate(P, d, i, best):
    P.A[d, i, 0], P.A[d, i, 1], P.K[d, i] = best[2], best[3], best[4]
    if best[5]:
        bypass(P, d, i)





@njit(cache=True)
def move_gate(P, L, D, d, i, h, now, dump):
    best = scan_gate(P, L, D, d, i, h, dump)
    if best[0] < now - (gumbel(h) if h > 0 else 1e-9):
        set_gate(P, d, i, best)
        return best[1]
    return now


@njit(cache=True)
def move_insert(P, L, D, d, j, p, h, now, dump):
    """A new gate on argument p of item j (j < 0: output p)"""
    live(P, L)
    top = P.top[d]
    K, A, O = P.K[d].copy(), P.A[d].copy(), P.O[d].copy()
    f = open_slot(P, L, d, j if j >= 0 else top)
    if f < 0:
        P.K[d], P.A[d], P.O[d], P.top[d] = K, A, O, top
        return now
    if j >= 0 and f == j:
        j += 1
    r = P.A[d, j, p] if j >= 0 else P.O[d, p]
    P.K[d, f], P.A[d, f, 0], P.A[d, f, 1] = 10, r & ~1, 0
    if j >= 0:
        P.A[d, j, p] = 2 * sig(f, 0) | (r & 1)
    else:
        P.O[d, p] = 2 * sig(f, 0) | (r & 1)
    best = scan_gate(P, L, D, d, f, h, dump)
    if best[0] < now - (gumbel(h) if h > 0 else 1e-9):
        set_gate(P, d, f, best)
        return best[1]
    P.K[d], P.A[d], P.O[d], P.top[d] = K, A, O, top
    return now


@njit(cache=True)
def move_correct(P, L, D, d, j, p, op, h, now, dump):
    """
    Two new gates on argument p of item j (j < 0: output p): what was read before is combined by
    table `op` with a new gate, for which all wires and tables are tried. With op = 6 the new
    gate says where the old signal has to be corrected
    """
    live(P, L)
    top = P.top[d]
    K, A, O = P.K[d].copy(), P.A[d].copy(), P.O[d].copy()
    for turn in range(2):
        f = open_slot(P, L, d, j if j >= 0 else P.top[d])
        if f < 0:
            P.K[d], P.A[d], P.O[d], P.top[d] = K, A, O, top
            return now
        if j >= 0 and f == j:
            j += 1
        r = P.A[d, j, p] if j >= 0 else P.O[d, p]
        P.K[d, f], P.A[d, f, 0], P.A[d, f, 1] = 10, r & ~1, 0
        if j >= 0:
            P.A[d, j, p] = 2 * sig(f, 0) | (r & 1)
        else:
            P.O[d, p] = 2 * sig(f, 0) | (r & 1)
        live(P, L)
    # now: old signal -> first wire -> second wire -> reader. The second becomes the combination
    c = ((P.A[d, j, p] if j >= 0 else P.O[d, p]) >> 1) - ITEM
    c //= OUT
    g = ((P.A[d, c, 0] >> 1) - ITEM) // OUT
    P.K[d, c], P.A[d, c, 1] = op, P.A[d, g, 0]
    P.K[d, g], P.A[d, g, 0] = 0, 0
    best = scan_gate(P, L, D, d, g, h, dump)
    if best[0] < now - (gumbel(h) if h > 0 else 1e-9):
        set_gate(P, d, g, best)
        return best[1]
    P.K[d], P.A[d], P.O[d], P.top[d] = K, A, O, top
    return now


@njit(cache=True)
def move_ref(P, L, D, d, j, p, h, now):
    """Argument p of item j (j < 0: output p) reads any other signal, or its inverse"""
    refs = np.empty(SIG, np.int64)
    n = candidates(P, d, j if j >= 0 else P.top[d], refs)
    old = P.A[d, j, p] if j >= 0 else P.O[d, p]
    best, br, value = now - (gumbel(h) if h > 0 else 1e-9), old, now
    signs = 1 if j >= 0 and P.K[d, j] < 16 else 2
    for m in range(n):
        for inv in range(signs):
            r = refs[m] | inv
            if r == old:
                continue
            if j >= 0:
                P.A[d, j, p] = r
            else:
                P.O[d, p] = r
            shift = gumbel(h) if h > 0 else 0.
            z = total(P, L, D, best + shift)
            if z - shift < best:
                best, br, value = z - shift, r, z
    if j >= 0:
        P.A[d, j, p] = br
    else:
        P.O[d, p] = br
    return value


@njit(cache=True)
def move_replace(P, L, D, d, i, o, h, now):
    """All readers of an output of a call read another signal"""
    refs = np.empty(SIG, np.int64)
    n = candidates(P, d, i, refs)
    K, A, O = P.K[d].copy(), P.A[d].copy(), P.O[d].copy()
    best, br, value = now - (gumbel(h) if h > 0 else 1e-9), -1, now
    for m in range(n):
        for inv in range(2):
            redirect(P, d, sig(i, o), refs[m] | inv, -1)
            shift = gumbel(h) if h > 0 else 0.
            z = total(P, L, D, best + shift)
            if z - shift < best:
                best, br, value = z - shift, refs[m] | inv, z
            P.K[d], P.A[d], P.O[d] = K, A, O
    if br >= 0:
        redirect(P, d, sig(i, o), br, -1)
    return value


# ------------------------------------------------------------ runs of signals and new calls

@njit(cache=True)
def buses(P, L, d, size, B):
    """
    Runs of `size` signals that belong together: neighbouring ports, the same output of items
    with the same name, outputs of one item, parts of lists of arguments or outputs.
    Needs live() and length() (for the next item of a name)
    """
    n, most = 0, len(B)
    if size == 1:
        for p in range(P.np[d] + 1):
            B[n, 0] = 2 * p
            n += 1
        for i in range(P.top[d]):
            k = P.K[d, i]
            if k >= 0:
                for o in range(1 if k < 16 else P.no[k - 16]):
                    if L.used[d, sig(i, o)] and n < most:
                        B[n, 0] = 2 * sig(i, o)
                        n += 1
        return n
    for p in range(P.np[d] - size + 1):
        for x in range(size):
            B[n, x] = 2 * (1 + p + x)
        n += 1
    for i in range(P.top[d]):
        k = P.K[d, i]
        if not is_live(P, L, d, i):
            continue
        no = 1 if k < 16 else P.no[k - 16]
        for o in range(no):
            if n >= most:
                return n
            j, good = i, True
            for x in range(size):
                if j < 0 or not L.used[d, sig(j, o)]:
                    good = False
                    break
                B[n, x] = 2 * sig(j, o)
                j = L.nxt[j]
            n += good
        for o in range(no - size + 1):
            if n >= most:
                return n
            good = True
            for x in range(size):
                good &= L.used[d, sig(i, o + x)]
                B[n, x] = 2 * sig(i, o + x)
            n += good
        if k >= 16:
            for p in range(P.np[k - 16] - size + 1):
                if n >= most:
                    return n
                for x in range(size):
                    B[n, x] = P.A[d, i, p + x]
                n += 1
    for p in range(P.no[d] - size + 1):
        if n >= most:
            return n
        for x in range(size):
            B[n, x] = P.O[d, p + x]
        n += 1
    # the same run only once
    m = 0
    for a in range(n):
        new = True
        for b in range(m):
            same = True
            for x in range(size):
                same &= B[a, x] == B[b, x]
            if same:
                new = False
                break
        if new:
            B[m, :size] = B[a, :size]
            m += 1
    return m


@njit(cache=True)
def move_run(P, L, D, d, i, p, size, h, now):
    """Arguments p .. p + size - 1 of a call become another run of signals"""
    live(P, L)
    length(P, L)
    B = np.zeros((RUNS, ARG), np.int64)
    n = buses(P, L, d, size, B)
    old = P.A[d, i].copy()
    best, bm, value = now - (gumbel(h) if h > 0 else 1e-9), -1, now
    for m in range(n):
        good = True
        for x in range(size):
            good &= B[m, x] >> 1 < sig(i, 0)
        if not good:
            continue
        P.A[d, i, p:p + size] = B[m, :size]
        shift = gumbel(h) if h > 0 else 0.
        z = total(P, L, D, best + shift)
        if z - shift < best:
            best, bm, value = z - shift, m, z
    P.A[d, i] = old
    if bm >= 0:
        P.A[d, i, p:p + size] = B[bm, :size]
    return value


@njit(cache=True)
def add_call(P, L, d, e, args, how, target):
    """
    A new call in body d. how 0: signal target[o] is replaced by output o for all readers (-1: no);
    1: outputs target[o] of the body are replaced (-1: no). Reorders; False if that gives a loop
    """
    f = -1
    for i in range(P.top[d]):
        if P.K[d, i] < 0 or not is_live(P, L, d, i):
            f = i
            break
    if f < 0:
        if P.top[d] == SL:
            return False
        f = P.top[d]
        P.top[d] += 1
    else:
        for o in range(OUT):
            redirect(P, d, sig(f, o), 0, -1)
    P.K[d, f] = 16 + e
    P.A[d, f, :P.np[e]] = args[:P.np[e]]
    for o in range(P.no[e]):
        if target[o] >= 0:
            if how == 0:
                redirect(P, d, target[o] >> 1, (2 * sig(f, o)) | (target[o] & 1), f)
            else:
                P.O[d, target[o]] = 2 * sig(f, o)
    live(P, L)
    to = np.empty(SL, np.int64)
    if not order_body(P, L, d, 0, to, 4):
        return False
    place(P, d, to)
    clean_dead(P, L, d)
    return True


@njit(cache=True)
def values_in(P, L, D, d):
    """
    The signals of d that are needed, and their values in all its calls, one after the other.
    Needs live(). Returns signals, how many, their numbers, values
    """
    W, count = len(D.mask), np.zeros(1, np.int64)
    refs, at, n = np.zeros(SIG, np.int64), np.zeros(SIG, np.int64), 0
    m = expand(P, L, MAIN, start_main(P, L), 0, d, count)
    if m >= FMAX:
        return refs, 0, at, np.zeros((0, 0), np.uint64)
    evaluate(L, L.V, 1 + P.np[MAIN], m, W)
    R = min(count[0], CAPS)
    for p in range(P.np[d] + 1):
        refs[n] = p
        n += 1
    for i in range(P.top[d]):
        k = P.K[d, i]
        if k >= 0:
            for o in range(1 if k < 16 else P.no[k - 16]):
                if L.used[d, sig(i, o)]:
                    refs[n] = sig(i, o)
                    n += 1
    S = np.zeros((n, W * R), np.uint64)
    for x in range(n):
        at[refs[x]] = x
        for r in range(R):
            ref = L.cap[r, refs[x]] if refs[x] else 0
            inv = ~np.uint64(0) if ref & 1 else np.uint64(0)
            for w in range(W):
                S[x, r * W + w] = (L.V[ref >> 1, w] ^ inv) & D.mask[w]
    return refs, n, at, S


@njit(cache=True)
def move_fit(P, L, D, d, e, h, now, tries):
    """
    Definition e computes what other gates of body d compute in another way. For a signal and a
    cut of its cone with as many signals as e has ports: all orders and signs of the cut as
    arguments. If an output of e always equals the signal, the call replaces it (and whatever
    else its outputs equal). `tries` signals are drawn
    """
    ports, args, target = np.zeros(ARG, np.int64), np.zeros(ARG, np.int64), np.full(OUT, -1)
    fresh_values = True
    for turn in range(tries):
        if fresh_values:
            live(P, L)
            if not L.outl[d].any():
                return now
            refs, n, at, S = values_in(P, L, D, d)
            if n == 0:
                return now
            WR, W = S.shape[1], len(D.mask)
            if not L.outl[e].any():
                L.outl[e, :P.no[e]] = True
                spread(P, L, e)
            np_ = 0
            for p in range(P.np[e]):
                if L.used[e, 1 + p]:
                    ports[np_] = p
                    np_ += 1
            if np_ < 2 or np_ > 6:
                return now
            for p in range(P.np[e]):
                L.loc[0, 1 + p] = 2 * (1 + p) if L.used[e, 1 + p] else 0
            m = expand(P, L, e, 1 + P.np[e], 0, -1, np.zeros(1, np.int64))
            if m >= FMAX:
                return now
            outref = np.zeros(OUT, np.int64)
            for o in range(P.no[e]):
                outref[o] = L.loc[0, P.O[e, o] >> 1] ^ (P.O[e, o] & 1) if L.outl[e, o] else -1
            Z, Z1 = np.zeros((m, WR), np.uint64), np.zeros((m, 1), np.uint64)
            first = 1 + P.np[d]
            fresh_values = False
        if n <= first:
            return now
        v = refs[np.random.randint(first, n)]
        if P.K[d, (v - ITEM) // OUT] == 16 + e:
            continue
        # a random cut
        inside = np.zeros(P.top[d], np.bool_)
        inside[(v - ITEM) // OUT] = True
        ext, ne = np.zeros(64, np.int64), 0
        good = False
        for step in range(25):
            ne = 0
            for i in range(P.top[d]):
                if inside[i]:
                    k = P.K[d, i]
                    for p in range(2 if k < 16 else P.np[k - 16]):
                        if (kind(k) >> p) & 1 if k < 16 else L.used[k - 16, 1 + p]:
                            s = P.A[d, i, p] >> 1
                            if s == 0 or (s >= ITEM and inside[(s - ITEM) // OUT]):
                                continue
                            known = False
                            for x in range(ne):
                                known |= ext[x] == s
                            if not known and ne < 64:
                                ext[ne] = s
                                ne += 1
            if ne == np_ and np.random.random() < .7:
                good = True
                break
            grow, seen = -1, 0
            for x in range(ne):
                if ext[x] >= ITEM:
                    seen += 1
                    if np.random.randint(seen) == 0:
                        grow = (ext[x] - ITEM) // OUT
            if grow < 0:
                good = ne == np_
                break
            inside[grow] = True
        if not good:
            continue
        want, mask1 = S[at[v], 0], D.mask[0]
        perm, c = np.arange(np_), np.zeros(np_, np.int64)
        i, hit = 0, False
        while True:  # all orders (Heap's method), all signs
            for signs in range(1 << np_):
                for x in range(np_):
                    y = S[at[ext[perm[x]]], 0]
                    Z1[1 + ports[x], 0] = ~y if (signs >> x) & 1 else y
                evaluate(L, Z1, 1 + P.np[e], m, 1)
                for o in range(P.no[e]):
                    if outref[o] >= 0:
                        y = (Z1[outref[o] >> 1, 0] ^ want) & mask1
                        if y == 0 or y == mask1:
                            hit = True
                if hit:
                    # the same on all examples, for all outputs
                    for x in range(np_):
                        args[ports[x]] = 2 * ext[perm[x]] | ((signs >> x) & 1)
                        for w in range(WR):
                            y = S[at[ext[perm[x]]], w]
                            Z[1 + ports[x], w] = ~y if (signs >> x) & 1 else y
                    evaluate(L, Z, 1 + P.np[e], m, WR)
                    target[:], hit = -1, False
                    for o in range(P.no[e]):
                        if outref[o] < 0:
                            continue
                        z = Z[outref[o] >> 1]
                        for q in range(first, n):
                            mine = P.K[d, (refs[q] - ITEM) // OUT] == 16 + e
                            for x in range(np_):
                                mine |= args[ports[x]] >> 1 == refs[q]
                            if mine:
                                continue
                            eq = ne_ = True
                            for w in range(WR):
                                y = (z[w] ^ S[q, w]) & D.mask[w % W]
                                eq &= y == 0
                                ne_ &= y == D.mask[w % W]
                                if not (eq or ne_):
                                    break
                            if eq or ne_:
                                target[o] = 2 * refs[q] + (eq != ((outref[o] & 1) == 0))
                                hit |= refs[q] == v
                                if refs[q] == v:
                                    break
                    if hit:
                        break
            if hit:
                break
            while i < np_ and c[i] >= i:
                c[i] = 0
                i += 1
            if i == np_:
                break
            x = 0 if i % 2 == 0 else c[i]
            perm[x], perm[i] = perm[i], perm[x]
            c[i] += 1
            i = 0
        if not hit:
            continue
        top = P.top[d]
        K, A, O = P.K[d].copy(), P.A[d].copy(), P.O[d].copy()
        live(P, L)
        if add_call(P, L, d, e, args, 0, target):
            z = total(P, L, D)
            if z - gumbel(h) < now - gumbel(h) - 1e-9 * (h == 0):
                now = z
                fresh_values = True
                continue
        P.K[d], P.A[d], P.O[d], P.top[d] = K, A, O, top
        fresh_values = True
    return now


@njit(cache=True)
def move_call(P, L, D, d, e, cuts, h, now, tries):
    """
    A new call of definition e in body d. Its needed ports are cut into runs at the bits of
    `cuts`; all choices of a run of signals for each (or `tries` drawn ones).
    Semantic: outputs that equal a signal (or its inverse) in all calls of d replace it.
    Stage: the outputs replace a run of outputs of d, or a run that others read.
    """
    W = len(D.mask)
    live(P, L)
    length(P, L)
    if not L.outl[d].any():
        return now
    fresh = not L.outl[e].any()
    if fresh:
        L.outl[e, :P.no[e]] = True
        spread(P, L, e)
    ports, np_ = np.zeros(ARG, np.int64), 0
    for p in range(P.np[e]):
        if L.used[e, 1 + p]:
            ports[np_] = p
            np_ += 1
    outs, no = np.zeros(OUT, np.int64), 0
    for o in range(P.no[e]):
        if L.outl[e, o]:
            outs[no] = o
            no += 1
    if np_ == 0:
        return now
    sizes, ns = np.zeros(ARG, np.int64), 1
    sizes[0] = 1
    for p in range(1, np_):
        if (cuts >> p) & 1:
            ns += 1
        sizes[ns - 1] += 1
    B, nb = np.zeros((ns, RUNS, ARG), np.int64), np.zeros(ns, np.int64)
    choices = 1.
    for x in range(ns):
        nb[x] = buses(P, L, d, sizes[x], B[x])
        choices *= nb[x]
        if np.random.random() < .15:
            B[x, :nb[x]] ^= 1
    if choices == 0:
        return now
    top = P.top[d]
    K, A, O = P.K[d].copy(), P.A[d].copy(), P.O[d].copy()
    best, value = now - (gumbel(h) if h > 0 else 1e-9), now
    bargs, btarget, bhow = np.zeros(ARG, np.int64), np.full(OUT, -1), -1
    args, target = np.zeros(ARG, np.int64), np.full(OUT, -1)

    refs, n, at, S = values_in(P, L, D, d)
    if n == 0:
        return now
    WR = S.shape[1]
    H, size = np.full(4096, -1), 4095
    for x in range(n):
        s = refs[x]
        code = np.uint64(0)
        neg = S[x, 0] & np.uint64(1)
        for w in range(WR):
            y = S[x, w] ^ D.mask[w % W] if neg else S[x, w]
            code = (code ^ y) * np.uint64(0x9E3779B97F4A7C15)
            code ^= code >> np.uint64(29)
        if s >= ITEM:
            j = np.int64(code & np.uint64(size))
            while H[j] >= 0:
                j = (j + 1) & size
            H[j] = x

    # The definition as plain gates
    for p in range(P.np[e]):
        L.loc[0, 1 + p] = 2 * (1 + p) if L.used[e, 1 + p] else 0
    m = expand(P, L, e, 1 + P.np[e], 0, -1, np.zeros(1, np.int64))
    if m >= FMAX:
        return now
    outref = np.zeros(OUT, np.int64)
    for y in range(no):
        outref[y] = L.loc[0, P.O[e, outs[y]] >> 1] ^ (P.O[e, outs[y]] & 1)
    Z, full = np.zeros((m, WR), np.uint64), np.zeros(WR, np.uint64)
    for w in range(WR):
        full[w] = D.mask[w % W]
    pick = np.zeros(ns, np.int64)
    every = choices <= tries
    keep = 40
    score, cargs, ctarget = np.zeros(keep), np.zeros((keep, ARG), np.int64), np.full((keep, OUT), -1)
    turn = 0
    stage = no >= 2
    while turn < (choices if every else tries):
        if every:
            y = turn
            for x in range(ns):
                pick[x] = y % nb[x]
                y //= nb[x]
        else:
            for x in range(ns):
                pick[x] = np.random.randint(nb[x])
        turn += 1
        q = 0
        for x in range(ns):
            for y in range(sizes[x]):
                r = B[x, pick[x], y]
                args[ports[q]] = r
                a = S[at[r >> 1]]
                z = Z[1 + ports[q]]
                if r & 1:
                    for w in range(WR):
                        z[w] = a[w] ^ full[w]
                else:
                    z[:] = a
                q += 1
        evaluate(L, Z, 1 + P.np[e], m, WR)
        hits = 0.
        target[:] = -1
        for y in range(no):
            v, inv = Z[outref[y] >> 1], ~np.uint64(0) if outref[y] & 1 else np.uint64(0)
            code = np.uint64(0)
            neg = (v[0] ^ inv) & np.uint64(1)
            if neg:
                inv = ~inv
            for w in range(WR):
                code = (code ^ ((v[w] ^ inv) & full[w])) * np.uint64(0x9E3779B97F4A7C15)
                code ^= code >> np.uint64(29)
            j = np.int64(code & np.uint64(size))
            while H[j] >= 0:
                x = H[j]
                same = True
                flip = (S[x, 0] & np.uint64(1)) != np.uint64(0)
                for w in range(WR):
                    if ((v[w] ^ inv) & full[w]) != (S[x, w] ^ full[w] if flip else S[x, w]):
                        same = False
                        break
                if same:
                    s = refs[x]
                    known = P.K[d, (s - ITEM) // OUT] == 16 + e
                    mine = False
                    for p in range(np_):
                        mine |= args[ports[p]] >> 1 == s
                    if not mine:
                        target[outs[y]] = 2 * s + (flip != (neg != np.uint64(0)))
                        hits += .1 if known else 1.
                        break
                j = (j + 1) & size
        if hits >= .5:
            c = np.argmin(score)
            hits += np.random.random() * .5
            if hits > score[c]:
                score[c], cargs[c], ctarget[c] = hits, args, target
    for c in range(keep):
        if score[c] == 0:
            continue
        live(P, L)
        if add_call(P, L, d, e, cargs[c], 0, ctarget[c]):
            shift = gumbel(h) if h > 0 else 0.
            z = total(P, L, D)
            if z - shift < best:
                best, value, bhow = z - shift, z, 0
                bargs[:], btarget[:] = cargs[c], ctarget[c]
        P.K[d], P.A[d], P.O[d], P.top[d] = K, A, O, top
    if stage:
        live(P, L)
        length(P, L)
        T = np.zeros((RUNS, ARG), np.int64)
        nt = buses(P, L, d, no, T)
        after_ = P.no[d] - no + 1 if P.no[d] >= no else 0
        turns = min(choices * (nt + after_), tries / 20 + 100)
        for turn in range(int(turns)):
            every = choices * (nt + after_) <= turns
            y = turn
            q = 0
            for x in range(ns):
                u = y % nb[x] if every else np.random.randint(nb[x])
                y //= nb[x]
                for v in range(sizes[x]):
                    args[ports[q]] = B[x, u, v]
                    q += 1
            u = y if every else np.random.randint(nt + after_)
            target[:] = -1
            good = True
            for y in range(no):
                if u < nt:
                    target[outs[y]] = T[u, y]
                    good &= T[u, y] > 1
                else:
                    target[outs[y]] = u - nt + y
            if not good:
                continue
            live(P, L)
            if add_call(P, L, d, e, args, 0 if u < nt else 1, target):
                shift = gumbel(h) if h > 0 else 0.
                z = total(P, L, D, best + shift)
                if z - shift < best:
                    best, value, bhow = z - shift, z, 0 if u < nt else 1
                    bargs[:], btarget[:] = args, target
            P.K[d], P.A[d], P.O[d], P.top[d] = K, A, O, top
    if bhow >= 0:
        live(P, L)
        add_call(P, L, d, e, bargs, bhow, btarget)
        return total(P, L, D)
    return value


@njit(cache=True)
def seed_random(s):
    np.random.seed(s)


@njit(cache=True)
def sweep(P, L, D, h, now, defs, nested, calls, log, spare=15):
    """One round of the small moves. defs: definitions exist, nested: they may call each other"""
    NONE, OPS = np.zeros((0, 0, 0)), np.array([8, 14, 1, 7, 2, 4, 11, 13])
    for d in np.random.permutation(DEFS):
        if P.lib[d]:
            continue
        live(P, L)
        if not L.outl[d].any():
            continue
        ok = defs and (d == MAIN or nested)
        now = layout(P, L, D, d, np.random.randint(3), spare if d == MAIN else 5, ok, now, h)
        for i in np.random.permutation(P.top[d]):
            live(P, L)
            if i >= P.top[d] or not is_live(P, L, d, i):
                continue
            k = P.K[d, i]
            if k < 16:
                new = move_gate(P, L, D, d, i, h, now, NONE)
                log[0] += abs(new - now) > 1e-9
                now = new
            else:
                e = k - 16
                p = np.random.randint(max(1, P.np[e]))
                if P.np[e] and L.used[e, 1 + p]:
                    new = move_ref(P, L, D, d, i, p, h, now)
                    log[1] += abs(new - now) > 1e-9
                    now = new
                live(P, L)
                o = np.random.randint(P.no[e])
                if L.used[d, sig(i, o)]:
                    new = move_replace(P, L, D, d, i, o, h, now)
                    log[2] += abs(new - now) > 1e-9
                    now = new
                size = np.random.randint(2, 9)
                if P.K[d, i] == k and P.np[e] >= size:
                    new = move_run(P, L, D, d, i, np.random.randint(P.np[e] - size + 1), size, h, now)
                    log[3] += abs(new - now) > 1e-9
                    now = new
        for p in range(P.no[d]):
            live(P, L)
            if L.outl[d, p] and np.random.random() < .5:
                new = move_ref(P, L, D, d, -1, p, h, now)
                log[4] += abs(new - now) > 1e-9
                now = new
        for turn in range(2 * max(3, P.no[d])):
            live(P, L)
            j = np.random.randint(-1, P.top[d])
            if j < 0 or not is_live(P, L, d, j):
                j, p = -1, np.random.randint(P.no[d])
                if not L.outl[d, p]:
                    continue
            else:
                p = np.random.randint(2 if P.K[d, j] < 16 else max(1, P.np[P.K[d, j] - 16]))
                if P.K[d, j] < 16 and not (kind(P.K[d, j]) >> p) & 1 or P.K[d, j] >= 16 and not L.used[P.K[d, j] - 16, 1 + p]:
                    continue
            if turn % 2:
                new = move_insert(P, L, D, d, j, p, h, now, NONE)
            else:
                op = 6 if np.random.random() < .5 else OPS[np.random.randint(8)]
                new = move_correct(P, L, D, d, j, p, op, h, now, NONE)
            log[5 if turn % 2 else 9] += abs(new - now) > 1e-9
            now = new
        if ok:
            for turn in range(calls):
                e = some_definition(P, d)
                if e < 0:
                    break
                if np.random.random() < .5:
                    new = move_fit(P, L, D, d, e, h, now, 20)
                else:
                    new = move_call(P, L, D, d, e, some_cuts(P.np[e]), h, now, 20000)
                log[6] += abs(new - now) > 1e-9
                now = new
    return now


@njit(cache=True)
def some_cuts(n):
    """At most three runs"""
    if n <= 3:
        return 255
    c = 0
    for turn in range(np.random.randint(0, 3)):
        c |= 1 << np.random.randint(1, n)
    return c


# ------------------------------------------------------------ definitions: abstract and inline
# Here a program is a list of bodies (main last), a body a list [ports, items, outputs], an item
# [name, references], a reference (what, which, output, inverted) with what 0: zero, 1: port, 2: item.

ZERO = (0, 0, 0, 0)


def to_lists(P, L):
    """Only what is needed. Library definitions stay whole"""
    live(P, L)
    bodies, index, ports, outs = [], {}, {}, {}
    for d in range(DEFS):
        if P.lib[d]:
            ports[d], outs[d] = list(range(P.np[d])), list(range(P.no[d]))
        elif L.outl[d].any():
            ports[d] = [p for p in range(P.np[d]) if d == MAIN or L.used[d, 1 + p]]
            outs[d] = [o for o in range(P.no[d]) if L.outl[d, o]]
        else:
            continue
        lib, items, where = P.lib[d], [], {}

        def ref(r):
            s, inv = int(r) >> 1, int(r) & 1
            if s == 0:
                return (0, 0, 0, inv)
            if s < ITEM:
                return (1, ports[d].index(s - 1), 0, inv)
            i, o = divmod(s - ITEM, OUT)
            k = P.K[d, i]
            return (2, where[i], o if k < 16 else outs[k - 16].index(o), inv)
        for i in range(P.top[d]):
            k = int(P.K[d, i])
            if k < 0 or not (lib or is_live(P, L, d, i)):
                continue
            if k < 16:
                q = kind(k)
                args = [ref(P.A[d, i, p]) if (q >> p) & 1 else ZERO for p in range(2)]
            else:
                args = [ref(P.A[d, i, p]) if lib or L.used[k - 16, 1 + p] else ZERO for p in ports[k - 16]]
            where[i] = len(items)
            items.append([k if k < 16 else 16 + index[k - 16], args])
        index[d] = len(bodies)
        bodies.append([len(ports[d]), items, [ref(P.O[d, o]) for o in outs[d]]])
    return bodies


def from_lists(bodies, lib=0):
    P = new_prog(bodies[-1][0], len(bodies[-1][2]))
    for b, (n, items, outs) in enumerate(bodies):
        d = MAIN if b == len(bodies) - 1 else b
        num = [0, 1, ITEM]

        def ref(r):
            return 2 * (0 if r[0] == 0 else 1 + r[1] if r[0] == 1 else sig(r[1], r[2])) + r[3]
        P.np[d], P.no[d], P.top[d], P.lib[d] = n, len(outs), len(items), b < lib
        for i, (k, args) in enumerate(items):
            P.K[d, i] = k
            P.A[d, i, :len(args)] = [ref(r) for r in args]
        P.O[d, :len(outs)] = [ref(r) for r in outs]
    return P


def fits(bodies):
    return len(bodies) <= DEFS and all(len(b[1]) <= SL and (b is bodies[-1] or b[0] <= ARG) and len(b[2]) <= OUT for b in bodies)


def run_plain(bodies, b, inputs):
    """Plain evaluation of body b, call by call. inputs: list of arrays of 0/1"""
    n, items, outs = bodies[b]
    done = []

    def value(r):
        v = np.zeros_like(inputs[0]) if r[0] == 0 else inputs[r[1]] if r[0] == 1 else done[r[1]][r[2]]
        return v ^ r[3]
    for k, args in items:
        a = [value(r) for r in args]
        done.append([(k >> (a[0] + 2 * a[1])) & 1] if k < 16 else run_plain(bodies, k - 16, a + [inputs[0]]))  # one more, for blocks without ports
    return [value(r) for r in outs]


def tidy(item):
    """Inverted arguments of a gate go into its table"""
    k, args = item
    if k < 16:
        k = flip_table(k, args[0][3], args[1][3])
        args = [r[:3] + (0,) for r in args]
    return [k, args]


def in_order(items, outs, key):
    """Items sorted so that each one comes after what it reads. None if there is a loop"""
    left, new, order = set(range(len(items))), {}, []
    while left:
        ready = [i for i in left if all(r[0] != 2 or r[1] in new for r in items[i][1])]
        if not ready:
            return None
        i = min(ready, key=lambda i: key[i])
        new[i] = len(order)
        order.append(i)
        left.remove(i)

    def move(r):
        return (2, new[r[1]], r[2], r[3]) if r[0] == 2 else r
    return [[items[i][0], [move(r) for r in items[i][1]]] for i in order], [move(r) for r in outs]


def symmetric(bodies, e, memo={}):
    """For each port of definition e the ports it can be exchanged with"""
    key = repr(bodies[:e + 1])
    if key not in memo:
        if len(memo) > 5000:
            memo.clear()
        n = bodies[e][0]
        if n == 0:
            return np.zeros((0, 0), bool)
        x = [v for v in np.random.default_rng(0).integers(0, 2, (n, 512))]
        y = run_plain(bodies, e, x)
        same = np.eye(n, dtype=bool)
        for p in range(n):
            for q in range(p):
                z = list(x)
                z[p], z[q] = z[q], z[p]
                same[p, q] = same[q, p] = all((u == v).all() for u, v in zip(y, run_plain(bodies, e, z)))
        memo[key] = same
    return memo[key]


def matches(bodies, pattern, items, taken, limit=3000):
    """
    All places in a body that compute the same as the pattern (a list of [index, name, args]),
    up to the order of symmetric arguments and inverted inputs. Each: ({item: item}, {signal: reference})
    """
    found, steps = [], [0]
    inside = {p[0]: x for x, p in enumerate(pattern)}

    def bind(pa, ta, m, ports):
        """The new ports if argument pa of the pattern can be ta here, else None"""
        if pa[0] == 2 and pa[1] in inside:
            return ports if ta == (2, m[pa[1]], pa[2], pa[3]) else None
        key, val = pa[:3], ta[:3] + (ta[3] ^ pa[3],)
        if pa[0] == 0:
            return ports if ta == pa else None
        if key in ports:
            return ports if ports[key] == val else None
        return {**ports, key: val}

    def go(x, m, ports):
        steps[0] += 1
        if steps[0] > limit:
            return None
        if x == len(pattern):
            return m, ports
        index, k, args = pattern[x]
        for i, (k2, args2) in enumerate(items):
            if i in taken or i in m.values() or (k2 != k if k >= 16 else k2 >= 16):
                continue
            if k < 16:
                q = kind(k)
                if (kind(k2) == 3) != (q == 3):
                    continue
                for swap in (0, 1):
                    t = k2 if not swap else (k2 & 9) | ((k2 & 2) << 1) | ((k2 & 4) >> 1)
                    a2 = args2[::-1] if swap else args2
                    for ia, ib in itertools.product((0, 1), repeat=2):
                        if flip_table(t, ia, ib) != k:
                            continue
                        new = ports
                        for p, inv in ((0, ia), (1, ib)):
                            if new is not None and (q >> p) & 1:
                                r = a2[p]
                                new = bind(args[p], r[:3] + (r[3] ^ inv,), m, new)
                        if new is not None:
                            r = go(x + 1, {**m, index: i}, new)
                            if r:
                                return r
            else:
                same = symmetric(bodies, k - 16)

                def assign(p, free, new):
                    if p == len(args):
                        return go(x + 1, {**m, index: i}, new)
                    for q in sorted(free, key=lambda q: q != p):
                        if same[p, q]:
                            z = bind(args[p], args2[q], m, new)
                            if z is not None:
                                r = assign(p + 1, free - {q}, z)
                                if r:
                                    return r
                    return None
                r = assign(0, frozenset(range(len(args))), ports)
                if r:
                    return r
        return None
    while True:
        steps[0] = 0
        r = go(0, {}, {})
        if not r:
            return found
        found.append(r)
        taken |= set(r[0].values())


def abstract(bodies, rng, nested, lib=0, choice=None):
    """
    A connected set of items (drawn, or choice = (body, items)) becomes a new definition, and
    all other places that match become calls. Returns the new program and the uses, or None
    """
    if choice:
        b, S = choice
    else:
        where = range(lib, len(bodies)) if nested else [len(bodies) - 1]
        sizes = np.array([len(bodies[b][1]) for b in where], float)
        if sizes.sum() < 2:
            return None
        b = where[rng.choice(len(sizes), p=sizes / sizes.sum())]
        items = bodies[b][1]
        S, size = {int(rng.integers(len(items)))}, rng.integers(2, 8)
        if rng.random() < .5:  # all that a signal needs, up to a cut of a few signals
            want, best = int(rng.integers(2, 7)), None
            while len(S) < 30:
                cut = {r[:3] for i in S for r in items[i][1] if r[0] and not (r[0] == 2 and r[1] in S)}
                if len(cut) <= want and len(S) > 1:
                    best = set(S)
                more = [r[1] for r in cut if r[0] == 2]
                if not more:
                    break
                S.add(int(rng.choice(more)))
            if best is None:
                return None
            S, size = best, 0
        while len(S) < size:
            reads = {r[:3] for i in S for r in items[i][1] if r[0]}
            near = [i for i in range(len(items)) if i not in S and
                    (any(r[0] == 2 and r[1] in S for r in items[i][1]) or any((2, i) == r[:2] for r in reads) or
                     any(r[:3] in reads for r in items[i][1]))]
            if not near:
                break
            S.add(int(rng.choice(near)))
        if len(S) < 2:
            return None
    if not nested and any(bodies[b][1][i][0] >= 16 for i in S):
        return None
    pattern = [[i, *bodies[b][1][i]] for i in sorted(S)]
    ext = {r[:3] for _, k, args in pattern for p, r in enumerate(args) if r[0] and not (r[0] == 2 and r[1] in S) and (k >= 16 or (kind(k) >> p) & 1)}
    order = sorted(ext)
    if not 0 < len(order) <= ARG or len(bodies) >= DEFS:
        return None
    groups = {}
    for c in range(lib, len(bodies)):
        if not nested and c < len(bodies) - 1:
            continue
        here = [({i: i for i in S}, {r: r + (0,) for r in order})] if c == b else []
        if all(k < 16 + c for _, k, _ in pattern):
            here += matches(bodies, pattern, bodies[c][1], set(S) if c == b else set())
        if here:
            groups[c] = here
    read = set()  # inner signals that somebody outside reads
    for c, here in groups.items():
        for m, _ in here:
            back = {i: x for x, i in m.items()}
            for i, (_, args) in enumerate(bodies[c][1]):
                if i not in back:
                    read |= {(back[r[1]], r[2]) for r in args if r[0] == 2 and r[1] in back}
            read |= {(back[r[1]], r[2]) for r in bodies[c][2] if r[0] == 2 and r[1] in back}
    read = sorted(read)
    if not 0 < len(read) <= OUT:
        return None
    rank = {i: x for x, i in enumerate(sorted(S))}

    def inner(r):
        if r[0] == 2 and r[1] in S:
            return (2, rank[r[1]], r[2], r[3])
        return r if r[0] == 0 else (1, order.index(r[:3]), 0, r[3]) if r[:3] in ext else ZERO
    body = [len(order), [[k, [inner(r) for r in args]] for _, k, args in pattern], [(2, rank[i], o, 0) for i, o in read]]
    first = min(groups)
    new = [[n, [list(x) for x in items], list(outs)] for n, items, outs in bodies]
    uses = 0
    for c, here in groups.items():
        n, items, outs = new[c]
        moved = {}  # signals of items that are inside of a call by now
        for m, ports in here:  # one after the other, a place that would give a loop is left out
            items2 = items + [[16 + 1000, [moved.get(ports[r][:3], ports[r][:3]) + ports[r][3:] for r in order]]]
            back, me = {i: x for x, i in m.items()}, len(items)
            gone = set(m.values())
            if any(r[0] == 2 and r[1] in back for r in ports.values()):
                continue  # it would read itself

            def turn(r):
                if r[0] == 2 and r[1] in back:
                    return (2, me, read.index((back[r[1]], r[2])), r[3])
                return r
            items2 = [[k, [turn(r) for r in args]] if i not in gone else [-1, []] for i, (k, args) in enumerate(items2)]
            r = in_order(items2, [turn(r) for r in outs], list(range(len(items))) + [max(gone)])
            if r is None:
                if m[pattern[0][0]] == pattern[0][0] and c == b:
                    return None
                continue
            # the empty items stay until the end, so that the other places keep their numbers
            items, outs = items2, [turn(r) for r in outs]
            moved.update({(2, i, o): (2, me, x) for x, (p, o) in enumerate(read) for i in [m[p]]})
            uses += 1
        new[c] = [n, items, outs]
    for c in groups:
        n, items, outs = new[c]
        key = [i if k != 1016 else max([-1] + [r[1] for r in a if r[0] == 2]) + .5 for i, (k, a) in enumerate(items)]
        r = in_order(items, outs, key)
        if r is None:
            return None
        new[c] = [n, *drop_empty(*r)]
    out = []
    for c, (n, items, outs) in enumerate(new):
        if c == first:
            out.append(body)
        out.append([n, [[16 + first if k == 1016 else k + (k >= 16 + first), args] for k, args in items], outs])
    return (out, uses, first) if fits(out) else None


def drop_empty(items, outs):
    keep = [i for i, (k, _) in enumerate(items) if k >= 0]
    new = {i: x for x, i in enumerate(keep)}

    def move(r):
        return (2, new[r[1]], r[2], r[3]) if r[0] == 2 else r
    return [[items[i][0], [move(r) for r in items[i][1]]] for i in keep], [move(r) for r in outs]


def inline(bodies, b, which):
    """The calls `which` in body b are replaced by the body of what they call"""
    n, items, outs = bodies[b]
    new, at = [], {}

    def look(r):
        if r[0] != 2:
            return r
        z = at[r[1]][r[2]]
        return z[:3] + (z[3] ^ r[3],)
    for i, (k, args) in enumerate(items):
        args = [look(r) for r in args]
        if i not in which:
            at[i] = [(2, len(new), o, 0) for o in range(1 if k < 16 else len(bodies[k - 16][2]))]
            new.append(tidy([k, args]))
            continue
        base = len(new)

        def inner(r):
            if r[0] == 1:
                z = args[r[1]]
                return z[:3] + (z[3] ^ r[3],)
            return (2, base + r[1], r[2], r[3]) if r[0] == 2 else r
        for k2, args2 in bodies[k - 16][1]:
            new.append(tidy([k2, [inner(r) for r in args2]]))
        at[i] = [inner(r) for r in bodies[k - 16][2]]
    out = list(bodies)
    out[b] = [n, new, [look(r) for r in outs]]
    return out


# ------------------------------------------------------------ plain reference for the check

def plain_total(P, X, Y):
    """Length and mistakes from nothing, in plain Python: follows the text at the top of this file"""
    def rd(d, i):
        k = P.K[d, i]
        t = [(int(k) >> x) & 1 for x in range(4)] if k < 16 else 0
        if k < 16:
            return [p for p, u in ((0, t[0] != t[1] or t[2] != t[3]), (1, t[0] != t[2] or t[1] != t[3])) if u]
        return [p for p in range(P.np[k - 16]) if (k - 16, 'port', p) in need]
    need = {(MAIN, 'out', o) for o in range(P.no[MAIN])}
    while True:  # what is needed: the smallest set that is closed
        old = len(need)
        for d in range(DEFS):
            def want(r):
                s = int(r) >> 1
                if 0 < s < ITEM:
                    need.add((d, 'port', s - 1))
                elif s:
                    need.add((d, 'item', (s - ITEM) // OUT, (s - ITEM) % OUT))
            for o in range(P.no[d]):
                if (d, 'out', o) in need:
                    want(P.O[d, o])
            for i in range(P.top[d]):
                k = int(P.K[d, i])
                got = [o for o in range(OUT) if (d, 'item', i, o) in need]
                if k >= 0 and got:
                    if k >= 16:
                        need |= {(k - 16, 'out', o) for o in got}
                    for p in rd(d, i):
                        want(P.A[d, i, p])
        if len(need) == old:
            break
    known = [d for d in range(DEFS) if P.lib[d] or d == MAIN or any((d, 'out', o) in need for o in range(P.no[d]))]
    nd = len(known) - 1
    whole = lambda n: math.log((n + 1) * (n + 2))
    cost, names, classes, seen = whole(nd), {}, [0] * 5, 0
    for d in known:
        if P.lib[d]:
            continue
        ports = [p for p in range(P.np[d]) if d == MAIN or (d, 'port', p) in need]
        outs = [o for o in range(P.no[d]) if (d, 'out', o) in need]
        if d != MAIN:
            cost += whole(len(ports)) + whole(len(outs))
        items = [i for i in range(P.top[d]) if P.K[d, i] >= 0 and any((d, 'item', i, o) in need for o in range(OUT))]
        cost += whole(len(items))
        visible = 1 + len(ports)

        def on(r, i):
            """the reference moved on, looking only at items before i"""
            s = int(r) >> 1
            if s == 0:
                return None
            if s < ITEM:
                return int(r) + 2 if s < P.np[d] else None
            j, o = divmod(s - ITEM, OUT)
            later = [x for x in items if j < x < i and P.K[d, x] == P.K[d, j]]
            return 2 * (ITEM + later[0] * OUT + o) + int(r) % 2 if later else None

        def say(refs, others, i, gate):
            nonlocal cost
            before = None
            for r, q in zip(refs, others):
                r = int(r)
                if before is not None and on(before, i) == r:
                    z = 0
                elif q is not None and on(q, i) == r:
                    z = 1
                elif q is not None and q == r:
                    z = 2
                elif before is not None and before >> 1 >= ITEM and r == before + 2 and (before >> 1) - ITEM < ((r >> 1) - ITEM) // OUT * OUT + OUT and ((r >> 1) - ITEM) // OUT == ((before >> 1) - ITEM) // OUT:
                    z = 3
                else:
                    z = 4
                    cost += math.log(visible) + (0 if gate else math.log(2))
                cost -= math.log((classes[z] + .5) / (sum(classes) + 2.5))
                classes[z] += 1
                before = r
        for i in items:
            k = int(P.K[d, i])
            cost -= math.log((names.get(k, 0) + 1 / (16 + nd)) / (sum(names.values()) + 1))
            names[k] = names.get(k, 0) + 1
            prev = [x for x in items if x < i and P.K[d, x] == k]
            ps = rd(d, i)
            say([P.A[d, i, p] for p in ps], [int(P.A[d, prev[-1], p]) if prev else None for p in ps], i, k < 16)
            visible += sum((d, 'item', i, o) in need for o in range(OUT))
        say([P.O[d, o] for o in outs], [None] * len(outs), SL + 1, False)
    size = cost

    def run(d, inputs):
        val = {}

        def value(r):
            s = int(r) >> 1
            v = np.zeros_like(inputs[0]) if s == 0 else inputs[s - 1] if s < ITEM else val[divmod(s - ITEM, OUT)]
            return v ^ (int(r) & 1)
        for i in range(P.top[d]):
            k = int(P.K[d, i])
            if k < 0:
                continue
            a = [value(P.A[d, i, p]) for p in range(2 if k < 16 else P.np[k - 16])]
            for o, v in enumerate([(k >> (a[0] + 2 * a[1])) & 1] if k < 16 else run(k - 16, a + [inputs[0]])):
                val[i, o] = v
        return [value(P.O[d, o]) for o in range(P.no[d])]
    E = X.shape[1]
    for y, v in zip(Y, run(MAIN, [x.astype(np.int64) for x in X])):
        k = int((y != v).sum())
        upper = sum(math.comb(E + 1, j) for j in range(k + 1, E + 2))
        cost += math.log((E + 1) * math.comb(E, k)) + E * math.log(2) - math.log(upper)
    return cost, size


# ------------------------------------------------------------ the descent

def restore(P, Q):
    for a, b in zip(P, Q):
        a[...] = b


def structure_moves(P, L, D, h, now, rng, arm, lib, tries, log):
    """Abstraction with all other places that match, inlining"""
    nested = arm == 'nested'
    noise = (lambda: h * rng.gumbel()) if h > 0 else (lambda: 0.)
    bodies = None
    for turn in range(tries):
        if bodies is None:
            bodies = to_lists(P, L)
        back = rng.random() < .25
        if back:
            calls = [(b, i) for b in range(lib, len(bodies)) for i, (k, _) in enumerate(bodies[b][1]) if k >= 16 + lib]
            if not calls:
                continue
            b, i = calls[rng.integers(len(calls))]
            k = bodies[b][1][i][0]
            every = rng.random() < .7
            new = bodies
            for c in range(lib, len(bodies)) if every else [b]:
                new = inline(new, c, {j for j, x in enumerate(new[c][1]) if x[0] == k} if every else {i})
            if not fits(new):
                continue
            first = -1
        else:
            r = abstract(bodies, rng, nested, lib)
            if r is None:
                continue
            new, uses, first = r
        Q = from_lists(new, lib)
        z = total(Q, L, D)
        limit = now + noise() - noise() if h > 0 else now - 1e-9
        if not back and z >= limit and z < now + 40 and rng.random() < .3:
            # equal blocks that are built differently: call the new definition wherever it fits
            if new[first][0] <= 6:
                z = move_fit(Q, L, D, MAIN, first, 0., z, 3 * len(new[-1][1]))
            for again in range(6):
                y = move_call(Q, L, D, MAIN, first, some_cuts(Q.np[first]), 0., z, 20000)
                if y > z - 1e-9:
                    break
                z = y
        if z < limit:
            restore(P, Q)
            now, bodies = z, None
            log[8 if back else 7] += 1
    return now


def learn(D, nin, nout, seconds, seed, arm='nested', start=None, lib=0, heat=4., cycles=2, tries=6, calls=1, cool=.8, spare=15, report=None, price=1.):
    """
    Returns the best program as lists, its total, and what was accepted. start: a program as
    lists, whose first `lib` definitions cost nothing and don't change
    """
    L, rng = new_work(D, price), np.random.default_rng(seed)
    seed_random(seed)
    empty = [[nin, [], [ZERO] * nout]]
    P = from_lists((start or empty), lib)
    if lib and len(start) == lib:
        raise ValueError('the last body is main')
    now = total(P, L, D)
    best, value = [a.copy() for a in P], now
    log, begin, rounds = np.zeros(10, np.int64), time.time(), 0
    for cycle in range(cycles):
        t0 = time.time()
        end = begin + seconds * (cycle + 1) / cycles
        if cycle:
            restore(P, best)
            now = total(P, L, D)
        while time.time() < end:
            f = (time.time() - t0) / max(1e-9, end - t0)
            h = max(0., heat * (1 - f / cool)) if heat > 0 else 0.
            now = sweep(P, L, D, h, now, arm != 'none', arm == 'nested', calls, log, spare)
            if arm != 'none':
                now = structure_moves(P, L, D, h, now, rng, arm, lib, tries, log)
            rounds += 1
            if now < value - 1e-9:
                best, value = [a.copy() for a in P], now
            if report and rounds % report == 0:
                print(f'{time.time() - begin:.0f}s heat {h:.2f} now {now:.1f} best {value:.1f} defs {len(to_lists(P, L)) - 1} log {log}', flush=True)
    restore(P, best)
    return to_lists(P, L), value, log


# ------------------------------------------------------------ the opponent: enumerate and compress in turn

@njit(cache=True)
def grow(D, L, V, node, first, n, H, best, c, name, extra, ports, gates, outref, limit):
    """
    All calls of `name` whose tree of names and arguments costs c half nats in all. Signals are
    sorted by cost, those of cost z are first[z] .. first[z + 1] - 1. extra: cost of the name,
    -1 - table for gates. Each new value is kept once (up to inversion) and compared with the
    answers: best[b] = (loss + cost, mistakes, reference). Returns signals, evaluations
    """
    W, J, size, count = len(D.mask), len(D.Y), len(H) - 1, 0
    rest = c - extra
    Z, out = np.zeros((max(1, gates), W), np.uint64), np.zeros(W, np.uint64)
    pick, sign, need = np.zeros(ARG, np.int64), np.zeros(ARG, np.int64), np.zeros(ARG + 1, np.int64)
    table = name < 16
    low = 0
    while first[low + 1] == 0:
        low += 1
    stop = n  # only signals from before
    p, pick[0], sign[0] = 0, -1, 0
    while p >= 0:
        # the next choice for port p: a signal, and for definitions its sign
        if not table and sign[p] == 0 and pick[p] >= 0 and need[p] + node[pick[p], 0] + 1 <= rest - low * (ports - 1 - p):
            sign[p] = 1
        else:
            sign[p] = 0
            pick[p] += 1
            if p == ports - 1:  # the last one has to use up the rest exactly
                z = rest - need[p]
                if pick[p] == 0:
                    pick[p] = first[z - 1] if not table and z > 0 else first[z] if z >= 0 else stop
        if pick[p] >= stop or need[p] + node[pick[p], 0] + sign[p] > rest - low * (ports - 1 - p) or (table and p == 1 and pick[1] >= pick[0]):
            p -= 1
            continue
        if p < ports - 1:
            need[p + 1] = need[p] + node[pick[p], 0] + sign[p]
            p += 1
            pick[p], sign[p] = -1, 0
            continue
        if need[p] + node[pick[p], 0] + sign[p] != rest:
            continue
        count += 1
        if count > limit:
            return n, count
        if table:
            a, b = V[pick[0]], V[pick[1]]
            for w in range(W):
                if name == 6:
                    out[w] = a[w] ^ b[w]
                elif name == 8:
                    out[w] = a[w] & b[w]
                elif name == 2:
                    out[w] = a[w] & ~b[w]
                elif name == 4:
                    out[w] = ~a[w] & b[w]
                else:
                    out[w] = ~(a[w] | b[w])
        else:
            for x in range(ports):
                for w in range(W):
                    Z[1 + x, w] = ~V[pick[x], w] if sign[x] else V[pick[x], w]
            evaluate(L, Z, 1 + ports, gates, W)
        for o in range(1 if table else len(outref)):
            if not table:
                for w in range(W):
                    out[w] = ~Z[outref[o] >> 1, w] if outref[o] & 1 else Z[outref[o] >> 1, w]
            inv = out[0] & np.uint64(1)
            code = np.uint64(0)
            for w in range(W):
                V[n, w] = (~out[w] if inv else out[w]) & D.mask[w]
                code = (code ^ V[n, w]) * np.uint64(0x9E3779B97F4A7C15)
                code ^= code >> np.uint64(29)
            j, known = np.int64(code & np.uint64(size)), False
            while H[j] >= 0 and not known:
                known = True
                for w in range(W):
                    if V[H[j], w] != V[n, w]:
                        known = False
                        break
                if not known:
                    j = (j + 1) & size
            if known:
                continue
            full = n + 2 * OUT >= len(V)  # then it is only compared with the answers
            if not full:
                H[j] = n
            node[n, 0], node[n, 1], node[n, 2], node[n, 3] = c, name, o, inv
            for x in range(ports):
                node[n, 4 + x] = 2 * pick[x] + sign[x]
            answer(D, V, node, n, c, best, full)
            n += not full
    return n, count


@njit(cache=True)
def answer(D, V, node, n, c, best, full):
    E = len(D.LF) - 1
    for b in range(len(D.Y)):
        k = 0
        for w in range(len(D.mask)):
            k += np.int64(ctpop((V[n, w] ^ D.Y[b, w]) & D.mask[w]))
        for inv in range(2):
            e = E - k if inv else k
            if D.LF[e] + c / 2 < best[b, 0]:
                r = n
                if full:
                    r = len(V) - 1 - b
                    node[r] = node[n]
                best[b, 0], best[b, 1], best[b, 2] = D.LF[e] + c / 2, e, 2 * r + inv


def explore(D, nin, nout, library, names, seconds, have=(), most=3000000):
    """
    Values in the order of the cost of their trees, from the inputs, with gates and the library.
    names: how often each name was used so far. have: items whose signals count as inputs.
    The best signal for each answer, as a program
    """
    end, W, k0 = time.time() + seconds, len(D.mask), sum(names.values())
    price = lambda t: -math.log((names.get(t, 0) + 1 / (16 + len(library))) / (k0 + 1))
    half = lambda z: max(1, round(2 * z))
    P, L = from_lists(library + [[nin, [], [ZERO] * nout]]), new_work(D)
    known = [(half(min(price(t), price(15 - t))), t, 2, 0, np.zeros(0, np.int64), None) for t in (6, 8, 2, 4, 1)]
    for e, (n, items, outs) in enumerate(library):
        live(P, L)
        L.outl[e, :len(outs)] = True
        spread(P, L, e)
        for p in range(n):
            L.loc[0, 1 + p] = 2 * (1 + p)
        m = expand(P, L, e, 1 + n, 0, -1, np.zeros(1, np.int64))
        if m < FMAX and n:
            r = np.array([L.loc[0, P.O[e, o] >> 1] ^ (P.O[e, o] & 1) for o in range(len(outs))])
            known.append((half(price(16 + e)), 16 + e, n, m, r, [a[:m].copy() for a in (L.ft, L.fa, L.fb)]))
    V, node, H = np.zeros((most, W), np.uint64), np.zeros((most, 4 + ARG), np.int32), np.full(1 << 23, -1, np.int32)
    items, where = [[k, list(args)] for k, args in have], {}
    extra = [(2, i, o, 0) for i, (k, _) in enumerate(items) for o in range(1 if k < 16 else len(library[k - 16][2]))]
    leaf = half(math.log(1 + nin + len(extra)))
    first = np.zeros(4000, np.int64)
    best = np.zeros((nout, 3))
    best[:, 0] = np.inf
    V[1:1 + nin] = D.X & D.mask
    if extra:
        x = np.unpackbits(D.X.view(np.uint8), axis=1, bitorder='little').astype(np.int64)
        V[1 + nin:1 + nin + len(extra)] = pack(run_plain(library + [[nin, items, extra]], len(library), list(x))) & D.mask
    n = 1 + nin + len(extra)
    node[:n, 0] = leaf
    for i in range(n):
        answer(D, V, node, i, leaf, best, False)
    first[leaf + 1:] = n
    rate, c, going = 1e5, leaf, True
    while going and c < 3000 and best[:, 1].any():
        c += 1
        for cost, name, ports, gates, outref, code in sorted(known, key=lambda x: x[:2]):
            if c < cost + leaf * ports:
                continue
            if code:
                for a, b in zip((L.ft, L.fa, L.fb), code):
                    a[:gates] = b
            t = time.time()
            limit = max(1000, int(rate * (end - t)))
            n, done = grow(D, L, V, node, first, n, H, best, c, name, cost, ports, gates, outref, limit)
            if done > 20000:
                rate = done / (time.time() - t)
            if done > limit or time.time() > end:
                going = False
                break
        first[c + 1:] = n

    def build(i):
        """The reference (what, which, output, inverted) of signal i"""
        if i <= nin:
            return ZERO if i == 0 else (1, i - 1, 0, 0)
        if i <= nin + len(extra):
            return extra[i - nin - 1]
        name, o, inv = (int(x) for x in node[i, 1:4])
        ports = 2 if name < 16 else library[name - 16][0]
        key = (name, *(int(x) for x in node[i, 4:4 + ports]))
        if key not in where:
            args = [(lambda r: r[:3] + (r[3] ^ (x & 1),))(build(x >> 1)) for x in key[1:]]
            items.append(tidy([name, args]))
            where[key] = len(items) - 1
        return (2, where[key], o, inv)
    outs = []
    for b in range(nout):
        r = build(int(best[b, 2]) >> 1)
        outs.append(r[:3] + (r[3] ^ (int(best[b, 2]) & 1),))
    return library + [[nin, items, outs]], best[:, 1].astype(int), n


def enumerate_and_compress(D, nin, nout, seconds, seed, chain=False, report=False):
    """
    Dechter et al. 2013 in our language: enumerate programs in the order of their probability,
    keep the best for each answer (here one answer bit is one problem, and mistakes are paid as
    everywhere else), compress these into definitions, start again with them. chain: also with
    all signals of the best program so far, which is more than they had
    """
    begin, rng, L = time.time(), np.random.default_rng(seed), new_work(D)
    seed_random(seed)
    P = from_lists([[nin, [], [ZERO] * nout]])
    best, value = to_lists(P, L), total(P, L, D)
    library, names, share, log = [], {}, seconds / 16, np.zeros(10, np.int64)
    while time.time() - begin < seconds - .2:
        found, _, n = explore(D, nin, nout, library, names, min(share, seconds - (time.time() - begin)), best[-1][1] if chain and library == best[:-1] else ())
        if not fits(found):
            break
        P = from_lists(found)
        now, tries = total(P, L, D), 0
        t = time.time()
        while time.time() - t < share / 2 and time.time() - begin < seconds:
            now = structure_moves(P, L, D, 0., now, rng, 'nested', 0, 20, log)
        r = to_lists(P, L)
        log[9] += 1
        if now < value - 1e-9:
            best, value = r, now
        if report:
            print(f'{time.time() - begin:.0f}s {n} signals total {now:.1f} library {len(r) - 1}', flush=True)
        if best[:-1] == library:
            share *= 2  # nothing new: search longer
        library, names = best[:-1] if len(best) < DEFS else [], {}
        for b in best:
            for k, _ in b[1]:
                names[k] = names.get(k, 0) + 1
    return best, value, log


def text(bodies):
    names = {8: 'and', 14: 'or', 6: 'xor', 7: 'nand', 9: 'xnor', 1: 'nor'}

    def ref(r):
        return '~' * r[3] + ('0' if r[0] == 0 else f'p{r[1]}' if r[0] == 1 else f'{r[1]}' + (f'.{r[2]}' if r[2] else ''))
    out = []
    for b, (n, items, outs) in enumerate(bodies):
        s = [f'{i}={names.get(k, f"t{k}") if k < 16 else f"D{k - 16}"}({",".join(map(ref, a))})' for i, (k, a) in enumerate(items)]
        out.append(('main' if b == len(bodies) - 1 else f'D{b}') + f'[{n}]: ' + ' '.join(s) + ' -> ' + ','.join(map(ref, outs)))
    return '\n'.join(out)


def depth(bodies):
    deep = []
    for n, items, outs in bodies:
        deep.append(max([0] + [1 + deep[k - 16] for k, _ in items if k >= 16]))
    return deep[-1]


# ------------------------------------------------------------ tasks and their known solutions

XOR, AND, OR = 6, 8, 14


class Body:
    """To write programs by hand. ~: tuples with the last number flipped, see no()"""

    def __init__(self, ports):
        self.n, self.items = ports, []
        self.p = [(1, i, 0, 0) for i in range(ports)]

    def gate(self, t, a, b=ZERO):
        self.items.append(tidy([t, [a, b]]))
        return (2, len(self.items) - 1, 0, 0)

    def call(self, d, args, outs):
        self.items.append([16 + d, list(args)])
        return [(2, len(self.items) - 1, o, 0) for o in range(outs)]

    def end(self, outs):
        return [self.n, self.items, list(outs)]


def no(r):
    return r[:3] + (1 - r[3],)


def full_adder():
    b = Body(3)
    x, y, c = b.p
    h = b.gate(XOR, x, y)
    return b.end([b.gate(XOR, h, c), b.gate(OR, b.gate(AND, x, y), b.gate(AND, h, c))])


def adder(bits, both, fa=0):
    """Two numbers, the second with `both` bits. Outputs: sum and carry"""
    b = Body(bits + both)
    c, out = ZERO, []
    for i in range(bits):
        s, c = b.call(fa, [b.p[i], b.p[bits + i] if i < both else ZERO, c], 2)
        out.append(s)
    return b.end(out + [c])


def bits_of(v, n):
    return np.array([(v >> i) & 1 for i in range(n)])


def number(X):
    return sum(X[i].astype(np.int64) << i for i in range(len(X)))


SETS = {  # operations on x (and y) with n bits, chosen by two selector bits
    'A': (6, 0, [lambda x, y: x, lambda x, y: ((x << 1) | (x >> 5)) & 63, lambda x, y: x ^ 63, lambda x, y: x ^ (x >> 1)]),
    'B': (6, 0, [lambda x, y: ((x << 1) | (x >> 5)) & 63, lambda x, y: sum(((x >> i) & 1) << (5 - i) for i in range(6)),
                 lambda x, y: x ^ (x >> 1), lambda x, y: x ^ 21]),
    'C': (4, 4, [lambda x, y: (x + y) & 15, lambda x, y: x & y, lambda x, y: x ^ y, lambda x, y: x ^ 15])}


def stage_program(name):
    """The bit slice and the stage of a set of operations. Ports of the stage: x, y, two selector bits"""
    n, m, _ = SETS[name]
    if name == 'A':
        s = Body(5)  # bit, bit below, bit above, s0 and not s1, s1 and ...
        x, low, high, turn, s0 = s.p[0], s.p[1], s.p[2], s.p[3], s.p[4]
        s = Body(6)
        x, low, high, turn, s0, s1 = s.p
        a = s.gate(XOR, x, s.gate(AND, s.gate(XOR, x, low), turn))
        slice_ = s.end([s.gate(XOR, a, s.gate(AND, s1, no(s.gate(AND, s0, no(high)))))])
        b = Body(8)
        p = b.p
        t = b.gate(AND, p[6], no(p[7]))
        return [slice_, b.end([b.call(0, [p[i], p[(i - 1) % 6], p[i + 1] if i < 5 else ZERO, t, p[6], p[7]], 1)[0] for i in range(6)])]

    def choose(s, k, one, zero):
        return s.gate(XOR, zero, s.gate(AND, k, s.gate(XOR, one, zero)))
    if name == 'B':
        s = Body(7)
        x, low, high, mirror, c, s0, s1 = s.p
        slice_ = s.end([choose(s, s1, s.gate(XOR, x, choose(s, s0, c, high)), choose(s, s0, mirror, low))])
        b = Body(8)
        p = b.p
        return [slice_, b.end([b.call(0, [p[i], p[(i - 1) % 6], p[i + 1] if i < 5 else ZERO, p[5 - i], (0, 0, 0, 1 - i % 2), p[6], p[7]], 1)[0] for i in range(6)])]
    s = Body(5)  # x, y, carry, s0, s1
    x, y, c, s0, s1 = s.p
    h, a = s.gate(XOR, x, y), s.gate(AND, x, y)
    plain = s.gate(XOR, h, s.gate(AND, c, no(s1)))  # sum, or exclusive or
    other = choose(s, s1, no(x), a)
    slice_ = s.end([choose(s, s0, other, plain), s.gate(OR, a, s.gate(AND, h, c))])
    b = Body(10)
    p, c, out = b.p, ZERO, []
    for i in range(4):
        o, c = b.call(0, [p[i], p[4 + i], c, p[8], p[9]], 2)
        out.append(o)
    return [slice_, b.end(out)]


def two_stages(name):
    """Main for g(f(x)): inputs x, y, selector of f, selector of g"""
    n, m, _ = SETS[name]
    b = Body(n + m + 4)
    p = b.p
    y, f, g = p[n:n + m], p[n + m:n + m + 2], p[n + m + 2:]
    return stage_program(name) + [b.end(b.call(1, b.call(1, p[:n] + y + f, n) + y + g, n))]


def nested_task(seed, inputs=12, uses=6):
    """
    A random block of 4 gates (3 -> 2, exclusive or mixed with and), three of them in a middle
    block (5 -> 2), that one used `uses` times on random inputs: 2 * uses answers
    """
    rng = np.random.default_rng([seed, 77])
    five = [v for v in bits_of(np.arange(32), 5)]
    while True:
        s = Body(3)
        a, b, c = [s.p[i] for i in rng.permutation(3)]
        mix = lambda: int(rng.choice([8, 14, 2, 4, 11, 13, 7, 1]))
        u = s.gate(XOR, a, s.gate(mix(), b, c))
        low = s.end([u, s.gate(XOR, c, s.gate(mix(), u, b))])
        g = Body(5)
        o = rng.permutation(5)
        a = g.call(0, [g.p[i] for i in o[:3]], 2)
        c = g.call(0, [a[0], g.p[o[3]], g.p[o[4]]][::int(rng.choice([1, -1]))], 2)
        e = g.call(0, [c[0], a[1], c[1]], 2)
        mid = g.end(e)
        y = np.array(run_plain([low, mid], 1, five))
        # every port of the middle block matters for both outputs, nothing is nearly constant
        moves = np.array([(y != np.array(run_plain([low, mid], 1, [v ^ (i == p) for i, v in enumerate(five)]))).mean(1) for p in range(5)])
        if moves.min() > .2 and moves.max() < 1 and abs(y.mean(1) - .5).max() < .3 and (y[0] != y[1]).mean() % 1 > .2:
            m, outs = Body(inputs), []
            for u in range(uses):
                outs += m.call(1, [m.p[i] for i in rng.permutation(inputs)[:5]], 2)
            return [low, mid, m.end(outs)]


def left_out(which, seed):
    """
    f goes with g = left[f] only in the test. Drawn until no pair that is left out computes the
    same function as a pair that is shown; every operation is shown in both places three times
    """
    n, m, ops = SETS[which]
    e = np.arange(1 << (n + m))
    x, y = e & ((1 << n) - 1), e >> n
    F = {(f, g): tuple(ops[g](ops[f](x, y), y) + 0 * x) for f in range(4) for g in range(4)}
    rng = np.random.default_rng([seed, 6])
    while True:
        left = rng.permutation(4)
        if not {F[f, left[f]] for f in range(4)} & {F[f, g] for f in range(4) for g in range(4) if left[f] != g}:
            return left


def task(name, seed, examples):
    """X, Y for learning, {name: (X, Y)} for tests, the known solution as lists"""
    rng = np.random.default_rng([seed, 5])
    if name in ('add4', 'sum3', 'sum4', 'mul4', 'nested'):
        if name == 'nested':
            prog = nested_task(seed)
            n = prog[-1][0]
            truth = lambda X: np.array(run_plain(prog, len(prog) - 1, list(X)))
        elif name == 'mul4':
            n = 8
            truth = lambda X: bits_of(number(X[:4]) * number(X[4:]), 8)
            m = Body(8)
            rows = [[m.gate(AND, m.p[i], m.p[4 + j]) for i in range(4)] for j in range(4)]
            acc, out = rows[0][1:] + [ZERO], [rows[0][0]]
            for j in range(1, 4):
                r = m.call(1, acc + rows[j], 5)
                acc, out = r[1:], out + [r[0]]
            prog = [full_adder(), adder(4, 4), m.end(out + acc)]
        else:
            k = {'add4': 2, 'sum3': 3, 'sum4': 4}[name]
            n, size = 4 * k, {2: 5, 3: 6, 4: 6}[k]
            truth = lambda X: bits_of(sum(number(X[4 * i:4 * i + 4]) for i in range(k)), size)
            m = Body(n)
            p = m.p
            if k == 2:
                prog = [full_adder(), adder(4, 4)]
            elif k == 3:
                r = m.call(1, p[:8], 5)
                s = m.call(1, r[:4] + p[8:], 5)
                t = m.call(0, [r[4], s[4], ZERO], 2)
                prog = [full_adder(), adder(4, 4), m.end(s[:4] + t)]
            else:
                r, s = m.call(1, p[:8] + [ZERO] * 2, 6), m.call(1, p[8:] + [ZERO] * 2, 6)
                a = Body(10)
                c, out = ZERO, []
                for i in range(5):
                    q = [a.p[i], a.p[4 + i]] if i < 4 else [a.p[8], a.p[9]]
                    z, c = a.call(0, q + [c], 2)
                    out.append(z)
                t = m.call(1, r[:4] + s[:4] + [r[4], s[4]], 6)
                prog = [full_adder(), a.end(out + [c]), m.end(t)]
        X = rng.integers(0, 2, (n, examples)).astype(np.uint8)
        if n <= 8:
            every = bits_of(np.arange(1 << n), n)
            T = every[:, ~np.isin(np.arange(1 << n), number(X))]
        else:
            T = rng.integers(0, 2, (n, 4000))
        return X, truth(X).astype(np.uint8), {'new': (T.astype(np.uint8), truth(T))}, prog
    kind_, which = name.split('_')  # pairs_A or single_A
    n, m, ops = SETS[which]
    if kind_ == 'single':
        every = np.arange(1 << (n + m + 2))
        x, y, f = every & ((1 << n) - 1), (every >> n) & ((1 << m) - 1), every >> (n + m)
        X, Y = bits_of(every, n + m + 2), bits_of(np.choose(f, [o(x, y) for o in ops]), n)
        pick = rng.permutation(len(every))
        a, b = pick[:examples], pick[examples:]
        return X[:, a].astype(np.uint8), Y[:, a].astype(np.uint8), {'new': (X[:, b], Y[:, b])}, stage_program(which)
    every = np.arange(1 << (n + m + 4))
    x, y, f, g = every & ((1 << n) - 1), (every >> n) & ((1 << m) - 1), (every >> (n + m)) & 3, every >> (n + m + 2)
    z = np.choose(f, [o(x, y) for o in ops])
    X, Y = bits_of(every, n + m + 4), bits_of(np.choose(g, [o(z, y) for o in ops]), n)
    out = left_out(which, seed)[f] == g
    seen = rng.permutation(np.flatnonzero(~out))
    a, b = seen[:examples], seen[examples:]
    return X[:, a].astype(np.uint8), Y[:, a].astype(np.uint8), {'new': (X[:, b], Y[:, b]), 'pairs': (X[:, out], Y[:, out])}, two_stages(which)


def errors(bodies, tests):
    """Wrong bits and wrong whole answers in percent"""
    r = {}
    for k, (X, Y) in tests.items():
        if X.shape[1]:
            bad = np.array(run_plain(bodies, len(bodies) - 1, list(X.astype(np.int64)))) != Y
            r[k] = (100 * bad.mean(), 100 * bad.any(0).mean())
    return r


def score(bodies, D, lib=0):
    P = from_lists(bodies, lib)
    L = new_work(D)
    z = total(P, L, D)
    return z, length(P, L)


def warm():
    """Loads or compiles everything before the clock starts"""
    X = np.random.default_rng(0).integers(0, 2, (4, 100))
    D, L = make_data(X, X[:2] ^ X[2:]), None
    start = [full_adder(), [4, [[16, [(1, 0, 0, 0), (1, 1, 0, 0), ZERO]]], [(2, 0, 0, 0), (2, 0, 1, 0)]]]
    P, L = from_lists(start), new_work(D)
    now = total(P, L, D)
    move_call(P, L, D, MAIN, 0, some_cuts(P.np[0]), 0., now, 20000)
    move_fit(P, L, D, MAIN, 0, 0., now, 3)
    learn(D, 4, 2, .5, 0, start=start)


# ------------------------------------------------------------ check

def random_program(rng, nin, nout, defs):
    """Definitions that call each other, random items, random arguments"""
    bodies, sizes = [], []
    for d in range(defs + 1):
        n = int(rng.integers(2, 6)) if d < defs else nin
        items, have = [], [(0, 0)] + [(1, p) for p in range(n)]
        refs = [(0, 0, 0)] + [(1, p, 0) for p in range(n)]
        for i in range(int(rng.integers(3, 7)) if d < defs else 12):
            e = int(rng.integers(d)) if d and rng.random() < .5 else -1
            args = [refs[rng.integers(len(refs))] + (int(rng.integers(2)) if e >= 0 else 0,) for _ in range(2 if e < 0 else sizes[e][0])]
            items.append([16 + e if e >= 0 else int(rng.integers(16)), args])
            refs += [(2, i, o) for o in range(1 if e < 0 else sizes[e][1])]
        k = int(rng.integers(1, 4)) if d < defs else nout
        bodies.append([n, items, [refs[-1 - int(rng.integers(min(6, len(refs))))] + (int(rng.integers(2)),) for _ in range(k)]])
        sizes.append((n, k))
    return bodies


def from_to(bodies, L, lib):
    return to_lists(from_lists(bodies, lib), L)[:lib]


def check(programs=60):
    """Every kind of move against a plain evaluation from nothing (plain_total)"""
    rng, seen = np.random.default_rng(0), {}
    seed_random(0)

    def same(what, value, P, X, Y):
        z = plain_total(P, X, Y)[0]
        assert abs(value - z) < 1e-6, (what, value, z)
        seen[what] = seen.get(what, 0) + 1
    for turn in range(programs):
        nin, nout = int(rng.integers(3, 8)), int(rng.integers(1, 5))
        E = int(rng.integers(20, 150))
        X = rng.integers(0, 2, (nin, E)).astype(np.uint8)
        hidden = random_program(rng, nin, nout, 2)
        Y = np.array(run_plain(hidden, 2, [x.astype(np.int64) for x in X])).astype(np.uint8)
        D = make_data(X, Y)
        L = new_work(D)
        bodies = random_program(rng, nin, nout, int(rng.integers(0, 4)))
        P = from_lists(bodies)
        now = total(P, L, D)
        same('total', now, P, X, Y)
        Q = from_lists(to_lists(P, L))
        # the length may differ a little: ports that were apart are now next to each other
        same('without what is not needed', total(Q, L, D), Q, X, Y)
        for what in ('gate, every candidate', 'new gate, every candidate'):  # all candidates of one gate, not only the best
            for d in range(DEFS):
                live(P, L)
                some = [i for i in range(P.top[d]) if is_live(P, L, d, i) and P.K[d, i] < 16]
                if not some or not L.outl[d].any():
                    continue
                i = int(rng.choice(some))
                L.used[d, 1:1 + P.np[d]] = True  # as in scan_gate
                spread(P, L, MAIN)
                R = instances(P, L, d)
                keep = [a.copy() for a in P]
                if what[0] == 'n':
                    f = open_slot(P, L, d, i)
                    if f < 0:
                        continue
                    i = f
                    same('slot opened', total(P, L, D), P, X, Y)
                    P.K[d, i], P.A[d, i, 0], P.A[d, i, 1] = 0, 0, 0
                    j = i + 1
                    p = 0 if kind(P.K[d, j]) & 1 else 1
                    P.K[d, i], P.A[d, i, 0], P.A[d, j, p] = 10, P.A[d, j, p], 2 * sig(i, 0)
                dump = np.full((60, 60, 16), np.nan)
                refs = np.zeros(SIG, np.int64)
                n = candidates(P, d, i, refs)
                if n > 60:
                    restore(P, keep)
                    continue
                live(P, L)
                if instances(P, L, d) == 0 or not is_live(P, L, d, i):
                    restore(P, keep)
                    continue
                best = scan_gate(P, L, D, d, i, 0., dump)
                least = np.inf
                spots = np.argwhere(~np.isnan(dump))
                full = [a.copy() for a in P]
                for v, s, t in spots[rng.permutation(len(spots))[:60]]:
                    P.K[d, i], P.A[d, i, 0], P.A[d, i, 1] = t, refs[v], refs[s]
                    z, size = plain_total(P, X, Y)
                    assert abs(dump[v, s, t] - (z - size)) < 1e-6, (what, R, d, i, v, s, t, dump[v, s, t], z - size, n, text(bodies), refs[:n])
                    least = min(least, z)
                    seen[what + (', used once' if R == 1 else ', in a definition')] = seen.get(what + (', used once' if R == 1 else ', in a definition'), 0) + 1
                restore(P, full)
                if best[0] < np.inf:
                    set_gate(P, d, i, best)
                    same('best gate', best[1], P, X, Y)
                restore(P, keep)
        for h in (0., 3.):
            restore(P, from_lists(bodies))
            now = total(P, L, D)
            for d in rng.permutation(DEFS):
                live(P, L)
                if not L.outl[d].any():
                    continue
                for how in range(3):
                    now = layout(P, L, D, d, how, 6, True, now, h)
                    same('order and random spare parts', now, P, X, Y)
                for step in range(6):
                    live(P, L)
                    calls = [i for i in range(P.top[d]) if is_live(P, L, d, i) and P.K[d, i] >= 16]
                    gates = [i for i in range(P.top[d]) if is_live(P, L, d, i) and P.K[d, i] < 16]
                    if gates:
                        now = move_gate(P, L, D, d, int(rng.choice(gates)), h, now, np.zeros((0, 0, 0)))
                        same('gate', now, P, X, Y)
                    o = [o for o in range(P.no[d]) if d == MAIN or L.outl[d, o]]
                    now = move_ref(P, L, D, d, -1, int(rng.choice(o)), h, now)
                    same('output', now, P, X, Y)
                    now = move_insert(P, L, D, d, -1, int(rng.choice(o)), h, now, np.zeros((0, 0, 0)))
                    same('new gate', now, P, X, Y)
                    live(P, L)
                    some = [(i, q) for i in range(P.top[d]) if is_live(P, L, d, i) for q in range(2) if P.K[d, i] < 16 and (kind(P.K[d, i]) >> q) & 1]
                    j, q = some[rng.integers(len(some))] if some and rng.random() < .5 else (-1, int(rng.choice(o)))
                    now = move_correct(P, L, D, d, j, q, int(rng.choice([6, 8, 14, 1, 7, 2, 4, 11, 13])), h, now, np.zeros((0, 0, 0)))
                    same('two new gates', now, P, X, Y)
                    live(P, L)
                    calls = [i for i in range(P.top[d]) if is_live(P, L, d, i) and P.K[d, i] >= 16]
                    if calls:
                        i = int(rng.choice(calls))
                        e = P.K[d, i] - 16
                        now = move_ref(P, L, D, d, i, int(rng.integers(P.np[e])), h, now)
                        same('argument', now, P, X, Y)
                        p = int(rng.integers(P.np[e] - 1))
                        now = move_run(P, L, D, d, i, p, int(rng.integers(2, P.np[e] - p + 1)), h, now)
                        same('run of arguments', now, P, X, Y)
                        now = move_replace(P, L, D, d, i, int(rng.integers(P.no[e])), h, now)
                        same('output of a call replaced', now, P, X, Y)
                    e = some_definition(P, d)
                    if e >= 0:
                        old = [a.copy() for a in P]
                        now = move_call(P, L, D, d, e, some_cuts(P.np[e]), h, now, 3000)
                        same('new call', now, P, X, Y)
                        now = move_fit(P, L, D, d, e, h, now, 10)
                        same('call fitted to a cone', now, P, X, Y)
            for step in range(4):
                now = structure_moves(P, L, D, h, now, rng, 'nested', 0, 6, np.zeros(10, np.int64))
                same('structure moves', now, P, X, Y)
        # abstraction and inlining don't change what is computed; the plain evaluation agrees with the packed one
        lists = to_lists(P, L)
        want = [v for v in run_plain(lists, len(lists) - 1, [x.astype(np.int64) for x in X])]
        for step in range(20):
            r = abstract(lists, rng, bool(step % 2))
            if r:
                got = run_plain(r[0], len(r[0]) - 1, [x.astype(np.int64) for x in X])
                assert all((a == b).all() for a, b in zip(got, want))
                same('abstract', total(from_lists(r[0]), L, D), from_lists(r[0]), X, Y)
                seen['places turned into calls'] = seen.get('places turned into calls', 0) + r[1]
                b = len(r[0]) - 1
                back = inline(r[0], b, {i for i, x in enumerate(r[0][b][1]) if x[0] >= 16})
                got = run_plain(back, b, [x.astype(np.int64) for x in X])
                assert all((a == b).all() for a, b in zip(got, want))
                if fits(back):
                    same('inline', total(from_lists(back), L, D), from_lists(back), X, Y)
    for name, examples in (('add4', 200), ('sum3', 300), ('sum4', 300), ('mul4', 200), ('nested', 300), *((f'{a}_{b}', 200) for a in ('single', 'pairs') for b in 'ABC')):
        X, Y, T, prog = task(name, 3, examples)
        assert all(v == (0, 0) for v in errors(prog, {**T, 'learn': (X, Y)}).values()), name
        P = from_lists(prog)
        same('known solutions', score(prog, make_data(X, Y))[0], P, X, Y)
        # with real repetition: abstraction in the program without definitions, then all moves on the result
        flat = prog
        for d in range(len(prog) - 2, -1, -1):
            flat = inline(flat, len(prog) - 1, {i for i, x in enumerate(flat[-1][1]) if x[0] == 16 + d})
        flat = [flat[-1]]
        x = [v.astype(np.int64) for v in X]
        D = make_data(X, Y)
        L, now = new_work(D), 0
        for step in range(40):
            r = abstract(flat, rng, True)
            if r and fits(r[0]):
                assert (np.array(run_plain(r[0], len(r[0]) - 1, x)) == Y).all(), name
                same('abstract, repeated pieces', total(from_lists(r[0]), L, D), from_lists(r[0]), X, Y)
                seen['their places'] = seen.get('their places', 0) + r[1]
                if step % 3 == 0 and len(r[0]) < 6:
                    flat = r[0]
        P = from_lists(prog)
        now = total(P, L, D)
        for step in range(3):
            now = sweep(P, L, D, 4., now, True, True, 1, np.zeros(10, np.int64))
            same('whole sweep, from known solutions', now, P, X, Y)
            now = structure_moves(P, L, D, 4., now, rng, 'nested', 0, 10, np.zeros(10, np.int64))
            same('structure moves, from known solutions', now, P, X, Y)
    # definitions from before cost nothing and stay as they are
    for which in 'ABC':
        X, Y, _, prog = task('pairs_' + which, 3, 60)
        D = make_data(X, Y)
        L = new_work(D)
        P = from_lists(prog[:2] + [[len(X), [], [ZERO] * len(Y)]], 2)
        now = total(P, L, D)
        for step in range(12):
            now = sweep(P, L, D, 4., now, True, True, 1, np.zeros(10, np.int64))
            now = structure_moves(P, L, D, 4., now, rng, 'nested', 2, 6, np.zeros(10, np.int64))
            same('with a library', now, P, X, Y)
        r = to_lists(P, L)
        assert r[:2] == from_to(prog, L, 2)
        same('with a library, without what is not needed', total(from_lists(r, 2), L, D), from_lists(r, 2), X, Y)
    # the opponent: what it claims about its answers is what its program does
    for name in ('add4', 'sum3', 'nested', 'pairs_A'):
        X, Y, _, prog = task(name, 3, 200)
        D = make_data(X, Y)
        library = prog[:-1]
        for lib in ([], library[:1], library):
            r, wrong_, _ = explore(D, len(X), len(Y), lib, {}, 2.)
            assert ((np.array(run_plain(r, len(r) - 1, [x.astype(np.int64) for x in X])) != Y).sum(1) == wrong_).all(), name
            same('enumerated programs', total(from_lists(r), new_work(D), D), from_lists(r), X, Y)
        for chain in (False, True):
            r, z, _ = enumerate_and_compress(D, len(X), len(Y), 5, 0, chain)
            same('enumerated and compressed', z, from_lists(r), X, Y)
    # left-out pairs: new functions, all operations shown in both places
    for which in 'ABC':
        for seed in range(30):
            left, (n, m, ops) = left_out(which, seed), SETS[which]
            v = [(x, y) for x in range(1 << n) for y in range(1 << m)]
            F = [[tuple(ops[g](ops[f](x, y), y) for x, y in v) for g in range(4)] for f in range(4)]
            shown = [(f, g) for f in range(4) for g in range(4) if g != left[f]]
            assert not any(F[f][left[f]] == F[a][b] for f in range(4) for a, b in shown)
            assert {f for f, g in shown} == {g for f, g in shown} == {0, 1, 2, 3}
            seen['left-out pairs that are new functions'] = seen.get('left-out pairs that are new functions', 0) + 4
    # One middle block is a call, the others are plain gates. Always exact, and mostly all are found
    # again. Sometimes a call that fits only one of two answers comes first and is in the way
    X, Y, _, prog = task('nested', 3, 300)
    half, all_found = inline(inline(prog, 1, {0, 1, 2}), 2, {1, 2, 3, 4, 5}), 0
    D = make_data(X, Y)
    L = new_work(D)
    for seed in range(40):
        seed_random(seed)
        P = from_lists(half)
        now = move_fit(P, L, D, MAIN, 1, 0., total(P, L, D), 1000)
        same('calls fitted, five known places', now, P, X, Y)
        all_found += [k for k, _ in to_lists(P, L)[-1][1]] == [16] * 6
    print('all five places found:', all_found, 'of 40')
    assert all_found >= 30
    for k, v in seen.items():
        print(f'{v:6d} {k}')
    print('all equal')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['check', 'run'])
    p.add_argument('task', nargs='?')
    p.add_argument('seed', type=int, nargs='?')
    p.add_argument('--examples', type=int, default=300)
    p.add_argument('--arm', default='nested', choices=['nested', 'flat', 'none', 'enumerate', 'chain'])
    p.add_argument('--seconds', type=float, default=120)
    p.add_argument('--heat', type=float, default=4.)
    p.add_argument('--cycles', type=int, default=2)
    p.add_argument('--spare', type=int, default=15, help='unread random items in main')
    p.add_argument('--start', default='empty', choices=['empty', 'known'])
    p.add_argument('--library', type=int, default=0, help='first learn the single operations from so many examples')
    p.add_argument('--price', type=float, default=1., help='of the length while learning; reported totals have price 1')
    p.add_argument('--show', action='store_true')
    p.add_argument('--save', default='')
    a = p.parse_args()
    if a.what == 'check':
        return check()
    warm()
    X, Y, T, prog = task(a.task, a.seed, a.examples)
    D = make_data(X, Y)
    start, lib, first = None, 0, ''
    if a.library:
        X1, Y1, T1, _ = task(a.task.replace('pairs', 'single'), a.seed, a.library)
        r, z, _ = learn(make_data(X1, Y1), len(X1), len(Y1), a.seconds, a.seed, a.arm, heat=a.heat, cycles=a.cycles, spare=a.spare)
        lib = len(r)
        start = r + [[len(X), [], [ZERO] * len(Y)]]
        first = f' first total {z:.1f} new ' + '%.2f' % errors(r, T1).get('new', (0, 0))[0]
    if a.start == 'known':
        start = prog
        if a.arm != 'nested':  # everything goes into main, except the lowest definition for flat
            for d in range(len(prog) - 2, 0 if a.arm == 'flat' else -1, -1):
                start = inline(start, len(prog) - 1, {i for i, x in enumerate(start[-1][1]) if x[0] == 16 + d})
    if a.arm in ('enumerate', 'chain'):
        enumerate_and_compress(D, len(X), len(Y), .5, 0)  # loads or compiles
        r, z, log = enumerate_and_compress(D, len(X), len(Y), a.seconds, a.seed, a.arm == 'chain', a.show)
    else:
        r, z, log = learn(D, len(X), len(Y), a.seconds, a.seed, a.arm, start, lib, a.heat, a.cycles, spare=a.spare, report=50 if a.show else None, price=a.price)
    z, size = score(r, D, lib)
    e = errors(r, T)
    known = score(prog, D)
    main_calls = [k - 16 for k, _ in r[-1][1] if k >= 16]
    if a.show:
        print(text(r))
    if a.save:
        with open(a.save, 'ab') as f:
            pickle.dump((vars(a), r, z), f)
    print(f'total {z:.1f} length {size:.1f} loss {z - size - len(Y) * D.LF[0]:.1f} known {known[0]:.1f} ' + ' '.join(f'{k} {v[0]:.2f} {v[1]:.2f}' for k, v in e.items()) +
          f' defs {len(r) - 1 - lib} depth {depth(r)} calls {len(main_calls)} gates {sum(k < 16 for b in r[lib:] for k, _ in b[1])}{first} moves {",".join(map(str, log))}')


if __name__ == '__main__':
    import compose  # compiled code is kept under the name of the module
    compose.main()
