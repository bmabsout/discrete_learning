"""structure_descent.py on the tasks and splits of bundles.py. --gates is the total with the voting gates, as for B-PAC"""
import argparse, json, os, sys, time
sys.path.insert(0, os.environ.get('REPO', '/home/user/discrete_learning/experiments'))
import numpy as np
import structure_descent as sd
from tasks import arithmetic

p = argparse.ArgumentParser()
p.add_argument('--task', default='square root 10')
p.add_argument('--share', type=float, default=.75)
p.add_argument('--seed', type=int, default=1)
p.add_argument('--gates', type=int, default=640)
p.add_argument('--votes', type=int, default=7)
p.add_argument('--sweeps', type=int, default=100)
p.add_argument('--batch', type=int, default=1024)
p.add_argument('--price', type=float, default=0.)
p.add_argument('--heat', type=float, default=.3)
p.add_argument('--sharp', type=float, default=1.)
p.add_argument('--parallel', type=float, default=0.)
a = p.parse_args()
a.task = a.task.replace('_', ' ')
X, Y, Xt, Yt = arithmetic(a.task, a.share, a.seed)
J = len(Y)
run = lambda K, sweeps: sd.learn(a.task, K, a.votes, sweeps, a.batch, a.price, a.heat, a.sharp, 1, a.seed, a.share, True, a.parallel, True, True)
run(5, 1)
t = time.process_time()
e, sizes, h, took, c = run(a.gates - J * a.votes, a.sweeps)
t = time.process_time() - t
S = sd.predict(tuple(v[0] for v in c), X, a.votes, J)
bad = ((S > 0) != Y) | (S == 0)
assert int(bad.sum()) == int(e[0, 0])
print(json.dumps(dict(test=round(float(e[0, 1]), 2), train=round(100 * float(bad.any(0).mean()), 2), wrong_bits=int(e[0, 0]), cpu=round(t, 1), slots=a.gates, used=int(sizes[0]))))
