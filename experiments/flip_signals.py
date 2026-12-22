"""
What is a good "should this weight flip?" signal for a Boolean hidden layer?

Network: 784 -> H Boolean threshold units -> 10 XOR counts, weights in {0, 1}.
Flipping a first-layer weight moves one pre-activation s by d = +1 or -1, and
matters only if s crosses the threshold. A signal has two independent parts:

  window  how much a move of s by d counts, given the distance to the threshold
            exact    1 if this single flip crosses the threshold, else 0
            <sigma>  Gaussian of that width: the chance that d tips the unit if
                     other flips move s by about sigma at the same time
            tanh     the window used in bold_imp (BoolActvWithThresh)
  slope   the loss change when the hidden unit itself flips
            grad     backprop (first order)
            diff     recompute the loss with the unit flipped (exact)

How many weights flip per step is set by --rule and --ratio:
            prob     flip probability proportional to the signal, scaled so that a
                     fraction --ratio flips on average (bold_opt.py on the
                     false-as-minus-one branch)
            top      exactly the strongest fraction --ratio flips
            accum    accumulate, flip past a threshold (BooleanOptimizer, uses --lr)

  python flip_signals.py predict
  python flip_signals.py batch      signal quality against batch size
  python flip_signals.py train --window 8 --rule prob --ratio 0.001
"""
import argparse
import math
import torch
import torch.nn.functional as F
from torchvision import datasets


def load(root):
    train, test = datasets.MNIST(root, train=True, download=True), datasets.MNIST(root, train=False)
    binarize = lambda d: (d.data.reshape(-1, 784) > 127).float()
    X, Y = binarize(train), train.targets
    # The last 10k training images are for choosing settings, the test set is not
    return (X[:50000], Y[:50000]), (X[50000:], Y[50000:]), (binarize(test), test.targets)


def xor_count(X, W):
    return X @ (1 - 2 * W).t() + W.sum(1)


class Net:
    def __init__(self, hidden, inputs=784, classes=10):
        self.W1 = torch.randint(0, 2, (hidden, inputs)).float()
        self.W2 = torch.randint(0, 2, (classes, hidden)).float()
        self.T = inputs // 2
        self.scale = hidden ** -0.5

    def forward(self, X):
        S = xor_count(X, self.W1)
        H = (S >= self.T).float()
        return S, H, xor_count(H, self.W2) * self.scale

    def accuracy(self, X, Y):
        return (self.forward(X)[2].argmax(1) == Y).float().mean().item()


def window_fn(name, S, T):
    u = S - T + 0.5  # the threshold lies halfway between T-1 and T
    if name == 'tanh':
        return 1 - torch.tanh(math.pi / (2 * (3 * 2 * T) ** 0.5) * (S - T)) ** 2
    sigma = float(name)
    return torch.exp(-u ** 2 / (2 * sigma ** 2)) / (sigma * (2 * math.pi) ** 0.5)


def slope(net, H, out, Y, kind):
    """Loss change per unit increase of each hidden value, shape (batch, hidden)"""
    column = (1 - 2 * net.W2) * net.scale  # effect of h: 0 -> 1 on each logit
    if kind == 'grad':
        return (F.softmax(out, 1) - F.one_hot(Y, 10)) @ column
    step = 1 - 2 * H
    flipped = out[:, None, :] + step[:, :, None] * column.t()[None]
    loss = lambda o, y: torch.logsumexp(o, -1) - o.gather(-1, y).squeeze(-1)
    new = loss(flipped, Y[:, None, None].expand(-1, H.shape[1], 1))
    return (new - loss(out, Y[:, None])[:, None]) * step


def predicted_change(net, X, Y, window, kind):
    """Predicted change of the mean loss for flipping each weight, per layer"""
    S, H, out = net.forward(X)
    D, n = slope(net, H, out, Y, kind), len(X)
    sign_x, sign_w = 1 - 2 * X, 1 - 2 * net.W1  # a flip moves s by sign_x * sign_w
    if window == 'exact':
        up, down = (S == net.T - 1) * D, (S == net.T) * D  # crossed by d=+1 / d=-1
        # d=+1 changes the loss by up, d=-1 by -down
        P1 = 0.5 * ((up - down).sum(0)[:, None] + sign_w * ((up + down).t() @ sign_x)) / n
    else:
        P1 = sign_w * ((window_fn(window, S, net.T) * D).t() @ sign_x) / n
    g = (F.softmax(out, 1) - F.one_hot(Y, 10)) * net.scale
    P2 = (1 - 2 * net.W2) * (g.t() @ (1 - 2 * H)) / n
    return P1, P2


def choose_flips(gain, rule, ratio):
    """gain: how much each flip is expected to help. Only positive gains can flip"""
    gain = gain.clamp(min=0)
    if rule == 'prob':
        return torch.rand_like(gain) < ratio * gain / gain.mean().clamp(min=1e-30)
    k = max(1, round(ratio * gain.numel()))
    flip = torch.zeros_like(gain, dtype=torch.bool)
    flip.view(-1)[gain.view(-1).topk(k).indices] = True
    return flip & (gain > 0)


def train(net, data, args, epochs, batch=64, log=None):
    X, Y = data
    weights = (net.W1, net.W2)
    M, keep = [torch.zeros_like(W) for W in weights], [0., 0.]
    steps, step, flips = epochs * math.ceil(len(X) / batch), 0, 0
    for epoch in range(epochs):
        for idx in torch.randperm(len(X)).split(batch):
            P = predicted_change(net, X[idx], Y[idx], args.window, args.slope)
            ratio = args.ratio * (1 - step / steps if args.decay else 1)
            for i, W in enumerate(weights):
                if args.rule == 'accum':
                    M[i] = keep[i] * M[i] + (args.lr, args.lr_out)[i] * P[i]
                    flip = M[i] <= -1
                    keep[i] = 1 - flip.float().mean().item()
                else:
                    M[i] = args.momentum * M[i] + P[i]
                    flip = choose_flips(-M[i], args.rule, ratio)
                W[flip] = 1 - W[flip]
                M[i][flip] = 0
                if i == 0:
                    flips += flip.sum().item()
            step += 1
        if log:
            log(epoch + 1, flips / step / net.W1.numel())


def flip_effect(net, X, Y, units, sets):
    """True loss change when the weights in sets[k] of units[k] flip together"""
    S, H, out = net.forward(X)
    base, res = F.cross_entropy(out, Y), []
    for j, idx in zip(units, sets):
        s = S[:, j] + ((1 - 2 * X[:, idx]) * (1 - 2 * net.W1[j, idx])).sum(1)
        dh = (s >= net.T).float() - H[:, j]
        o = out + dh[:, None] * ((1 - 2 * net.W2[:, j]) * net.scale)[None]
        res.append(F.cross_entropy(o, Y) - base)
    return torch.stack(res)


def corr(a, b):
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def predict(args, data, val):
    net = Net(args.hidden)
    train(net, data, args, 1)
    print(f'validation accuracy {net.accuracy(*val):.3f}')
    X, Y = val
    windows = ['exact', '1', '2', '4', '8', '16', 'tanh']
    sizes = [1, 4, 16, 64, 256]
    probes = []
    for m in sizes:
        units = torch.randint(0, args.hidden, (args.probes,)).tolist()
        sets = [torch.randperm(784)[:m] for _ in units]
        probes.append((units, sets, flip_effect(net, X, Y, units, sets)))
    print('\nCorrelation with the true loss change on 10k images, when m weights of')
    print('one unit flip together. Left: signal from the same 10k. Right: from 64.')
    print(f"{'window':>6} {'slope':>5} | " + ' '.join(f'm={m:<4}' for m in sizes) + ' | '
          + ' '.join(f'm={m:<4}' for m in sizes))
    batches = [torch.randperm(len(data[0]))[:64] for _ in range(10)]
    for w in windows:
        for kind in ('grad', 'diff'):
            row = []
            full = predicted_change(net, X[:10000], Y[:10000], w, kind)[0]
            small = [predicted_change(net, data[0][b], data[1][b], w, kind)[0] for b in batches]
            for signals in ([full], small):
                for units, sets, true in probes:
                    row.append(sum(corr(torch.stack([P[j, i].sum() for j, i in zip(units, sets)]), true)
                                   for P in signals) / len(signals))
            k = len(sizes)
            print(f'{w:>6} {kind:>5} | ' + ' '.join(f'{r:6.2f}' for r in row[:k]) + ' | '
                  + ' '.join(f'{r:6.2f}' for r in row[k:]), flush=True)


def batch_size(args, data, val):
    """How well does a signal from B images predict single flips on unseen images?"""
    net = Net(args.hidden)
    train(net, data, args, 1)
    units = torch.randint(0, args.hidden, (args.probes * 5,)).tolist()
    index = torch.randint(0, 784, (len(units),))
    true = flip_effect(net, *val, units, [i[None] for i in index])
    sizes = [64, 512, 4096, 40000]
    print(f'validation accuracy {net.accuracy(*val):.3f}. Correlation of the signal from B training images')
    print('with the true effect of single flips on 10k other images')
    print(f"{'window':>8} " + ' '.join(f'B={b:<6}' for b in sizes))
    for w in ('exact', '1', '2', '4', '8', '16'):
        row = []
        for b in sizes:
            draws = []
            for _ in range(20 if b <= 512 else 3):
                P = 0
                for part in torch.randperm(len(data[0]))[:b].split(1000):
                    P = P + len(part) * predicted_change(net, data[0][part], data[1][part], w, 'diff')[0]
                draws.append(corr(P[units, index], true))
            row.append(sum(draws) / len(draws))
        print(f'{w:>8} ' + ' '.join(f'{r:8.2f}' for r in row), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['predict', 'batch', 'train'])
    p.add_argument('--window', default='8')
    p.add_argument('--slope', default='grad', choices=['grad', 'diff'])
    p.add_argument('--rule', default='prob', choices=['prob', 'top', 'accum'])
    p.add_argument('--ratio', type=float, default=0.001, help='fraction of weights to flip per step')
    p.add_argument('--decay', action='store_true', help='shrink the ratio linearly to 0')
    p.add_argument('--momentum', type=float, default=0.9)
    p.add_argument('--lr', type=float, default=1.)
    p.add_argument('--lr-out', type=float, default=20.)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--probes', type=int, default=300)
    p.add_argument('--test', action='store_true', help='also report test accuracy')
    p.add_argument('--data', default='../data')
    args = p.parse_args()
    torch.manual_seed(args.seed)
    data, val, test = load(args.data)
    if args.mode == 'predict':
        return predict(args, data, val)
    if args.mode == 'batch':
        return batch_size(args, data, val)
    net, history, rate = Net(args.hidden), [], []
    train(net, data, args, args.epochs,
          log=lambda e, f: history.append(f'{100 * net.accuracy(*val):.1f}') or rate.append(f))
    knob = f'lr={args.lr:g}/{args.lr_out:g}' if args.rule == 'accum' else f'ratio={args.ratio:g}' + ' decay' * args.decay
    line = (f'window={args.window} slope={args.slope} rule={args.rule} {knob} momentum={args.momentum:g} hidden={args.hidden} '
            f'seed={args.seed} flipped={100 * rate[-1]:.3f}% val: ' + ' '.join(history))
    print(line + (f' | test {100 * net.accuracy(*test):.1f}' if args.test else ''), flush=True)


if __name__ == '__main__':
    main()
