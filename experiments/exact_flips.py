"""
The exact loss change of every single weight flip, without trying each flip.

Two facts about a Boolean threshold neuron with sum s and threshold T:
  1. A weight acts on the loss only through its own neuron. So all weights of a
     neuron share one number per image: the loss change if the neuron flips.
  2. One weight flip moves s by 1. So that number is only needed on images where
     s is T-1 or T, which is rare (about 1/sqrt(inputs) of the time).

So: collect the (image, neuron) pairs that sit on their threshold, flip those
neurons, and push the integer changes forward. Paths that meet again are added
up before the threshold test, so reconvergence is handled exactly. One matrix
product per layer then turns the results into a value for every weight.

  python exact_flips.py        check against brute force, then time it
"""
import time
import torch
import torch.nn.functional as F


def random_bits(*shape):
    return torch.randint(0, 2, shape).to(torch.get_default_dtype())


def xor_count(X, W):
    return X @ (1 - 2 * W).t() + W.sum(1)


class DeepNet:
    """Boolean threshold layers, then XOR counts scaled into logits"""
    def __init__(self, sizes):
        self.W = [random_bits(o, i) for i, o in zip(sizes, sizes[1:])]
        self.T = [i // 2 for i in sizes]
        self.scale = sizes[-2] ** -0.5

    def forward(self, X):
        """Inputs and sums of every layer. The last sums times scale are the logits"""
        inputs, sums = [X], []
        for l, W in enumerate(self.W):
            sums.append(xor_count(inputs[-1], W))
            if l < len(self.W) - 1:
                inputs.append((sums[-1] >= self.T[l]).to(X.dtype))
        return inputs, sums

    def loss(self, X, Y):
        return F.cross_entropy(self.forward(X)[1][-1] * self.scale, Y, reduction='none')


def neuron_flip_effect(net, inputs, sums, Y, base, layer, image, unit):
    """Loss change on image[k] when unit[k] of this layer flips, for all k"""
    # The flipped unit moves each sum of the next layer by exactly +1 or -1
    old = inputs[layer + 1][image, unit]
    move = (1 - 2 * old)[:, None] * (1 - 2 * net.W[layer + 1][:, unit].t())
    for l in range(layer + 1, len(net.W) - 1):
        new = (sums[l][image] + move >= net.T[l]).to(move.dtype)
        move = (new - inputs[l + 1][image]) @ (1 - 2 * net.W[l + 1]).t()
    logits = (sums[-1][image] + move) * net.scale
    return F.cross_entropy(logits, Y[image], reduction='none') - base[image]


def spread_to_weights(X, W, up, down):
    """
    up / down (images, units): loss change if the sum moves by +1 / -1.
    A weight flip moves it by d = (1-2x)(1-2w), so pick up or down by the sign.
    """
    both, diff = (up + down).sum(0), up - down
    return 0.5 * (both[:, None] + (1 - 2 * W) * (diff.t() @ (1 - 2 * X))) / len(X)


def exact_flip_effects(net, X, Y):
    """Change of the mean loss for flipping each weight alone, one tensor per layer"""
    inputs, sums = net.forward(X)
    base = F.cross_entropy(sums[-1] * net.scale, Y, reduction='none')
    result, pairs = [], 0
    for l, W in enumerate(net.W[:-1]):
        s = sums[l]
        image, unit = ((s == net.T[l] - 1) | (s == net.T[l])).nonzero(as_tuple=True)
        pairs += len(image)
        effect = torch.zeros_like(s)
        effect[image, unit] = neuron_flip_effect(net, inputs, sums, Y, base, l, image, unit)
        below = s < net.T[l]  # below the threshold only a move up matters
        result.append(spread_to_weights(inputs[l], W, effect * below, effect * ~below))
    # Output layer: each weight moves one logit by one step on every image
    logits, k = sums[-1] * net.scale, sums[-1].shape[1]
    moved = [F.cross_entropy((logits[:, None] + sign * net.scale * torch.eye(k)).flatten(0, 1),
                             Y.repeat_interleave(k), reduction='none').view(-1, k) - base[:, None]
             for sign in (1, -1)]
    result.append(spread_to_weights(inputs[-1], net.W[-1], *moved))
    return result, pairs


def brute_force(net, X, Y, layer, index):
    W, (o, i) = net.W[layer], index
    before = net.loss(X, Y).mean()
    W[o, i] = 1 - W[o, i]
    after = net.loss(X, Y).mean()
    W[o, i] = 1 - W[o, i]
    return (after - before).item()


def surrogate_backprop(net, X, Y, sigma=8.):
    """Ordinary backprop with a Gaussian window, as the cost to compare with"""
    inputs, sums = net.forward(X)
    G = (F.softmax(sums[-1] * net.scale, 1) - F.one_hot(Y, sums[-1].shape[1])) * net.scale
    out = []
    for l in range(len(net.W) - 1, -1, -1):
        W = net.W[l]
        out.append((1 - 2 * W) * (G.t() @ (1 - 2 * inputs[l])) / len(X))
        if l:
            u = sums[l - 1] - net.T[l - 1] + 0.5
            G = (G @ (1 - 2 * W)) * torch.exp(-u ** 2 / (2 * sigma ** 2)) / (sigma * 2.5066)
    return out[::-1]


def check():
    torch.set_default_dtype(torch.float64)
    for sizes in ([20, 15, 5], [20, 15, 15, 5], [20, 15, 15, 15, 5], [20, 15, 15, 15, 15, 5]):
        worst, tried, matter = 0., 0, 0
        for _ in range(3):
            net = DeepNet(sizes)
            X, Y = random_bits(16, sizes[0]), torch.randint(0, sizes[-1], (16,))
            effects, _ = exact_flip_effects(net, X, Y)
            for l, E in enumerate(effects):
                for o in range(E.shape[0]):
                    for i in range(E.shape[1]):
                        true = brute_force(net, X, Y, l, (o, i))
                        worst = max(worst, abs(true - E[o, i].item()))
                        tried += 1
                        matter += true != 0
        print(f'{len(sizes) - 1} layers: {tried} flips tried one by one ({matter} change the loss), '
              f'largest disagreement {worst:.1e}')
    torch.set_default_dtype(torch.float32)


def timing():
    clock = lambda f, n=5: min((lambda t: (f(), time.perf_counter() - t)[1])(time.perf_counter()) for _ in range(n))
    print('\nbatch of 64, random weights and inputs')
    for h in (128, 256, 512, 1024):
        for depth in (2, 4):
            sizes = [784] + [h] * (depth - 1) + [10]
            net = DeepNet(sizes)
            X, Y = random_bits(64, 784), torch.randint(0, 10, (64,))
            weights = sum(W.numel() for W in net.W)
            pairs = exact_flip_effects(net, X, Y)[1] / (64 * h * (depth - 1))
            back, exact = clock(lambda: surrogate_backprop(net, X, Y)), clock(lambda: exact_flip_effects(net, X, Y), 3)
            brute = clock(lambda: net.loss(X, Y)) * weights
            print(f'{depth} layers, width {h:4}: {weights:8} weights | on threshold {100 * pairs:4.1f}% | '
                  f'backprop {1e3 * back:6.1f} ms | exact {1e3 * exact:7.1f} ms ({exact / back:5.1f}x) | '
                  f'one by one about {brute:7.0f} s ({brute / exact:.0e}x slower)', flush=True)


if __name__ == '__main__':
    torch.manual_seed(0)
    check()
    timing()
