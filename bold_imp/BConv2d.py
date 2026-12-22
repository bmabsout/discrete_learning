import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import StepLR
from torch import Tensor , autograd
from typing import Any , List , Optional , Callable
from vgg import VGG

# Me trying to implement the Conv2d layer with XOR operation as in BOLD
#
# The replacement is simple: instead of multiplying the weights with the input, we XOR them
# Both the input and the weights are boolean, stored as floats (0 or 1)
class XORConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=False):
        super(XORConv2d, self).__init__()
        assert bias == False, "Bias is not supported yet. It's one boolean value anyway, don't think it is a big deal."
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        
        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels, *self.kernel_size)
        )
        
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
            
        # Initialize parameters
        self.reset_parameters()
        
    def reset_parameters(self):
        # initialize the weights with either 0 or 1 in float
        binary_values = torch.randint(0, 2, self.weight.shape, dtype=torch.float)
        self.weight.data = binary_values

        if self.bias is not None:
            raise NotImplementedError("Bias is not supported yet. It's one boolean value anyway, don't think it is a big deal.")
            
    def forward(self, x):
        return xor_conv2d(x, self.weight, self.stride, self.padding, self.dilation)

def xor_conv2d(X, W, stride=1, padding=0, dilation=1):
    """
    2D convolution with XOR in place of multiplication: each output counts the
    TRUEs of xor(x, w) over the patch, the same semantics as XORLinear.

    X: (batch_size, in_channels, height, width), values in {0, 1}
    W: (out_channels, in_channels, kernel_height, kernel_width), values in {0, 1}

    With F -> 0 and T -> 1, xor(x, w) = x + w - 2xw = x * (1 - 2w) + w, so the
    count is an ordinary convolution with the weights (1 - 2W), plus sum(W).
    Padded positions count as F.

    Autograd then gives the Boolean variations directly:
    - delta(Loss)/delta(X) aggregates Z * (1 - 2W)
    - delta(Loss)/delta(W) aggregates Z * (1 - 2X)
    """
    count = F.conv2d(X, 1 - 2 * W, stride=stride, padding=padding, dilation=dilation)
    return count + W.sum(dim=(1, 2, 3)).view(1, -1, 1, 1)


class ActvFunctionWithThresh(autograd.Function):
    @staticmethod
    def forward(ctx, X, sup):
        ctx.save_for_backward(X)
        ctx.sup = sup

        S = torch.ge(X,sup // 2).float()
        return S

    @staticmethod
    def backward(ctx, Z):
        X, = ctx.saved_tensors
        sup = ctx.sup
        dist = torch.abs(X - sup // 2)
        alpha = torch.pi / (2 * (3 * sup) ** 0.5)
        G_X = 1 - torch.tanh(alpha * dist)**2
        G_X = Z * G_X        
        return G_X, None
        
class BoolActvWithThresh(nn.Module):
    def __init__(self, sup):
        super().__init__()
        self.sup = sup
        
    def forward(self, X) :
        return ActvFunctionWithThresh.apply(X, self.sup)

def test_forward():
    # Test the forward pass of the XORConv2d layer
    # (in_channels, out_channels, kernel_size)
    xor_conv = XORConv2d(2, 1, 3)
    print('W:')
    print(xor_conv.weight)

    # Create a random input
    input = torch.randint(low=0, high=2, size=(1, 2, 5, 5)).float()
    print('input')
    print(input)
    output = xor_conv(input)
    print('output')
    print(output)

# some local test
if __name__ == "__main__":
    # Test the XORConv2d layer
    # xor_conv = XORConv2d(3, 4, 3)
    # print(xor_conv.weight)
    # print(xor_conv.weight.shape)

    test_forward()