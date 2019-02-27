import torch
import torch.nn as nn
from torch.autograd import Function

class SignFn(Function):
    """
    Variable Rate Image Compression with Recurrent Neural Networks
    https://arxiv.org/abs/1511.06085
    """

    def __init__(self):
        super().__init__()

    @staticmethod
    def forward(ctx, inp, is_training=True):
        # Apply quantization noise while only training
        if is_training:
            prob = inp.new(inp.size()).uniform_()
            x = inp.clone()
            x[(1 - inp) / 2 <= prob] = 1
            x[(1 - inp) / 2 > prob] = -1
            return x
        else:
            return inp.sign()

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None

class Sign(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return SignFn.apply(x, self.training)
