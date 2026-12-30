import numpy as np


def relu(x):
    return np.maximum(0, x)


def relu_deriv(x):
    return (x > 0).astype(float)


class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return np.maximum(0, x)

    def backward(self, d_out):
        return d_out * self.mask


class Sigmoid:
    def forward(self, s):
        self.s = s
        return 1 / (1 + np.exp(-s))

    def backward(self, d_out):
        return d_out * self.s * (1 - self.s)
