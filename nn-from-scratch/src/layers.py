import numpy as np


class Dense:
    def __init__(self, in_features, out_features):
        self.W = np.random.randn(in_features, out_features) * np.sqrt(2.0 / in_features)
        self.b = np.zeros((1, out_features))

    def forward(self, x):
        self.x_cache = x
        return x @ self.W + self.b

    def backward(self, d_out):
        # gradient w.r.t weights, bias and input side
        self.dW = self.x_cache.T @ d_out
        self.db = d_out.sum(axis=0, keepdims=True)
        d_in = d_out @ self.W.T
        return d_in
