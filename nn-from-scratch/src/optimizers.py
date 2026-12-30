import numpy as np


class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, param, grad):
        param -= self.lr * grad


class Adam:  # Adaptive moment estimation
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.t = 0
        self.m, self.v = {}, {}

    def step(self, param, id, gradient):
        self.t += 1
        if id not in self.m:
            self.m[id], self.v[id] = np.zeros_like(param), np.zeros_like(param)
        self.m[id] = self.beta1 * self.m[id] + (1 - self.beta1) * gradient
        self.v[id] = self.beta2 * self.v[id] + (1 - self.beta2) * gradient**2
        m_hat = self.m[id] / (1 - self.beta1**self.t)
        v_hat = self.v[id] / (1 - self.beta2**self.t)
        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
