import numpy as np


def mse_loss(pred, y):
    return np.mean((pred - y) ** 2)


def mse_gradient(pred, y):
    return 2 * (pred - y) / len(y)


def cross_entropy_loss(pred, y):  # pred = softmax output
    eps = 1e-12
    return -np.mean(np.sum(y * np.log(pred + eps)), axis=0)


def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy_gradient(pred, y):  # pred already soft maxed
    return (pred - y) / len(y)
