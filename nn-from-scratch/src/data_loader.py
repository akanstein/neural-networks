import numpy as np


def load_data(path: str):
    raw = np.loadtxt(path, delimiter=",")
    X, y = raw[:, :-1], raw[:, -1]

    X = (X - X.mean(axis=0)) / X.std(axis=0)

    # One hot encode labels
    classes = int(y.max()) + 1
    Y = np.eye(classes)[y.astype(int)]
    return X, Y


def training_split(X, Y, test_frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    cut = int(len(X) * (1 - test_frac))
    return X[idx[:cut]], Y[idx[:cut]], X[idx[cut:]], Y[idx[cut:]]
