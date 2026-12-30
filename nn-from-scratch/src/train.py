from .optimizers import Adam
from .network import Network
import numpy as np
from .losses import cross_entropy_loss as ce


def train(
    net: Network, X_train, Y_train, X_val, Y_val, epochs=100, batch_size=32, lr=1e-3
):
    optimizer = Adam(lr)
    for epoch in range(epochs):
        perm = np.random.permutation(len(X_train))
        total = 0
        for i in range(0, len(X_train), batch_size):
            idx = perm[i : i + batch_size]
            total += net.train_step(X_train[idx], Y_train[idx], ce, optimizer)
        val_pred = net.forward(X_val)
        acc = np.mean(np.argmax(val_pred, 1) == np.argmax(Y_val, 1))
        print(f"epoch {epoch}: loss {total:.4f} | val acc {acc:.3f}")
