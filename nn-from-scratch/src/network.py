from .optimizers import Adam


class Network:
    def __init__(self):
        self.layers = []

    def add(self, layer):
        self.layers.append(layer)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, d_out):
        for layer in reversed(self.layers):
            d_out = layer.backward(d_out)

    def train_step(self, x, y, loss_fn, optimizer: Adam):
        pred = self.forward(x)
        loss = loss_fn(pred, y)
        gradient = loss.gradien_fn(pred, y)
        self.backward(gradient)
        for i, layer in enumerate(self.layers):
            if hasattr(layer, "W"):
                optimizer.step(i, layer.W, layer.dW)
                optimizer.step(i + 1e9, layer.b, layer.db)
        return loss
