from src.data_loader import load_data, training_split
from src.network import Network
from src.losses import cross_entropy_loss, cross_entropy_gradient, softmax
from src.layers import Dense
from src.activation import ReLU
from src.train import train

X, Y = load_data("data/mnist_test.csv")
x_train, y_train, x_eval, y_eval = training_split(X, Y)

net = Network()
net.add(Dense(X.shape[1], 64))
net.add(ReLU())
net.add(Dense(64, 32))
net.add(ReLU())
net.add(Dense(32, Y.shape[1]))


def loss_fn(pred, y):
    return cross_entropy_loss(softmax(pred), y)


loss_fn.grad_fn = lambda p, y: cross_entropy_gradient(softmax(p), y)

train(x_train, y_train, x_eval, y_eval)
