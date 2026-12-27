import numpy as np


def forward_propagation(W, X, B, V, C):

    z = W @ X + B
    h = np.tanh(z)

    z3 = V @ h + C

    return h, z3


def predict_function(prediction):

    sigmoid = 1 / (1 + np.exp(-prediction))

    return sigmoid


x1 = 1
x2 = 0
x = np.array([x1, x2])

w1 = np.array([2, -1])
w2 = np.array([-1, 2])
w = np.vstack((w1, w2))

b1 = -1
b2 = 0
b = np.array([b1, b2]) 

v1 = 2
v2 = -1
v = np.array([v1, v2])
c = 0.5

hidden, weighted_sum = forward_propagation(w, x, b, v, c)
print(weighted_sum)
print(hidden)
prediction = predict_function(weighted_sum)
print(prediction)
