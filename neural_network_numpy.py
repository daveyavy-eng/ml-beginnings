import numpy as np


def forward_propagation(x1, x2, w1, w2, b1, b2, v1, v2, c):

    z1 = (w1[0] * x1) + (w1[1] * x2) + b1
    h1 = np.tanh(z1) 

    z2 = (w2[0] * x1) + (w2[1] * x2) + b2
    h2 = np.tanh(z2)

    z3 = (v1 * h1) + (v2 * h2) + c

    return h1, h2, z3


def predict_function(prediction):

    sigmoid = 1 / (1 + np.exp(-prediction))

    return sigmoid


x1 = 1
x2 = 0

w1 = np.array([2, -1])
w2 = np.array([-1, 2])

b1 = -1
b2 = 0

v1 = 2
v2 = -1
c = 0.5

hidden1, hidden2, weighted_sum = forward_propagation(x1, x2, w1, w2, b1, b2, v1, v2, c)
print(weighted_sum)
print(hidden1)
print(hidden2)
prediction = predict_function(weighted_sum)
print(prediction)
