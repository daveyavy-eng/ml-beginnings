import numpy as np


def predict_function(x_1, x_2, weight1, weight2, bias):

    prediction = (weight1 * x_1) + (weight2 * x_2) + bias

    sigmoid = 1 / (1 + np.exp(-prediction))

    return sigmoid

weight1 = 1
weight2 = 1
bias = -6

x1 = np.array([1, 2, 3, 5, 3, 4, 2, 1, 5, 4])
x2 = np.array([3, 2, 4, 5, 1, 4, 3, 2, 1, 5])

y = (x1 + x2 > 6).astype(int)
print(y)

predicted_values = predict_function(x1, x2, weight1, weight2, bias)

print(predicted_values)