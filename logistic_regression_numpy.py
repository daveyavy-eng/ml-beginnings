import numpy as np

LEARNING_RATE = 0.1
MAX_ITERATIONS = 10000


def predict_function(x_1, x_2, weight1, weight2, bias):

    prediction = (weight1 * x_1) + (weight2 * x_2) + bias

    sigmoid = 1 / (1 + np.exp(-prediction))

    return sigmoid


def binary_cross_entropy(x_values, y_labels, pred_probability):

    n = len(x_values)

    loss = (-1 / n) * np.sum(((y_labels * np.log(pred_probability)) + ((1 - y_labels) * np.log(1 - pred_probability))))

    return loss

def gradient_descent(x1, x2, y_labels, pred_probability):

    n = len(x1)

    grad_w1 = (1 / n) * np.sum((pred_probability - y_labels) * x1)

    grad_w2 = (1 / n) * np.sum((pred_probability - y_labels) * x2)

    grad_b = (1 / n) * np.sum(pred_probability - y_labels)

    return grad_w1, grad_w2, grad_b


weight1 = 0
weight2 = 0
bias = 0

x1 = np.array([1, 2, 3, 5, 3, 4, 2, 1, 5, 4])
x2 = np.array([3, 2, 4, 5, 1, 4, 3, 2, 1, 5])

true_y = (x1 + x2 > 6).astype(int)

iterations = 0
while iterations < MAX_ITERATIONS:

    iterations += 1

    predicted_values = predict_function(x1, x2, weight1, weight2, bias)

    grad_w1, grad_w2, grad_b = gradient_descent(x1, x2, true_y, predicted_values)

    weight1 = weight1 - grad_w1 * LEARNING_RATE
    weight2 = weight2 - grad_w2 * LEARNING_RATE
    bias = bias - grad_b * LEARNING_RATE

    BCE = binary_cross_entropy(x1, true_y, predicted_values)
    
    if iterations % 1000 == 0:
        print(f"weight 1: {weight1}, weight 2: {weight2}, bias: {bias}, BCE: {BCE}")

predicted_y = (predicted_values > 0.5).astype(int)
