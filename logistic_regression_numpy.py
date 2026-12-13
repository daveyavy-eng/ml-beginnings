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


def calculate_accuracy(true_y, predicted_y): 

    nr_of_preds = len(true_y)
    correct = np.sum(true_y == predicted_y)
    accuracy = correct / nr_of_preds

    return accuracy


weight1 = 0
weight2 = 0
bias = 0

np.random.seed(51)

x1 = np.repeat([1,2,3,4,5,6,7,8,9,10], 10)
x2 = np.tile([1,2,3,4,5,6,7,8,9,10], 10)

indices = np.random.permutation(100)
x1 = x1[indices]
x2 = x2[indices]

true_y = (x1 + x2 > 6).astype(int)

train_x1 = x1[:60]
train_x2 = x2[:60]
train_true_y = true_y[:60]

validate_x1 = x1[60:80]
validate_x2 = x2[60:80]
validate_true_y = true_y[60:80]


iterations = 0
while iterations < MAX_ITERATIONS:

    iterations += 1

    predicted_values = predict_function(train_x1, train_x2, weight1, weight2, bias)

    BCE = binary_cross_entropy(train_x1, train_true_y, predicted_values)

    grad_w1, grad_w2, grad_b = gradient_descent(train_x1, train_x2, train_true_y, predicted_values)

    weight1 = weight1 - grad_w1 * LEARNING_RATE
    weight2 = weight2 - grad_w2 * LEARNING_RATE
    bias = bias - grad_b * LEARNING_RATE

    if iterations % 1000 == 0:
        print(f"weight 1: {weight1}, weight 2: {weight2}, bias: {bias}, BCE: {BCE}")

predicted_y = (predicted_values > 0.5).astype(int)
accuracy = calculate_accuracy(train_true_y, predicted_y)
print(f"Accuracy: {accuracy:.2%}")

test_x1 = x1[80:100]
test_x2 = x2[80:100]
test_true_y = true_y[80:100]

testing = predict_function(test_x1, test_x2, weight1, weight2, bias)

true_test_y = (test_x1 + test_x2 > 6).astype(int)
predict_test_y = (testing > 0.5).astype(int)

accuracy = calculate_accuracy(true_test_y, predict_test_y)
print(f"Accuracy: {accuracy:.2%}")
