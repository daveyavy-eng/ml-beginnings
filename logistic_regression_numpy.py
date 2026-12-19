import numpy as np

LEARNING_RATE = 0.1
MAX_ITERATIONS = 10000
REGULARIZATION_STRENGTH = 0
VALIDATION_DATA_SIZE = 20

def predict_function(x_1, x_2, weight1, weight2, bias):

    prediction = (weight1 * x_1) + (weight2 * x_2) + bias

    sigmoid = 1 / (1 + np.exp(-prediction))

    return sigmoid


def binary_cross_entropy(x_values, y_labels, pred_probability):

    n = len(x_values)

    loss = (-1 / n) * np.sum(((y_labels * np.log(pred_probability)) + ((1 - y_labels) * np.log(1 - pred_probability))))

    return loss


def regularized_loss(x_values, y_labels, pred_probability, weight1, weight2, REGULARIZATION_STRENGTH):

    n = len(x_values)

    loss = (-1 / n) * np.sum(((y_labels * np.log(pred_probability)) + ((1 - y_labels) * np.log(1 - pred_probability)))) + ((REGULARIZATION_STRENGTH / 2) * ((weight1 ** 2) + (weight2 ** 2)))

    return loss


def gradient_descent(x1, x2, y_labels, pred_probability, weight1, weight2, REGULARIZATION_STRENGTH):

    n = len(x1)

    grad_w1 = (1 / n) * np.sum((pred_probability - y_labels) * x1) + (REGULARIZATION_STRENGTH * weight1)

    grad_w2 = (1 / n) * np.sum((pred_probability - y_labels) * x2) + (REGULARIZATION_STRENGTH * weight2)

    grad_b = (1 / n) * np.sum(pred_probability - y_labels)

    return grad_w1, grad_w2, grad_b


def calculate_accuracy(true_y, predicted_y): 

    nr_of_preds = len(true_y)
    correct = np.sum(true_y == predicted_y)
    accuracy = correct / nr_of_preds

    return accuracy

def confusion_matrix(true_y, pred_y):
    TP = np.sum((true_y == 1) & (pred_y == 1))
    TN = np.sum((true_y == 0) & (pred_y == 0))
    FP = np.sum((true_y == 0) & (pred_y == 1))
    FN = np.sum((true_y == 1) & (pred_y == 0))

    return TP, TN, FP, FN

def classification_metrics(TP, TN, FP, FN):

    if TP + FP == 0:
        precision = 0
    else:
        precision = TP / (TP + FP)

    if TP + FN == 0:
        recall = 0
    else:
        recall = TP / (TP + FN)

    if TN + FP == 0:
        specificity = 0
    else:
        specificity = TN / (TN + FP)

    return precision, recall, specificity


weight1 = 0.2
weight2 = 0.6
bias = 0.1

np.random.seed(51)

# Training and Validation data sets.
# x1 = np.repeat([1,2,3,4,5,6,7,8,9,10], 10)
# x2 = np.tile([1,2,3,4,5,6,7,8,9,10], 10)

# indices = np.random.permutation(100)
# x1 = x1[indices]
# x2 = x2[indices]

# true_y = (x1 + x2 > 6).astype(int)

# train_x1 = x1[:60]
# train_x2 = x2[:60]
# train_true_y = true_y[:60]

# validate_x1 = x1[60:80]
# validate_x2 = x2[60:80]
# validate_true_y = true_y[60:80]


train_x1 = np.array([0, 0, 1, 1])
train_x2 = np.array([0, 1, 0, 1])
true_y = np.array([0, 1, 1, 0])

iterations = 0
while iterations < MAX_ITERATIONS:

    iterations += 1

    training_predicted_values = predict_function(train_x1, train_x2, weight1, weight2, bias)
    # validation_predicted_values = predict_function(validate_x1, validate_x2, weight1, weight2, bias)

    grad_w1, grad_w2, grad_b = gradient_descent(train_x1, train_x2, true_y, training_predicted_values, weight1, weight2, REGULARIZATION_STRENGTH)

    weight1 = weight1 - grad_w1 * LEARNING_RATE
    weight2 = weight2 - grad_w2 * LEARNING_RATE
    bias = bias - grad_b * LEARNING_RATE

    if iterations % 1000 == 0:   

        training_predicted_values = predict_function(train_x1, train_x2, weight1, weight2, bias)
        training_BCE = binary_cross_entropy(train_x1, true_y, training_predicted_values)
        # validation_predicted_values = predict_function(validate_x1, validate_x2, weight1, weight2, bias)
        # validation_BCE = binary_cross_entropy(validate_x1, validate_true_y, validation_predicted_values)
        print(f"Predicted training values: {training_predicted_values}")
        print(f"Weight 1: {weight1}, Weight 2: {weight2}, Bias: {bias}, BCE(Training Data): {training_BCE}, BCE(Validation Data): *ADD IT BACK*\n")

# Training Accuracy
training_predicted_values = predict_function(train_x1, train_x2, weight1, weight2, bias) # For greater accuracy
training_BCE = binary_cross_entropy(train_x1, true_y, training_predicted_values)
training_predicted_y = (training_predicted_values > 0.5).astype(int)

maj_baseline = np.mean(true_y)
baseline_array = np.repeat([1], VALIDATION_DATA_SIZE)

if maj_baseline < 0.50:
    baseline_array = np.repeat([0], VALIDATION_DATA_SIZE)
    maj_baseline = 1 - maj_baseline

accuracy = calculate_accuracy(true_y, training_predicted_y)

print(f"BCE(Training Data): {training_BCE}")
print(f"Accuracy(Training): {accuracy:.2%}")
print(f"Accuracy(Baseline): {maj_baseline:.2%}\n")

# # Validation Accuracy
# validation_predicted_values = predict_function(validate_x1, validate_x2, weight1, weight2, bias) # For greater accuracy
# validation_BCE = binary_cross_entropy(validate_x1, validate_true_y, validation_predicted_values)


# # Use when I need to test multiple thresholds.
# # threshold = [0.95, 0.99, 0.999]
# # for i in range(len(threshold)):

# #     print(f"Validation #{i + 1}\nThreshold: {threshold[i]}")
    
# # validation_predicted_y = (validation_predicted_values > threshold[i]).astype(int)

# validation_predicted_y = (validation_predicted_values > 0.5).astype(int)

# maj_baseline = calculate_accuracy(baseline_array, validate_true_y)

# accuracy = calculate_accuracy(validate_true_y, validation_predicted_y)

# print(f"BCE(Validation Data): {validation_BCE}")
# print(f"Accuracy(Validation): {accuracy:.2%}")
# print(f"Accuracy(Baseline): {maj_baseline:.2%}")

# TP, TN, FP, FN = confusion_matrix(validate_true_y, validation_predicted_y)
# print(f"True Positive: {TP}, True Negative: {TN}, False Positive: {FP}, False Negative: {FN}")

# precision, recall, specificity = classification_metrics(TP, TN, FP, FN)
# print(f"Precision: {precision}, Recall: {recall}, Specificity: {specificity}\n")


# # Test Accuracy
# test_x1 = x1[80:100]
# test_x2 = x2[80:100]

# testing = predict_function(test_x1, test_x2, weight1, weight2, bias)

# true_test_y = (test_x1 + test_x2 > 6).astype(int)
# predict_test_y = (testing > 0.5).astype(int)

# accuracy = calculate_accuracy(true_test_y, predict_test_y)
# print(f"Accuracy(Test): {accuracy:.2%}")

x_train = np.column_stack((train_x1, train_x2))
# x_validate = np.column_stack((validate_x1, validate_x2))

