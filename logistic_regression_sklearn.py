from sklearn.linear_model import LogisticRegression
import numpy as np
import sklearn 
print(sklearn.__version__)


def calculate_accuracy(true_y, predicted_y): 

    nr_of_preds = len(true_y)
    correct = np.sum(true_y == predicted_y)
    accuracy = correct / nr_of_preds

    return accuracy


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

# Matrices 
x_train = np.column_stack((train_x1, train_x2))
x_validate = np.column_stack((validate_x1, validate_x2))

model = LogisticRegression(alpha=0)
model.fit(x_train, train_true_y)

print(model.coef_)
print(model.intercept_)

predicted_validate_y = model.predict(x_validate)
print(model.predict_proba(x_validate))

accuracy = calculate_accuracy(validate_true_y, predicted_validate_y)
print(f"Accuracy: {accuracy * 100}%")
