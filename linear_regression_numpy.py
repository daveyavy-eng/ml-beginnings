import numpy as np
import matplotlib.pyplot as plt

LEARNING_RATE = 0.1
MAX_ITERATIONS = 10000


loss_history = []

pred_w = 1
pred_b = 0

gradient_w = 1
gradient_b = 1

iteration = 0
x_values = np.array([1,2,3])
while (abs(gradient_w) > 0.0001 or abs(gradient_b) > 0.0001) and iteration < MAX_ITERATIONS:

    iteration += 1

    prediction = pred_w * x_values + pred_b
    true = 2 * x_values + 1

    error = true - prediction
    gradient_w = np.mean(-2 * x_values * error)
    gradient_b = np.mean(-2 * error)

    pred_w = pred_w - LEARNING_RATE * gradient_w
    pred_b = pred_b - LEARNING_RATE * gradient_b

    MSE = np.mean(error ** 2)
    loss_history.append(MSE)

prediction = pred_w * x_values + pred_b
MSE = np.mean(error ** 2)
loss_history.append(MSE)

print(f"Final weight: {pred_w}, Final bias: {pred_b}, MSE: {MSE}, Iterations: {iteration}")

# Graph for loss history

# plt.plot(loss_history)
# plt.yscale("log")
# plt.xlabel("Iterations")
# plt.ylabel("Mean Squared Error")
# plt.title("Training Loss")
# plt.show()

# Graph for points and line

plt.scatter(x_values,true, color='red')
plt.plot(x_values, prediction, color='black')
plt.xlabel("X Values")
plt.ylabel("Y Values")
plt.title("Linear Regression")
plt.show()
