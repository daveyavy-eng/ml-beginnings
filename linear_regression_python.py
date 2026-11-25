NR_OF_SAMPLES = 3
LEARNING_RATE = 0.1

def real(w,x,b):
    return w*x + b


def predict(w,x,b):
    return w*x + b


def loss(true1,predicted1):
    return (true1 - predicted1) ** 2


def compute_gradient(true, pred, x):
    gradient_w = -2 * x * (true - pred)
    gradient_b = -2 * (true - pred)
    return gradient_w, gradient_b


def MSE(true_values, predictions):
    error = 0
    for i in range(len(true_values)):
        error += loss(true_values[i], predictions[i])
    return error / len(true_values)

noise = [0.2, -0.1, 0.3]

prediction_weight = 1
prediction_bias = 0

iteration = 0
MAX_ITERATIONS = 10000

avg_gradient_w = 1
avg_gradient_b = 1
while (abs(avg_gradient_w) > 0.0001 or abs(avg_gradient_b) > 0.0001) and iteration < MAX_ITERATIONS:
    iteration += 1

    predictions = []
    true_values = []

    gradient_w = 0
    gradient_b = 0
    
    for i in range(NR_OF_SAMPLES):

        original_x = 100 + i * 100
        scaled_x = original_x / 100

        pred = predict(prediction_weight, scaled_x, prediction_bias)
        predictions.append(pred)
        true = real(2, original_x, 1) + noise[i]
        true_values.append(true)

        grad_w, grad_b = compute_gradient(true, pred, scaled_x)
        gradient_w += grad_w 
        gradient_b += grad_b

    mean_true = sum(true_values) / len(true_values) # temporary variable to store the mean of training variables for baseline MSE calculation

    avg_gradient_w = gradient_w / NR_OF_SAMPLES
    avg_gradient_b = gradient_b / NR_OF_SAMPLES

    prediction_weight -= LEARNING_RATE * avg_gradient_w
    prediction_bias -= LEARNING_RATE * avg_gradient_b

    predictions.clear()
    for i in range(NR_OF_SAMPLES):

        original_x = 100 + i * 100
        scaled_x = original_x / 100

        pred = predict(prediction_weight, scaled_x, prediction_bias)
        predictions.append(pred)

    mean_squared_error = MSE(true_values, predictions)

print("Iterations:", iteration)
print("Weight:", prediction_weight)
print("Bias:", prediction_bias)
print("Mean Squared Error:", mean_squared_error)


predictions = []
true_values = []

for i in range(NR_OF_SAMPLES):

    original_x = 150 + i * 100
    scaled_x = original_x / 100

    pred = predict(prediction_weight, scaled_x, prediction_bias)
    predictions.append(pred)
    true = real(2, original_x, 1) + noise[i]
    true_values.append(true)

    print(f"Sample {i + 1}: True Value: {true}, Prediction: {pred}")

mean_squared_error = MSE(true_values, predictions)
print(f"MSE Test: {mean_squared_error}")

baseline_predictions = []

for i in range(len(true_values)):

    baseline_predictions.append(mean_true)
baseline_squared_error = MSE(true_values, baseline_predictions)
print(f"Baseline MSE (using mean of true values): {baseline_squared_error}")
