using Flux
using Flux: params
using Plots

# Data preparation
X = rand(20, 1)
X = 2 * (X .- minimum(X)) ./ (maximum(X) - minimum(X)) .- 1
n, p = size(X)

Y = X[:, 1] .* sin.(3.5 * X[:, 1] .- 0.25) .+ 1.2 + 0.0 * rand(n, 1)
Y = reshape(Y, :, 1)
Y = 2 * (Y .- minimum(Y)) ./ (maximum(Y) - minimum(Y)) .- 1
n, q = size(Y)

# Define the neural network
model = Chain(
    Dense(p, 9, relu),   # Input layer to hidden layer with 2 neurons, using tanh activation
    Dense(9, q)          # Hidden layer to output layer with identity activation
)

# Loss function
loss(x, y) = Flux.Losses.mse(model(x), y)

# Optimizer
opt = Flux.Descent(0.01)

# Training
data = [(X', Y')]  # Flux uses column-major data, so transpose X and Y
for epoch in 1:10000
	Flux.train!(loss, params(model), data, opt)
end

# Testing
X_test = [xval for xval in -1:0.01:1]
X_test = reshape(X_test, :, 1)

# Predict outputs for test set
Y_pred = model(X_test')

# Plot results
plot(X_test, Y_pred', label="NN Output", lw=2, legend=:top)
scatter!(X, Y, label="Training Data", marker=:circle, color=:red)

for (i, layer) in enumerate(model)
    println("Layer $i:")
    println("Weights:\n", layer.weight)
    println("Biases:\n", layer.bias)
    println("-" ^ 30)  # Separator for readability
end

