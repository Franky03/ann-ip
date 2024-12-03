using Flux
using Flux: params
using Plots

# X = rand(3,1) 
X = rand(25,1) 
# X = [0.0, 0.5, 1.0]
X = reshape(X, :, 1)
min_X = minimum(X)
max_X = maximum(X)
X = 2 * (X .- min_X) ./ (max_X - min_X) .- 1

n, p = size(X)

Y =  sin.(3 .* X[:, 1]) .- 0.25 .+ 1.2 + 0.4 * rand(n,1)
# Y = [0.0,-1.0, 0.0]
Y = reshape(Y, :, 1)
min_Y = minimum(Y)
max_Y = maximum(Y)
# println(Y)
Y = 2 * (Y .- min_Y) ./ (max_Y - min_Y) .- 1
# println(Y)

n, q = size(Y)

# Define the neural network
model = Chain(
    Dense(p, 3, relu),   # Entrada para camada oculta com 3 neurônios, ativação ReLU
    Dense(3, q)          # Camada oculta para saída, sem ativação (identidade)
)

# Loss function
loss(x, y) = Flux.Losses.mse(model(x), y)

# Optimizer
opt = Flux.Descent(0.01)

# Training
data = [(X', Y')]  # Flux uses column-major data, so transpose X and Y
for epoch in 1:1000000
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

# Save plot
savefig("output_flux.png")

for (i, layer) in enumerate(model)
    println("Layer $i:")
    println("Weights:\n", layer.weight)
    println("Biases:\n", layer.bias)
    println("-" ^ 30)  # Separator for readability
end

