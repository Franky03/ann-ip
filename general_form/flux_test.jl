using Flux
using Flux: params
using Plots
using Graphs, MetaGraphs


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

function create_flux_model(layer_size, act_funcs)
	identity_act(x) = x
	hard_sigmoid_act(x) = max(0, min(1, x * 0.2 + 0.5))

    convert_act = Dict(
        :relu => relu,
        :identity => identity_act,
        :hard_sigmoid => hard_sigmoid_act
    )

	layers = []
	for i in 1:length(layer_size) - 1
		push!(layers, Dense(layer_size[i], layer_size[i+1], convert_act[act_funcs[i]], bias=true))
	end
	return Chain(layers...)
end

function extract_weights(model::Chain, layer_size)
    weights = Dict()

    for l in 1:length(layer_size) - 1
		layer_size[l] += 1
	end
    layer_nodes = [[sum(layer_size[l1] for l1 in 1:l)+k-layer_size[l] for k in 1:layer_size[l]] for l in 1:length(layer_size)]

    for (layer_idx, layer) in enumerate(model.layers)
        if isa(layer, Dense)
            current_nodes = layer_nodes[layer_idx]          # Nós da camada atual
            next_nodes = layer_nodes[layer_idx + 1]         # Nós da próxima camada

            # Excluir o bias da camada atual (último nó)
            actual_nodes = current_nodes[1:end-1]
            bias_node = current_nodes[end]                   # Nó de bias
            
            # ligar nós da camada atual com a próxima camada
            for j in 1:size(layer.weight, 1)  # Nós da próxima camada (saídas)
                for k in 1:size(layer.weight, 2)  # Nós da camada atual (entradas)
                    edge = Graphs.SimpleEdge(actual_nodes[k], next_nodes[j])
                    weights[edge] = layer.weight[j, k]
                end
            end

            # ligar bias da camada atual com a próxima camada
            for j in 1:size(layer.weight, 1)  # Nós da próxima camada (saídas)
                edge = Graphs.SimpleEdge(bias_node, next_nodes[j])
                weights[edge] = layer.bias[j]
            end
        end
    end
    return weights
end

layers_size = [p, 3, q]
act_funcs = [:identity, :relu, :identity]

model = create_flux_model(layers_size, act_funcs)

# Loss function
loss(x, y) = Flux.Losses.mse(model(x), y)

# Optimizer
opt = Flux.Descent(0.01)

# Training
data = [(X', Y')]  # Flux uses column-major data, so transpose X and Y
for epoch in 1:100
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

extract_weights(model, layers_size)

for (i, layer) in enumerate(model)
    println("Layer $i:")
    println("Weights:\n", layer.weight)
    println("Biases:\n", layer.bias)
    println("-" ^ 30)  # Separator for readability
end

