# using Cairo
# using Fontconfig
import TikzGraphs, TikzPictures

using LinearAlgebra
using Graphs, MetaGraphs
import Plots as plt
using Statistics

using Flux
using Flux: params

include("functions.jl")
include("formulation.jl")

X = rand(50,1) 
# X = [-1.0, 0.0, 1.0]
X = reshape(X, :, 1)
min_X = minimum(X)
max_X = maximum(X)
X = 2 * (X .- min_X) ./ (max_X - min_X) .- 1

n, p = size(X)

Y = sin.(6 .* X[:, 1]) .- 0.25 .+ 1.2  # Sem ruído
# Y = [-1.0, 0.5, -1.0]
Y = reshape(Y, :, 1)
min_Y = minimum(Y)
max_Y = maximum(Y)
Y = 2 * (Y .- min_Y) ./ (max_Y - min_Y) .- 1


n, q = size(Y)

function create_flux_model(layer_size, act_funcs)
	identity_act(x) = x
	hard_sigmoid_act(x) = max(0, min(1, x * 0.2 + 0.5))

    convert_act = Dict(
        :relu => relu,
        :identity => identity_act,
        :sigmoid => sigmoid,
		:tanh => tanh
    )

	layers = []
	for i in 1:length(layer_size) - 1
		push!(layers, Dense(layer_size[i], layer_size[i+1], convert_act[act_funcs[i]], bias=true))
	end
	return Chain(layers...) |> f64
end

function train_model(X, Y, model, epochs=1000, lr=0.001)
    loss(x, y) = Flux.mae(model(x), y)
    opt = Flux.Descent(lr)
    
    println("Training model...")
    for i in 1:epochs
        Flux.train!(loss, params(model), [(X, Y)], opt)
        if i % 100 == 0
            println("Epoch $i: Loss = ", loss(X, Y))
        end
    end
    
    return model
end

function extract_weights(model::Chain, layer_size)
    weights = Dict()
    layer_size_copy = copy(layer_size)
    for l in 1:length(layer_size_copy) - 1
		layer_size_copy[l] += 1
	end
    layer_nodes = [[sum(layer_size_copy[l1] for l1 in 1:l)+k-layer_size_copy[l] for k in 1:layer_size_copy[l]] for l in 1:length(layer_size_copy)]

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
		print(weights)
    return weights
end

function mse(y_real, y_pred)
    return mean((y_real .- y_pred).^2)
end

function mae(y_real, y_pred)
    return mean(abs.(y_real .- y_pred))
end

function run()
	act_funcs = Vector{ActivationFunction}([identity_activation, relu_activation, identity_activation])
	agg_funcs = Vector{AggregationFunction}([sum_aggregation, sum_aggregation, sum_aggregation])
	layer_size = [p, 4, q]
	# creating the initial model

	model = create_flux_model(layer_size, [:relu, :identity])
	model = train_model(X', Y', model, 200000, 0.001)

	for layer in model
		if layer isa Dense
			println("Layer: $(typeof(layer))")
			println("Weights:")
			println(layer.weight)  # Access weights
			println("Biases:")
			println(layer.bias)    # Access biases
			println("-"^30)
		end
	end

	X_test = [xval for xval in -1:0.01:1]
	Y_test = sin.(3 .* X_test) .- 0.25 .+ 1.2
	X_test = reshape(X_test, :, 1)

	Y_pred = model(X_test')
	Y_pred = Y_pred'

	plt.scatter(X[:, 1], Y[:, 1], markersize=5, label="Random Points")
	plt.plot!(vec(X_test), vec(Y_pred), label="Neural Network", lw=2, color=:red)

	# # SAVE FIG
	plt.savefig("output_flux.png")

	w_vals = extract_weights(model, layer_size)

    println(w_vals)

	mg = build_layered_network(layer_size, act_funcs, agg_funcs, w_vals)
	# set the initial weights
	set_network_weights(w_vals, mg)
	setup_network_inputs(mg, X)

	node_order = topological_sort(mg)
	initialize_node_bounds(mg, n)

	set_node_bounds(mg, X, n, node_order)

	f = Formulation(mg, X, Y, n)
	w_vals_new = build_model(f,mg,X,Y,n)
	set_network_weights(w_vals_new, mg)
 
	w_vec = Vector{Float64}([])
	for w_pair in w_vals_new
		w_edge, w_val = w_pair
		push!(w_vec, w_val)
	end

	X_test = [xval for xval in -1:0.01:1]
	Y_test = sin.(3 .* X_test) .- 0.25 .+ 1.2
	X_test = reshape(X_test, :, 1)
	setup_network_inputs(mg, X_test)
	X_test_rows, = size(X_test)
	Y_pred = zeros(X_test_rows, q)
	for k in 1:X_test_rows
		Y_pred[k, :] = compute_network_output(mg, X_test, k, node_order, q)
	end

	plt.scatter(X[:, 1], Y[:, 1], markersize=5, label="Random Points")
	plt.plot!(vec(X_test), vec(Y_pred), label="Piecewise Linear", lw=2, color=:blue)

	# # SAVE FIG
	plt.savefig("output.png")
end

run()
