# using Cairo
# using Fontconfig
import TikzGraphs, TikzPictures

using Random

using LinearAlgebra
using Graphs, MetaGraphs
import Plots as plt
using Statistics

include("functions.jl")
include("formulation.jl")
include("flux_network.jl")

Random.seed!(4)

X = rand(60,1) 
# X = [-1.0, 0.0, 1.0]
X = reshape(X, :, 1)
min_X = minimum(X)
max_X = maximum(X)
X = 2 * (X .- min_X) ./ (max_X - min_X) .- 1

n, p = size(X)

Y = X[:, 1] .* sin.(6 * X[:, 1]) .- 0.25 .+ 0.5 * rand(n,1)
# Y = rand(n,1)
# Y = [-1.0, 0.5, -1.0]
Y = reshape(Y, :, 1)
min_Y = minimum(Y)
max_Y = maximum(Y)
Y = 2 * (Y .- min_Y) ./ (max_Y - min_Y) .- 1


n, q = size(Y)

function run()
	w_vals = Dict()
	weight_matrices = Vector{Matrix{Float64}}([])
	bias_vectors = Vector{Vector{Float64}}([])

	for iteration in 1:10
		act_funcs = Vector{ActivationFunction}([identity_activation, hard_tanh_activation, hard_tanh_activation, identity_activation])
		agg_funcs = Vector{AggregationFunction}([sum_aggregation, sum_aggregation, sum_aggregation, sum_aggregation])
		layer_size = [p, 5, 2, q]
		# creating the initial model

		if iteration == 1
			model = create_flux_model(layer_size, [:tanh, :tanh, :identity])
		else
			model = create_flux_model(layer_size, [:tanh, :tanh, :identity], weight_matrices, bias_vectors)
		end

		model = train_model(X', Y', model, 50000, 0.001)

		X_test = [xval for xval in -1:0.01:1]
		X_test = reshape(X_test, :, 1)

		Y_pred = model(X_test')
		Y_pred = Y_pred'

		plt.scatter(X[:, 1], Y[:, 1], markersize=5, label="Random Points")
		plt.plot!(vec(X_test), vec(Y_pred), label="Neural Network", lw=2, color=:red)

		# # SAVE FIG
		plt.savefig("output_flux.png")

		println("tqv: ", layer_size)

		w_vals = extract_weights(model, layer_size)
		println(w_vals)

		mg, layer_nodes = build_layered_network(layer_size, act_funcs, agg_funcs, w_vals)

		# set the initial weights
		set_network_weights(w_vals, mg)
		setup_network_inputs(mg, X)

		node_order = topological_sort(mg)
		initialize_node_bounds(mg, n)
		set_node_bounds(mg, X, n, node_order)

		f = Formulation(mg, X, Y, n)
		w_vals = build_model(f,mg,X,Y,n)
		set_network_weights(w_vals, mg)

		weight_matrices, bias_vectors = get_weight_matrices(mg, layer_nodes)

		# w_vec = Vector{Float64}([])
		# for w_pair in w_vals_new
		# 	w_edge, w_val = w_pair
		# 	push!(w_vec, w_val)
		# end

		X_test = [xval for xval in -1:0.01:1]
		X_test = reshape(X_test, :, 1)
		setup_network_inputs(mg, X_test)
		X_test_rows, = size(X_test)

		for k in 1:X_test_rows
			Y_pred[k, :] = compute_network_output(mg, X_test, k, node_order, q)
		end

		plt.scatter(X[:, 1], Y[:, 1], markersize=5, label="Random Points")
		plt.plot!(vec(X_test), vec(Y_pred), label="Piecewise Linear", lw=2, color=:blue)

		# SAVE FIG
		plt.savefig("output_mip" * string(iteration) *  ".png")

	end
end

run()
