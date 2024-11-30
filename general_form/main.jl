# using Cairo
# using Fontconfig
import TikzGraphs, TikzPictures

using LinearAlgebra
using Graphs, MetaGraphs
import Plots as plt

include("functions.jl")
include("formulation.jl")

X = rand(100,1) 
X = reshape(X, :, 1)
min_X = minimum(X)
max_X = maximum(X)
X = 2 * (X .- min_X) ./ (max_X - min_X) .- 1

n, p = size(X)

Y = reshape(0.3 * X[:, 1] .+ 1.2 + 0.5 * rand(n,1), :, 1)
min_Y = minimum(Y)
max_Y = maximum(Y)
println(Y)
Y = 2 * (Y .- min_Y) ./ (max_Y - min_Y) .- 1
println(Y)

n, q = size(Y)

act_funcs = Vector{ActivationFunction}([identity_activation, identity_activation])
agg_funcs = Vector{AggregationFunction}([sum_aggregation, sum_aggregation])
layer_size = [p,q]

mg = build_layered_network(layer_size, act_funcs, agg_funcs)
setup_network_inputs(mg, X)

node_order = topological_sort(mg)

initialize_node_bounds(mg, n)

set_node_bounds(mg, X, n, node_order)

w_vals = generate_formulation(mg, X, Y, n)
set_network_weights(w_vals, mg)

w_vec = Vector{Float64}([])
for w_pair in w_vals
	w_edge, w_val = w_pair
	push!(w_vec, w_val)
end
println(w_vec)

plt.scatter(X[:, 1], Y[:, 1], markersize=5, label="Random Points")
plt.plot!(X[:, 1], w_vec[1] * X[:, 1] .+ w_vec[2])

# SAVE FIG
plt.savefig("output.png")
 
# for k in 1:n
# 	local y = compute_network_output(mg, X, k, node_order, q)
# 	println(y)
# end
