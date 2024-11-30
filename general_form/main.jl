# using Cairo
# using Fontconfig
import TikzGraphs, TikzPictures

using Graphs, MetaGraphs
import Plots as plt

include("functions.jl")
include("formulation.jl")

X = rand(2,2) 
Y = reshape(X[:, 1] + X[:, 1], :, 1)
Y = (Y .- minimum(Y)) ./ (maximum(Y) - minimum(Y))

println(X)
println(Y)

n, p = size(X)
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
 
# for k in 1:n
# 	local y = compute_network_output(mg, X, k, node_order, q)
# 	println(y)
# end

# g = graph(mg)
# t = TikzGraphs.plot(g, node_style="draw, circle, fill=blue!10", TikzGraphs.Layouts.Layered())
# TikzPictures.save(TikzPictures.PDF("graph"), t)

# g = DiGraph(6)
# 
# add_edge!(g, 1, 3)
# add_edge!(g, 1, 4)
# 
# add_edge!(g, 2, 3)
# add_edge!(g, 2, 4)
# 
# add_edge!(g, 5, 3)
# add_edge!(g, 5, 4)
# 
# add_edge!(g, 3, 6)
# add_edge!(g, 4, 6)
# 
# 
# mg = MetaDiGraph(g)
# 
# set_props!(mg, 1, Dict(:label=>"input_1", :act=>identity_activation, :agg=>InputAggregation(X[:, 1])))
# set_props!(mg, 2, Dict(:label=>"input_2", :act=>identity_activation, :agg=>InputAggregation(X[:, 2])))
# 
# set_props!(mg, 3, Dict(:label=>"neuron_1", :act=>identity_activation, :agg=>sum_aggregation))
# set_props!(mg, 4, Dict(:label=>"neuron_2", :act=>identity_activation, :agg=>sum_aggregation))
# 
# set_props!(mg, 5, Dict(:label=>"bias", :act=>identity_activation, :agg=>bias_aggregation))
# 
# set_props!(mg, 6, Dict(:label=>"output", :act=>identity_activation, :agg=>sum_aggregation))
# 
# set_props!(mg, 1,3, Dict(:w=>1.0, :wu=>1.0, :wl=>-1.0))
# set_props!(mg, 1,4, Dict(:w=>1.0, :wu=>1.0, :wl=>-1.0))
# 
# set_props!(mg, 2,3, Dict(:w=>1.0, :wu=>1.0, :wl=>-1.0))
# set_props!(mg, 2,4, Dict(:w=>1.0, :wu=>1.0, :wl=>-1.0))
# 
# set_props!(mg, 5,3, Dict(:w=>1.0, :wu=>1.0, :wl=>-1.0))
# set_props!(mg, 5,4, Dict(:w=>1.0, :wu=>1.0, :wl=>-1.0))
# 
# set_props!(mg, 3,6, Dict(:w=>1.0, :wu=>1.0, :wl=>-1.0))
# set_props!(mg, 4,6, Dict(:w=>1.0, :wu=>1.0, :wl=>-1.0))
# 
# println(props(mg,1))
# 
# println(get_prop(mg,1, :act))
# 
# println(props(mg,1,3))
# 
# 
 
# for node in vertices(mg)
# 	println(get_prop(mg, node, :ub_in))
# end
# 
# E = edges(mg)
# V = vertices(mg)
# 
# for v in V
# 	print(v, " ")
# end
# 
# 
# 
# 
# # activation_functions = Vector{ActivationFunction}([
# #     relu_activation,
# # 		ExpActivation(),
# #     hard_sigmoid_activation, 
# # ])
# # 
# # # Test the array
# # plt.plot()
# # x = -2:0.1:2
# # plt.plot!(x, activation_functions[1].(x))
# # plt.plot!(x, activation_functions[2].(x))
# # plt.plot!(x, activation_functions[3].(x))
# # 
# # # for (i, f) in enumerate(activation_functions)
# # # 	plt.plot!(x, f.(x), label="Function $i")
# # # end
