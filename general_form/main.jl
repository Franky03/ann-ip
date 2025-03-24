# using Cairo
# using Fontconfig
import TikzGraphs, TikzPictures

using Random

using LinearAlgebra
using Graphs, MetaGraphs
using Plots
using Statistics

using CSV
using DataFrames

include("functions.jl")
include("formulation.jl")
include("flux_network.jl")

Random.seed!(4)

file_path = "../cpp_version/instances/mock"
values = readlines(file_path) |> x -> parse.(Float64, x)

X = reshape(values, :, 1) 
# X = [-1.0, 0.0, 1.0]
#X = reshape(X, :, 1)
#min_X = minimum(X)
#max_X = maximum(X)
#X = 2 * (X .- min_X) ./ (max_X - min_X) .- 1
println("X: ", X)

n, p = size(X)

Y = sin.(X[:, 1])
# Y = rand(n,1)
# Y = [-1.0, 0.5, -1.0]
Y = reshape(Y, :, 1)
#min_Y = minimum(Y)
#max_Y = maximum(Y)
#Y = 2 * (Y .- min_Y) ./ (max_Y - min_Y) .- 1


n, q = size(Y)

function read_data_vendas()
	file_path = "data.csv"
    data_ = CSV.read(file_path, 	DataFrame)
	
    X_df = data_[:, [
      :venda_t1, :venda_t2, :venda_t3
    ]]
    Y_df = data_[:, :venda]

    X = Matrix(X_df)
    Y = reshape(collect(Float64, Y_df), :, 1)

    return X, Y
end

function read_data_nyc()
	file_path = "data.csv"
    data_ = CSV.read(file_path, DataFrame)
	
    X_df = data_[:, [
      :high_temp, :low_temp, :total_t1, :total_t2, :total_t3
    ]]
    Y_df = data_[:, :total]

    X = Matrix(X_df)
    Y = reshape(collect(Float64, Y_df), :, 1)

    return X, Y
end

function normalize_data(X)
    # Min-max scaling
    mins = minimum(X, dims=1)
    maxs = maximum(X, dims=1)
    return (X .- mins) ./ (maxs .- mins), mins, maxs
end

function split_data(X, Y, train_ratio::Float64 = 0.8; normalize=true)
    if train_ratio <= 0.0 || train_ratio >= 1.0
        throw(ArgumentError("train_ratio deve estar entre 0 e 1 (exclusivo)."))
    end

    # Normalizar X (opcional)
    if normalize
        X, _, _ = normalize_data(X)  # Normaliza os dados X
    end

    # Divisão em treino e teste
    n = size(X, 1)
    train_size = Int(round(train_ratio * n))

    X_train = X[1:train_size, :]
    Y_train = Y[1:train_size, :]
    X_test = X[train_size+1:end, :]
    Y_test = Y[train_size+1:end, :]

    return X_train, Y_train, X_test, Y_test
end

println("Reading data...")
#X, Y = read_data_vendas()
#X_train, Y_train, X_test, Y_test = split_data(X, Y, normalize=false)

n, p = size(X)
n, q = size(Y)

@show n, p, q

function printGraph(mg)
	for v in vertices(mg)
		println("Vertex: ", v)
		println(" acti: ", get_prop(mg, v, :act))
		println(" aggr: ", get_prop(mg, v, :agg))
		println("  in: ", inneighbors(mg, v))
		println("  out: ", outneighbors(mg, v))
		println(" ub_in: ", get_prop(mg, v, :ub_in))
		println(" lb_in: ", get_prop(mg, v, :lb_in))
		println(" ub_out: ", get_prop(mg, v, :ub_out))
		println(" lb_out: ", get_prop(mg, v, :lb_out))
	end
	for e in edges(mg)
		println("Edge: ", e)
		println("  src: ", src(e))
		println("  dst: ", dst(e))
		println("  w: ", get_prop(mg, e, :w))
		println("  wl: ", get_prop(mg, e, :wl))
		println("  wu: ", get_prop(mg, e, :wu))
	end
end

function run()
	w_vals = Dict()
	weight_matrices = Vector{Matrix{Float64}}([])
	bias_vectors = Vector{Vector{Float64}}([])

	for iteration in 1:10
		
    act_funcs = Vector{ActivationFunction}([identity_activation, relu_activation, relu_activation, identity_activation])
		agg_funcs = Vector{AggregationFunction}([sum_aggregation, sum_aggregation, sum_aggregation, sum_aggregation])
		layer_size = [p, 4, 4, q]
		# creating the initial model

		if iteration == 1
			model = create_flux_model(layer_size, [:relu, :relu, :identity])
		else
			model = create_flux_model(layer_size, [:relu, :relu, :identity], weight_matrices, bias_vectors)
		end
		println("Starting training")
		start = time()
		model = train_model(X', Y', model, 50000, 0.001)
		println("Training time (seconds): ", time() - start)

		Y_pred = model(X')
		Y_pred = Y_pred'

		plot(1:length(Y), Y, label="Y Real", color=:blue, lw=2)
    	plot!(1:length(Y_pred), Y_pred, label="Y Prev", color=:red, lw=2)
		
		# Salva o gráfico atual
		savefig("../plots/output_flux_iter_" * string(iteration) * ".png")

		println("tqv: ", layer_size)

		w_vals = extract_weights(model, layer_size)
		println(w_vals)

		mg, layer_nodes = build_layered_network(layer_size, act_funcs, agg_funcs, w_vals)

		# set the initial weights
		set_network_weights(w_vals, mg)
		setup_network_inputs(mg, X)

		node_order = topological_sort(mg)
		println("node_order: ", node_order.-1)
		initialize_node_bounds(mg, n)
		set_node_bounds(mg, X, n, node_order)

		printGraph(mg)

		exit(0)

		f = Formulation(mg, X, Y, n)
		w_vals = build_model(f,mg,X,Y,n)
		set_network_weights(w_vals, mg)

		weight_matrices, bias_vectors = get_weight_matrices(mg, layer_nodes)

		# w_vec = Vector{Float64}([])
		# for w_pair in w_vals_new
		# 	w_edge, w_val = w_pair
		# 	push!(w_vec, w_val)
		# end

		setup_network_inputs(mg, X)
		X_test_rows, = size(X)

		for k in 1:X_test_rows
			Y_pred[k, :] = compute_network_output(mg, X, k, node_order, q)
		end
    
    plot(1:length(Y), Y, label="Total Real", color=:blue, lw=2)  # Inicia um novo gráfico
    plot!(1:length(Y_pred), Y_pred, label="Total Previsto", color=:red, lw=2)  # Adiciona uma linha ao gráfico
    savefig("../plots/output_mip" * string(iteration) * ".png")  # Salva a figura


		end
end

run()
