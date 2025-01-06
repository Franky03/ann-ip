import TikzGraphs, TikzPictures

using Graphs, MetaGraphs

function set_network_weights(w_vals::Dict, mg::MetaDiGraph)
	for arc in edges(mg)
		# set_props!(mg, node, Dict(:ub_in=>Vector{Float64}(undef, n),:lb_in=>Vector{Float64}(undef, n),:ub_out=>Vector{Float64}(undef, n),:lb_out=>Vector{Float64}(undef, n)))
		set_prop!(mg, arc, :w, w_vals[arc])
	end
end

# Computes the output of the network for
# the point x^k from the dataset \{x^k\}_k^n
function compute_network_output(mg::MetaDiGraph, X::Matrix{Float64}, k::Int64, node_order::Vector{Int64}, q::Int64)
	node_output = Vector{Float64}(undef, nv(mg))

	for target in node_order
		wx = Vector{Float64}([])
		for source in inneighbors(mg, target)
			w = get_prop(mg, source, target, :w)
			push!(wx, w * node_output[source])
		end
		act = get_prop(mg, target, :act)
		agg = get_prop(mg, target, :agg)
		node_output[target] = act(agg(wx, k))
	end

	return node_output[end-q+1:end]
end

# Computes the maximal and minimal inputs and output values
# for each node using interval arithmetic
function compute_node_bounds(mg::MetaDiGraph, X::Matrix{Float64}, k::Int64, node_order::Vector{Int64})
	ub_in  = Vector{Float64}(undef, nv(mg))
	lb_in  = Vector{Float64}(undef, nv(mg))
	ub_out = Vector{Float64}(undef, nv(mg))
	lb_out = Vector{Float64}(undef, nv(mg))

	for target in node_order
		wxl = Vector{Float64}([])
		wxu = Vector{Float64}([])
		for source in inneighbors(mg, target)
			wu = get_prop(mg, source, target, :wu)
			wl = get_prop(mg, source, target, :wl)
			push!(wxl, min(wl*lb_out[source], wu*lb_out[source], wl*ub_out[source], wu*ub_out[source]))
			push!(wxu, max(wl*lb_out[source], wu*lb_out[source], wl*ub_out[source], wu*ub_out[source]))
		end
		act = get_prop(mg, target, :act)
		agg = get_prop(mg, target, :agg)

		lb_in[target]  = agg(wxl, k)
		ub_in[target]  = agg(wxu, k)
		lb_out[target] = act(lb_in[target])
		ub_out[target] = act(ub_in[target])

		# if(target == 5)
		# 	println("target: ", target)
		# 	println("  wxl: ", wxl)
		# 	println("  wxu: ", wxu)
		# 	println("  lb_in: ", lb_in[target])
		# 	println("  ub_in: ", ub_in[target])
		# 	println("  lb_out: ", lb_out[target])
		# 	println("  ub_out: ", ub_out[target])
		# 	exit(0);
		# end

	end

	return ub_in, lb_in, ub_out, lb_out
end

function initialize_node_bounds(mg::MetaDiGraph, n::Int64)
	for node in vertices(mg)
		set_props!(mg, node, Dict(:ub_in=>Vector{Float64}(undef, n),:lb_in=>Vector{Float64}(undef, n),:ub_out=>Vector{Float64}(undef, n),:lb_out=>Vector{Float64}(undef, n)))
	end
end

function set_node_bounds(mg::MetaDiGraph, X::Matrix{Float64}, n::Int64, node_order::Vector{Int64})
	for k in 1:n
		local ub_in, lb_in, ub_out, lb_out = compute_node_bounds(mg, X, k, node_order)

		for node in vertices(mg)
			# set_props!(mg, node, Dict(:ub_in=>ub_in[node],:lb_in=>lb_in[node],:ub_out=>ub_out[node],:lb_out=>lb_out[node]))
			get_prop(mg, node, :ub_in)[k] = ub_in[node]
			get_prop(mg, node, :lb_in)[k] = lb_in[node]
			get_prop(mg, node, :ub_out)[k] = ub_out[node]
			get_prop(mg, node, :lb_out)[k] = lb_out[node]
		end
	end
end

function build_layered_network(
	layer_size::Vector{Int64}, 
	act_functions::Vector{ActivationFunction}, 
	agg_functions::Vector{AggregationFunction},
	w_vals=Dict()
	)
	
		for l in 1:length(layer_size) - 1
			layer_size[l] += 1
		end
	
		mg = MetaDiGraph(sum(layer_size))
	
		layer_nodes = [[sum(layer_size[l1] for l1 in 1:l)+k-layer_size[l] for k in 1:layer_size[l]] for l in 1:length(layer_size)]
	
		for l in 1:length(layer_nodes) - 1
			set_props!(mg, maximum(layer_nodes[l]), Dict(:act=>identity_activation, :agg=>bias_aggregation))
		end
	
		for l in 1:length(layer_nodes)
			if l > 1
				for (idx, u) in enumerate(layer_nodes[l])
					if u < maximum(layer_nodes[l]) || l == length(layer_nodes)
						set_props!(mg, u, Dict(:act=>act_functions[l], :agg=>agg_functions[l]))
					end
				end
			end
			if l < length(layer_nodes)
				bias_next = maximum(layer_nodes[l + 1])  # Identificar bias da próxima camada
		
				for u in layer_nodes[l]
					# Última camada regular conectando ao nó de saída
					if l == length(layer_nodes) - 1
						# Conectar todos os nós da penúltima camada ao único nó de saída
						for v in layer_nodes[l + 1]
							add_edge!(mg, u, v)
							
							w = w_vals[Graphs.SimpleEdge(u, v)]
							set_props!(mg, u, v, Dict(:w => w, :wu => max(1, w), :wl => min(-1, w)))
							# set_props!(mg, u, v, Dict(:wu => w, :wl => w))
						end
					else
						# Conectar somente nós regulares da camada atual (excluindo bias)
						if u != maximum(layer_nodes[l])
							for v in layer_nodes[l + 1][1:end-1]  # Excluir o último nó (bias) da próxima camada
								add_edge!(mg, u, v)
								
								w = w_vals[Graphs.SimpleEdge(u, v)]
								set_props!(mg, u, v, Dict(:w => w, :wu => max(1, w), :wl => min(-1, w)))
								# set_props!(mg, u, v, Dict(:wu => w, :wl => w))
							end
						end
		
						# Conectar o bias da camada atual somente aos nós regulares da próxima camada
						if u == maximum(layer_nodes[l])
							for v in layer_nodes[l + 1][1:end-1]
								add_edge!(mg, u, v)
								
								w = w_vals[Graphs.SimpleEdge(u, v)]
								set_props!(mg, u, v, Dict(:w => w, :wu => max(1, w), :wl => min(-1, w)))
								# set_props!(mg, u, v, Dict(:wu => w, :wl => w))
							end
						end
					end
				end
			end
		end
	
		#t = TikzGraphs.plot(Graph(mg), node_style="draw, circle, fill=blue!10", TikzGraphs.Layouts.Layered())
		#TikzPictures.save(TikzPictures.PDF("graph"), t)
	
		for l in 1:length(layer_size) - 1
			layer_size[l] -= 1
		end
	
		return mg, layer_nodes
end

function setup_network_inputs(mg::MetaDiGraph, X::Matrix{Float64})
	tmp, p = size(X)

	for i in 1:p
		set_props!(mg, i, Dict(:act=>identity_activation, :agg=>InputAggregation(X[:, i])))
	end
end

function get_weight_matrices(mg::MetaDiGraph, layer_nodes::Vector{Vector{Int64}})

	weight_matrices = Vector{Matrix{Float64}}([])
	bias_vectors = Vector{Vector{Float64}}([])

	for layer_idx in 1:(length(layer_nodes) - 1)
		len_1 = length(layer_nodes[layer_idx]) - 1
		len_2 = length(layer_nodes[layer_idx + 1])

		if layer_idx + 1 < length(layer_nodes)
			len_2 -= 1
		end

		W = zeros(len_2, len_1)
		b = zeros(len_2)

		for (k, i) in enumerate(layer_nodes[layer_idx][1]:layer_nodes[layer_idx][end - 1])
			is_output_layer = layer_idx + 1 == length(layer_nodes) ? 0 : 1
			for (l, j) in enumerate(layer_nodes[layer_idx + 1][1]:layer_nodes[layer_idx + 1][end - is_output_layer])
				W[l, k] = get_prop(mg, i, j, :w)
			end
		end

		for i in maximum(layer_nodes[layer_idx])
			is_output_layer = layer_idx + 1 == length(layer_nodes) ? 0 : 1
			for (l, j) in enumerate(layer_nodes[layer_idx + 1][1]:layer_nodes[layer_idx + 1][end - is_output_layer])
				b[l] = get_prop(mg, i, j, :w)
			end
		end

		push!(weight_matrices, W)

		push!(bias_vectors, b)
	end

	return weight_matrices, bias_vectors
end
