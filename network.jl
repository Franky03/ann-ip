import TikzGraphs, TikzPictures

using Graphs, MetaGraphs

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
	end

	return ub_in, lb_in, ub_out, lb_out
end

function initialize_node_bounds(mg::MetaDiGraph, n::Int64)
	for node in vertices(mg)
		set_props!(mg, node, Dict(:ub_in=>Vector{Float64}(undef, n),:lb_in=>Vector{Float64}(undef, n),:ub_out=>Vector{Float64}(undef, n),:lb_out=>Vector{Float64}(undef, n)))
	end
end

function fill_node_bounds(mg::MetaDiGraph, n::Int64)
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

