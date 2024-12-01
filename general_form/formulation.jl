using Gurobi
using SCIP
using JuMP
include("network.jl")
include("functions.jl")

function generate_formulation(mg::MetaDiGraph, X::Matrix{Float64}, Y::Matrix{Float64}, n::Int64)

	model = Model(SCIP.Optimizer)
	set_optimizer_attribute(model, "limits/time", 400.0)

	n, p = size(X)
	n, q = size(Y)

	@variable(model, z[1:q, 1:n])

	@variable(model, h[vertices(mg), 1:n])

	@variable(model, w[edges(mg)])

	@variable(model, theta[edges(mg), 1:n])

	@variable(model, y[vertices(mg), 1:n])

	@variable(model, pi[vertices(mg), 1:n], Bin)

	# Valid bounds for the set of variables h_j^k
	for j in vertices(mg)
		for k in 1:n
			set_lower_bound(h[j,k], get_prop(mg, j, :lb_out)[k])
			set_upper_bound(h[j,k], get_prop(mg, j, :ub_out)[k])
		end
	end

	# Bounds on the weights
	for a in edges(mg)
		set_lower_bound(w[a], get_prop(mg, a, :wl))
		set_upper_bound(w[a], get_prop(mg, a, :wu))
	end

	# McCormick envelopes for bilinear constraints
	for a in edges(mg)
		i = src(a)
		j = dst(a)

		w_U = get_prop(mg, a, :wu)
		w_L = get_prop(mg, a, :wl)

		for k in 1:n
			h_U = get_prop(mg, i, :ub_out)[k]
			h_L = get_prop(mg, i, :lb_out)[k]

			# @constraint(model, theta[a,k] >= w_L * h[i,k] + w[a] * h_L - w_L * h_L)
			# @constraint(model, theta[a,k] >= w_U * h[i,k] + w[a] * h_U - w_U * h_U)
			# @constraint(model, theta[a,k] <= w_U * h[i,k] + w[a] * h_L - w_U * h_L)
			# @constraint(model, theta[a,k] <= w[a] * h_U + w_L * h[i,k] - w_L * h_U)
			@constraint(model, theta[a,k] == w[a] * h[i,k])
		end
	end

	# Linking node inputs and outputs depending on their 
	# aggregation and activation functions
	for k in 1:n
		for j in vertices(mg)
			local agg = get_prop(mg, j, :agg)
			local act = get_prop(mg, j, :act)
			generate_node_output_constraints(mg, model, h, pi, theta, j, k, agg, act)
		end
	end

	# Linearizing the objective function
	# added n as average for quick visualization on the solver's log
	@objective(model, Min, sum(z[d, k] / n for d in 1:q, k in 1:n))
	for k in 1:n	
		for d in 1:q
			d1 = nv(mg) - q + d
			@constraint(model, z[d, k] >=   Y[k, d] - h[d1, k])
			@constraint(model, z[d, k] >= - Y[k, d] + h[d1, k])
		end
	end
	
	println(model)

	optimize!(model)

	# for arc in edges(mg)
	# 	for k in 1:n
	# 		println(theta[arc, k], " ", value(theta[arc, k]), " ", value(w[arc]) * value(h[src(arc), k]))
	# 	end
	# end

	# println(objective_value(model))
	
	w_vals = Dict(arc => value(w[arc]) for arc in edges(mg))
	
	return w_vals

end

# Workaround, works only for ReLU for now
# TODO: Generalize to any piecewise and not just ReLU
function generate_node_output_constraints(
		mg::MetaDiGraph, model::Model, h::Any, pi::Any, theta::Any, 
		j::Int64, k::Int64, agg::SumAggregation, act::PiecewiseActivation
		)
	@constraint(model, h[j, k] >= sum(theta[Edge(i,j), k] for i in inneighbors(mg, j)) )
	@constraint(model, h[j, k] <= sum(theta[Edge(i,j), k] for i in inneighbors(mg, j)) + (1 - pi[j, k]) * get_prop(mg, j, :ub_in)[k] )

	@constraint(model, h[j, k] <= get_prop(mg, j, :ub_in)[k] * pi[j, k] )
	@constraint(model, h[j, k] >= 0.0 )

end

function generate_node_output_constraints(
		mg::MetaDiGraph, model::Model, h::Any, pi::Any, theta::Any, 
		j::Int64, k::Int64, agg::SumAggregation, act::LinearActivation
		)
	@constraint(model, h[j, k] == sum(act.a * theta[Edge(i,j), k] for i in inneighbors(mg, j)) )
end

function generate_node_output_constraints(
		mg::MetaDiGraph, model::Model, h::Any, pi::Any, theta::Any, 
		j::Int64, k::Int64, agg::InputAggregation, act::LinearActivation
		)
	@constraint(model, h[j, k] == agg(Vector{Float64}([]), k) )
end

function generate_node_output_constraints(
		mg::MetaDiGraph, model::Model, h::Any, pi::Any, theta::Any, 
		j::Int64, k::Int64, agg::BiasAggregation, act::LinearActivation
		)
	@constraint(model, h[j, k] == 1.0)
end
