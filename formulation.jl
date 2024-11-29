using Gurobi
using JuMP
include("network.jl")

function generate_formulation(mg::MetaDiGraph, X::Matrix{Float64}, n::Int64)

	model = Model(Gurobi.Optimizer)

	@variable(model, h[vertices(mg), 1:n])

	@variable(model, w[edges(mg)])

	@variable(model, theta[edges(mg), 1:n])

	@variable(model, y[vertices(mg), 1:n])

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

			@constraint(model, theta[a,k] >= w_L * h[i,k] + w[a] * h_L - w_L * h_L)
			@constraint(model, theta[a,k] >= w_U * h[i,k] + w[a] * h_U - w_U * h_U)
			@constraint(model, theta[a,k] <= w_U * h[i,k] + w[a] * h_L - w_U * h_L)
			@constraint(model, theta[a,k] <= w[a] * h_U + w_L * h[i,k] - w_L * h_U)
		end
	end

	println(model)

end

