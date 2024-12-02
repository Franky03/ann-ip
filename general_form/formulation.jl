using Gurobi
using SCIP
using JuMP
include("network.jl")
include("functions.jl")

struct Formulation
    model::Model
    z
    h
    w
    theta
    pi
end

function Formulation(mg::MetaDiGraph, X::Matrix{Float64}, Y::Matrix{Float64}, n::Int64)
    model = Model(SCIP.Optimizer)
    set_optimizer_attribute(model, "limits/time", 300.0)
    
    n, p = size(X)
    n, q = size(Y)

    @variable(model, z[1:q, 1:n])
    @variable(model, h[vertices(mg), 1:n])
    @variable(model, w[edges(mg)])
    @variable(model, theta[edges(mg), 1:n])
    @variable(model, pi[vertices(mg), 1:n], Bin)

    return Formulation(model, z, h, w, theta, pi)
end

function build_model(f::Formulation, mg::MetaDiGraph, X::Matrix{Float64}, Y::Matrix{Float64}, n::Int64)

    model = f.model
    z = f.z
    h = f.h
    w = f.w
    theta = f.theta
    pi = f.pi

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
			@constraint(model, theta[a,k] == w[a] * h[i,k])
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

	# Linking node inputs and outputs depending on their 
	# aggregation and activation functions
	for k in 1:n
		for j in vertices(mg)
			local agg = get_prop(mg, j, :agg)
			local act = get_prop(mg, j, :act)
			generate_node_output_constraints(f, mg, j, k, agg, act)
		end
	end
	
	println(model)

	optimize!(model)

	w_vals = Dict(arc => value(w[arc]) for arc in edges(mg))
	
	return w_vals

end

# Works only for ReLU for now
# TODO: Generalize to any piecewise and not just ReLU
function generate_node_output_constraints(
		f::Formulation, mg::MetaDiGraph,
		j::Int64, k::Int64, agg::SumAggregation, act::PiecewiseActivation
		)
	model = f.model
	h = f.h
	theta = f.theta

	pi_test = @variable(model, binary=true, base_name="pi_test$(j)_$(k)")

	@constraint(model, h[j, k] >= sum(theta[Edge(i,j), k] for i in inneighbors(mg, j)) )
	@constraint(model, h[j, k] <= sum(theta[Edge(i,j), k] for i in inneighbors(mg, j)) + (1 - pi_test) * get_prop(mg, j, :ub_in)[k] )

	@constraint(model, h[j, k] <= get_prop(mg, j, :ub_in)[k] * pi_test )
	@constraint(model, h[j, k] >= 0.0 )

	println(act.x_vals)
	println(act.y_vals)
end

function generate_node_output_constraints(
		f::Formulation, mg::MetaDiGraph, 
		j::Int64, k::Int64, agg::SumAggregation, act::LinearActivation
		)
	model = f.model
	h = f.h
	theta = f.theta
	@constraint(model, h[j, k] == sum(act.a * theta[Edge(i,j), k] for i in inneighbors(mg, j)) )
end

function generate_node_output_constraints(
		f::Formulation, mg::MetaDiGraph,
		j::Int64, k::Int64, agg::InputAggregation, act::LinearActivation
		)
	model = f.model
	h = f.h
	@constraint(model, h[j, k] == agg(Vector{Float64}([]), k) )
end

function generate_node_output_constraints(
		f::Formulation, mg::MetaDiGraph,
		j::Int64, k::Int64, agg::BiasAggregation, act::LinearActivation
		)
	model = f.model
	h = f.h
	@constraint(model, h[j, k] == 1.0)
end
