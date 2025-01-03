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
    model = Model(Gurobi.Optimizer)

	#set_optimizer_attribute(model, "presolve", "on")
	set_optimizer_attribute(model, "TimeLimit", 100)
    #set_optimizer_attribute(model, "limits/time", 300.0)
    
    n, p = size(X)
    n, q = size(Y)

    @variable(model, z[1:q, 1:n])
    @variable(model, h[vertices(mg), 1:n])
    @variable(model, w[edges(mg)])
	for arc in edges(mg)
		set_start_value(w[arc], get_prop(mg, arc, :w))
	end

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

			if(a.src == 1 && a.dst == 5 && k == 1)
				println("w_U: ", w_U)
				println("w_L: ", w_L)
				println("h_U: ", h_U)
				println("h_L: ", h_L)
				println("w[a]: ", get_prop(mg, a, :w))
				exit(0)
			end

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

	write_to_file(model, "model.lp")

	optimize!(model)
  
    
  if termination_status(model) == MOI.TIME_LIMIT
      println("Time limit reached.")
  end

  if has_values(model)
      obj_value = objective_value(model)
      println("Objective value at time limit: ", obj_value)
  else
      println("No solution available at time limit.")
  end

	w_vals = Dict(arc => value(w[arc]) for arc in edges(mg))
	
	return w_vals

end

# # # Works only for ReLU for now
# # # TODO: Generalize to any piecewise and not just ReLU
# function generate_node_output_constraints(
# 		f::Formulation, mg::MetaDiGraph,
# 		j::Int64, k::Int64, agg::SumAggregation, act::PiecewiseActivation
# 		)
# 	model = f.model
# 	h = f.h
# 	theta = f.theta
# 
# 	pi_test = @variable(model, binary=true, base_name="pi_test$(j)_$(k)")
# 
# 	@constraint(model, h[j, k] >= sum(theta[Edge(i,j), k] for i in inneighbors(mg, j)) )
# 	@constraint(model, h[j, k] <= sum(theta[Edge(i,j), k] for i in inneighbors(mg, j)) + (1 - pi_test) * get_prop(mg, j, :ub_in)[k] )
# 
# 	@constraint(model, h[j, k] <= get_prop(mg, j, :ub_in)[k] * pi_test )
# 	@constraint(model, h[j, k] >= 0.0 )
# end

function generate_node_output_constraints(
		f::Formulation, mg::MetaDiGraph,
		j::Int64, k::Int64, agg::SumAggregation, act::PiecewiseActivation
		)
	model = f.model
	h = f.h
	theta = f.theta

	x_vals = copy(act.x_vals)
	y_vals = copy(act.y_vals)
	nb_segments = length(x_vals) - 1

	# replacing domain with [-M,M] (and codomain accordingly)
	x_vals[1] = get_prop(mg, j, :lb_in)[k]
	x_vals[end] = get_prop(mg, j, :ub_in)[k]
	y_vals[1] = act(get_prop(mg, j, :lb_in)[k])
	y_vals[end] = act(get_prop(mg, j, :ub_in)[k])

	# convex comb. coefficients
	conv_coeff = @variable(model, [1:(nb_segments + 1)], lower_bound=0, base_name="cvcoeff_$(j)_$(k)")

	# binary variable that represents a choice of segment
	choosen_segment = @variable(model, [1:nb_segments], binary=true, base_name="cseg_$(j)_$(k)")
	
	# only one segment must be chosen
	@constraint(model, sum(choosen_segment[seg] for seg in 1:nb_segments) == 1 )

	# conv_coeff variables must behave as coefficients of a convex combination
	@constraint(model, sum(conv_coeff[seg] for seg in 1:(nb_segments + 1)) == 1 )

	# input and output as a convex combination of points
	@constraint(model, sum(theta[Edge(i,j), k] for i in inneighbors(mg, j)) == sum(x_vals[seg] * conv_coeff[seg] for seg in 1:(nb_segments+1)))
	@constraint(model, h[j, k] == sum(y_vals[seg] * conv_coeff[seg] for seg in 1:(nb_segments+1)))


	@constraint(model, conv_coeff[1] <= choosen_segment[1])
	for seg in 2:nb_segments
		@constraint(model, conv_coeff[seg] <= choosen_segment[seg - 1] + choosen_segment[seg])
	end
	@constraint(model, conv_coeff[nb_segments + 1] <= choosen_segment[nb_segments])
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
