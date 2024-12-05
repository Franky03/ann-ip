abstract type ActivationFunction end

struct LinearActivation <: ActivationFunction 
	a::Float64
end

function (l::LinearActivation)(x::Float64)
	l.a * x
end

struct PiecewiseActivation <: ActivationFunction
	x_vals::Array{Float64, 1}
	y_vals::Array{Float64, 1}
end

function eval_within_piece(p::PiecewiseActivation, x::Float64, pos::Int)
	return (x - p.x_vals[pos]) / (p.x_vals[pos + 1] - p.x_vals[pos]) * 
	(p.y_vals[pos + 1] - p.y_vals[pos]) + p.y_vals[pos]
end

function (p::PiecewiseActivation)(x::Float64)
	pos = first(searchsorted(p.x_vals, x))
	pos = min(pos, length(p.x_vals))
	pos = max(pos - 1, 1)

	return eval_within_piece(p, x, pos)
end

relu_activation = PiecewiseActivation([-1.0,0.0,1.0], [0.0,0.0,1.0])
hard_sigmoid_activation = PiecewiseActivation([-1.0, -0.5, 0.5, 1.0], [0.0,0.0,1.0,1.0])
hard_tanh_activation = PiecewiseActivation(
    [-2.0, -1.0, 1.0, 2.0],  # Inputs
    [-1.0, -1.0, 1.0, 1.0]   # Outputs
)

identity_activation = LinearActivation(1.0)


abstract type AggregationFunction end

struct BiasAggregation <: AggregationFunction end

function (m::BiasAggregation)(wx::Array{Float64, 1}, k::Int64)
	return 1.0
end

struct MaxAggregation <: AggregationFunction end

function (m::MaxAggregation)(wx::Array{Float64, 1}, k::Int64)
	return maximum(wx)
end

struct SumAggregation <: AggregationFunction end

function (s::SumAggregation)(wx::Array{Float64, 1}, k::Int64)
	return sum(wx)
end

struct InputAggregation <: AggregationFunction 
	x::Array{Float64, 1}
end

function (in::InputAggregation)(wx::Array{Float64, 1}, k::Int64)
	return in.x[k]
end

sum_aggregation = SumAggregation()
max_aggregation = MaxAggregation()
bias_aggregation = BiasAggregation()

