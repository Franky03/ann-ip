using Flux
using Flux: params

function create_flux_model(layer_size, act_funcs, weight_matrices, bias_vectors)
	identity_act(x) = x
	hard_tanh_act_func(x) = clamp(x, -1, 1)

	convert_act = Dict(
        :relu => relu,
        :identity => identity_act,
        :sigmoid => sigmoid,
		:tanh => hard_tanh_act_func
    )

	layers = []
	for i in 1:length(layer_size) - 1
		W = weight_matrices[i]
		b = bias_vectors[i]
		push!(layers, Dense(layer_size[i], layer_size[i+1], convert_act[act_funcs[i]], bias=true))
        layers[end].weight .= W
        layers[end].bias .= b
	end

	return Chain(layers...) |> f64
end

function create_flux_model(layer_size, act_funcs)
	identity_act(x) = x
	hard_tanh_act_func(x) = clamp(x, -1, 1)

    convert_act = Dict(
        :relu => relu,
        :identity => identity_act,
        :sigmoid => sigmoid,
		:tanh => hard_tanh_act_func
    )

	layers = []
	for i in 1:length(layer_size) - 1
		push!(layers, Dense(layer_size[i], layer_size[i+1], convert_act[act_funcs[i]], bias=true))
	end
	return Chain(layers...) |> f64
end

function mape_loss(y_real, y_pred)
    return mean(abs.((y_real .- y_pred) ./ y_real))
end

function train_model(X, Y, model, epochs=1000, lr=0.001)
    loss(x, y) = Flux.mae(model(x), y)
    opt = Flux.Descent(lr)
    # print the first loss before training    
    println("Initial loss: ", loss(X, Y))
    println("Training model...")
    for i in 1:epochs
        Flux.train!(loss, params(model), [(X, Y)], opt)
        if i % 1000 == 0
            println("Epoch $i: Loss = ", loss(X, Y))
        end
    end
    
    return model
end

function extract_weights(model::Chain, layer_size)
    weights = Dict()
    layer_size_copy = copy(layer_size)
    for l in 1:length(layer_size_copy) - 1
		layer_size_copy[l] += 1
	end
    layer_nodes = [[sum(layer_size_copy[l1] for l1 in 1:l)+k-layer_size_copy[l] for k in 1:layer_size_copy[l]] for l in 1:length(layer_size_copy)]

    for (layer_idx, layer) in enumerate(model.layers)
        if isa(layer, Dense)
            current_nodes = layer_nodes[layer_idx]          # Nós da camada atual
            next_nodes = layer_nodes[layer_idx + 1]         # Nós da próxima camada

            # Excluir o bias da camada atual (último nó)
            actual_nodes = current_nodes[1:end-1]
            bias_node = current_nodes[end]                   # Nó de bias
            
            # ligar nós da camada atual com a próxima camada
            for j in 1:size(layer.weight, 1)  # Nós da próxima camada (saídas)
                for k in 1:size(layer.weight, 2)  # Nós da camada atual (entradas)
                    edge = Graphs.SimpleEdge(actual_nodes[k], next_nodes[j])
                    weights[edge] = layer.weight[j, k]
                end
            end

            # ligar bias da camada atual com a próxima camada
            for j in 1:size(layer.weight, 1)  # Nós da próxima camada (saídas)
                edge = Graphs.SimpleEdge(bias_node, next_nodes[j])
                weights[edge] = layer.bias[j]
            end
        end
    end

    return weights
end

function mse(y_real, y_pred)
    return mean((y_real .- y_pred).^2)
end

function mae(y_real, y_pred)
    return mean(abs.(y_real .- y_pred))
end

