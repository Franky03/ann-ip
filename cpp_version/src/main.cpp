#include "std_nn.h"
#include "formulation.h"
#include "network.h"
#include <chrono>

std::pair<torch::Tensor, torch::Tensor> generate_mock_data(int n_samples, int input_dim, int output_dim) {
    torch::manual_seed(12);
    // create X with random values between 0 and 2*pi
    auto X = torch::rand({n_samples, input_dim}) * (2 * M_PI);
    auto Y = torch::sin(X).slice(1, 0, output_dim); // Y = sin(X)
    
    return {X, Y};
}

std::vector<int> get_node_order(const std::vector<int>& layerSizes){
    std::vector<int> node_order;
    int acc = 0;
    for(size_t layer = 0; layer < layerSizes.size(); ++layer){
        if(layer==0){
            node_order.push_back(layerSizes[layer]);
            acc += layerSizes[layer];
        }
        else if(layer > 0 && layer < layerSizes.size() - 1){
            node_order.push_back(layerSizes[layer] + acc + 1);
            acc += layerSizes[layer] + 1;
        }
    }

    acc = 0;

    for(size_t layer = 0; layer < layerSizes.size(); ++layer){
        if(layer==0){
            for(int i = layerSizes[layer] - 1; i >= 0; --i){
                node_order.push_back(i + acc);
            }
        }
        else {
            for(int i = 0; i < layerSizes[layer]; ++i){
                node_order.push_back(i + acc);
            }
        }
        acc += layerSizes[layer] + 1;
    }

    return node_order;
}

// function to transform the output of the network into a vector (SimpleEdge to std::unordered_map<std::pair<int, int>, double>)
std::unordered_map<std::pair<int, int>, double, pair_hash> transform_output(const std::vector<SimpleEdge>& weights) {
    std::unordered_map<std::pair<int, int>, double, pair_hash> w_vals;
    for (const auto& edge : weights) {
        w_vals[std::make_pair(edge.from, edge.to)] = edge.properties.weight;
    }
    return w_vals;
}

torch::Tensor vector_to_tensor(const std::vector<std::vector<double>>& vec) {
    std::vector<torch::Tensor> rows;
    for (const auto& row : vec) {
        rows.push_back(torch::tensor(row, torch::TensorOptions().dtype(torch::kFloat64)));
    }
    return torch::stack(rows);
}

int main(int argc, char* argv[]) {

    int n_samples = atoi(argv[1]);
    int input_dim = 1;
    int output_dim = 1;

    std::vector<std::string> act_funcs = {"identity", "relu", "relu", "identity"};
    std::vector<std::string> aggg_funcs = {"sum", "sum", "sum", "sum"};

    std::vector<int> layer_sizes = {input_dim, 4, 4, output_dim};
    auto [X, Y] = generate_mock_data(n_samples, input_dim, output_dim);

    // TORCH MODEL

    StdNeuralNetwork model(layer_sizes, {act_funcs.begin() + 1, act_funcs.end()});
     
    model.train_model(X, Y, 1000, 0.001, true);

    std::unordered_map<std::pair<int, int>, double, pair_hash> weights = model.extract_weights(layer_sizes);

    // GRAPH MODEL

    auto start = std::chrono::high_resolution_clock::now();

    LayeredNetwork network = LayeredNetwork(layer_sizes, act_funcs, aggg_funcs, weights);

    //printGraph(network.get_graph());

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;

    std::cout << "Network created in " << elapsed.count() * 1000 << " ms" << std::endl;

    network.setup_network_inputs(X);
    std::vector<int> node_order = get_node_order(layer_sizes);
    network.set_node_bounds(n_samples, node_order);

    std::vector<std::vector<double>> outputs;
    for(int k = 0; k < n_samples; ++k){
        outputs.push_back(compute_network_output(network, k, node_order, output_dim));
    }

    auto outputs_tensor = vector_to_tensor(outputs);
    auto mae = torch::mean(torch::abs(outputs_tensor - Y));

    std::cout << "MAE BEFORE GUROBI: " << mae.item<double>() << std::endl;

    // GUROBI FORMULATION

    Formulation formulation(network, X, Y, node_order);
    weights = formulation.optimize_();

    network.set_network_weights(weights);
    
    outputs.clear();
    for(int k = 0; k < n_samples; ++k){
        outputs.push_back(compute_network_output(network, k, node_order, output_dim));
    }

    outputs_tensor = vector_to_tensor(outputs);
    mae = torch::mean(torch::abs(outputs_tensor - Y));

    std::cout << "MAE AFTER GUROBI: " << mae.item<double>() << std::endl;

    return 0;
}
