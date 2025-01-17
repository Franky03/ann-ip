#include "std_nn.h"
#include "formulation.h"
#include "network.h"
#include <chrono>
#include <fstream>

std::pair<torch::Tensor, torch::Tensor> generate_mock_data(int n_samples, int input_dim, int output_dim) {
    torch::manual_seed(4);
    
    // const std::string file_path = "../instances/mock";
    // std::ifstream file(file_path);
    // if (!file.is_open()) {
    //     throw std::runtime_error("Erro ao abrir o arquivo: " + file_path);
    // }
    // std::vector<float> values;
    // float value;
    // while (file >> value) {
    //     values.push_back(value);
    // }
    // file.close();

    // auto options = torch::TensorOptions().dtype(torch::kFloat32);
    // torch::Tensor X = torch::from_blob(values.data(), {static_cast<int>(values.size()), 1}, options).clone();
    
    torch::Tensor X = torch::randn({n_samples, input_dim});

    // normalize X
    X = 2 * (X - X.min()) / (X.max() - X.min()) - 1;
    int n = X.size(0);

    //Y = X[:, 1] .* sin.(6 * X[:, 1]) .- 0.25 .+ 0.5 * rand(n,1)  

    std::cout << "X: " << X << std::endl;
    auto Y = X.slice(1, 0, 1) * torch::sin(6 * X.slice(1, 0, 1)) - 0.25 + 0.5 * torch::rand({n, 1});
    Y = 2 * (Y - Y.min()) / (Y.max() - Y.min()) - 1;
    std::cout << "Y: " << Y << std::endl;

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

    std::vector<int> layer_sizes = {input_dim, 16, 16, output_dim};
    auto [X, Y] = generate_mock_data(n_samples, input_dim, output_dim);

    // TORCH MODEL
    auto start_torch = std::chrono::high_resolution_clock::now();
    StdNeuralNetwork model(layer_sizes, {act_funcs.begin() + 1, act_funcs.end()});
    
    model.train_model(X, Y, 10000, 0.001, false);
    auto end_torch = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed_torch = end_torch - start_torch;

    std::cout << "Torch model trained in (s): " << elapsed_torch.count() << std::endl;

    std::unordered_map<std::pair<int, int>, double, pair_hash> weights = model.extract_weights(layer_sizes);

    // GRAPH MODEL

    auto start = std::chrono::high_resolution_clock::now();

    LayeredNetwork network = LayeredNetwork(layer_sizes, act_funcs, aggg_funcs, weights);

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;

    std::cout << "Network created in " << elapsed.count() * 1000 << " ms" << std::endl;

    network.setup_network_inputs(X);
    std::vector<int> node_order = get_node_order(layer_sizes);
    network.set_node_bounds(n_samples, node_order);
    //printGraph(network.get_graph());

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

    formulation.printActiveNodes();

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
