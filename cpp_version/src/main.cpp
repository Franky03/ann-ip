#include "std_nn.h"
#include "formulation.h"
#include "network.h"

std::pair<torch::Tensor, torch::Tensor> generate_mock_data(int n_samples, int input_dim, int output_dim) {
    torch::manual_seed(42);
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
        for(int i = 0; i < layerSizes[layer]; ++i){
            node_order.push_back(i + acc);
        }
        acc += layerSizes[layer] + 1;
    }

    return node_order;
}

int main(int argc, char* argv[]) {

    int n_samples = atoi(argv[1]);
    int input_dim = 3;
    int output_dim = 1;

    std::vector<int> layer_sizes = {input_dim, 4, 4, output_dim};
    auto [X, Y] = generate_mock_data(n_samples, input_dim, output_dim);

    // TORCH MODEL

    //StdNeuralNetwork model(layer_sizes, {"tanh", "tanh", "tanh"});

    //model.train_model(X, Y, 1000, 0.001, true);
    std::cout << "Model trained." << std::endl;

    //std::vector<SimpleEdge> weights = model.extract_weights(layer_sizes);
    //for (const auto& edge : weights) {
    //    std::cout << "Edge: " << edge.from << " -> " << edge.to << ", Weight: " << edge.properties.weight << std::endl;
    //}

    // GRAPH NN

    std::vector<std::string> act_funcs = {"identity", "identity", "identity", "identity"};
    std::vector<std::string> aggg_funcs = {"sum", "sum", "sum", "sum"};
    
    std::unordered_map<std::pair<int, int>, double, pair_hash> w_vals = {

    };

    LayeredNetwork network = LayeredNetwork(layer_sizes, act_funcs, aggg_funcs, w_vals);
    network.setup_network_inputs(X);
    //printGraph(network.get_graph());

    std::vector<int> node_order = get_node_order(layer_sizes);
    
    network.set_node_bounds(n_samples, node_order);

    std::vector<std::vector<double>> outputs;
    for(int k = 0; k < n_samples; ++k){
        outputs.push_back(compute_network_output(network, k, node_order, output_dim));
    }

    // X values:
    std::cout << "Inputs: " << std::endl;
    for (int i = 0; i < X.size(0); i++) {
        for (int j = 0; j < X.size(1); j++) {
            std::cout << X[i][j].item<double>() << " ";
        }
        std::cout << std::endl;
    }

    std::cout << "Outputs: " << std::endl;
    for (const auto& output : outputs) {
        for (const auto& value : output) {
            std::cout << value << " ";
        }
        std::cout << std::endl;
    }

    return 0;
}
