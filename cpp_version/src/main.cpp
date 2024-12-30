#include "iostream"
#include "std_nn.h"
#include "gurobi_c++.h"

std::pair<torch::Tensor, torch::Tensor> generate_mock_data(int n_samples, int input_dim, int output_dim) {
    torch::manual_seed(42);
    // create X with random values between 0 and 2*pi
    auto X = torch::rand({n_samples, input_dim}) * (2 * M_PI);
    auto Y = torch::sin(X).slice(1, 0, output_dim); // Y = sin(X)
    
    return {X, Y};
}

int main() {
    
    GRBEnv env = GRBEnv(true);
    env.set("LogFile", "mip1.log");
    env.start();

    GRBModel gbr_model = GRBModel(env);

    int n_samples = 1000;
    int input_dim = 3;
    int output_dim = 1;

    std::vector<int> layer_sizes = {input_dim, 2, output_dim};
    std::vector<std::string> act_funcs = {"tanh", "tanh"};
    auto [X, Y] = generate_mock_data(n_samples, input_dim, output_dim);

    StdNeuralNetwork model(layer_sizes, act_funcs);

    model.train_model(X, Y, 10000, 0.001, true);
    std::cout << "Model trained." << std::endl;

    std::vector<SimpleEdge> weights = model.extract_weights(layer_sizes);
    for (const auto& edge : weights) {
        std::cout << "Edge: " << edge.from << " -> " << edge.to << ", Weight: " << edge.weight << std::endl;
    }
    
    return 0;
}
