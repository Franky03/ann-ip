#include "iostream"
#include "std_nn.h"

std::pair<torch::Tensor, torch::Tensor> generate_mock_data(int n_samples, int input_dim, int output_dim) {
    torch::manual_seed(42);
    // create X with random values between 0 and 2*pi
    auto X = torch::rand({n_samples, input_dim}) * (2 * M_PI);
    auto Y = torch::sin(X).slice(1, 0, output_dim); // Y = sin(X)
    
    return {X, Y};
}

int main() {
    int n_samples = 1000;
    int input_dim = 3;
    int output_dim = 1;

    std::vector<int> layer_sizes = {input_dim, 5, output_dim};
    std::vector<std::string> act_funcs = {"relu", "relu"};
    auto [X, Y] = generate_mock_data(n_samples, input_dim, output_dim);

    StdNeuralNetwork model(layer_sizes, act_funcs);

    model.train_model(X, Y, 10000, 0.001, true);
    std::cout << "Model trained." << std::endl;

    std::unordered_map<SimpleEdge, double> weights = model.extract_weights(layer_sizes);
    for (const auto& [edge, weight] : weights) {
        std::cout << "Edge: (" << edge.from << ", " << edge.to << "), Weight: " << weight << std::endl;
    }
    
    return 0;
}
