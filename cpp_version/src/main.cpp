#include "iostream"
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

int main() {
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
        std::cout << "Edge: " << edge.from << " -> " << edge.to << ", Weight: " << edge.properties.weight << std::endl;
    }

    std::vector<int> layerSizes = {3, 5, 2};  // Exemplo de 3 camadas: 3 neurônios na camada 1, 5 na camada 2 e 2 na camada 3
    std::vector<std::string> act_funcs = {"relu", "sigmoid", "identity"};  // Funções de ativação para cada camada
    std::vector<std::string> agg_funcs = {"sum", "sum", "sum"};  // Funções de agregação para cada camada
    
    // Mapeamento de pesos entre os nós (exemplo de pesos aleatórios)
    std::unordered_map<std::pair<int, int>, double, pair_hash> w_vals = {
        {{0, 3}, 0.1}, {{0, 4}, 0.2}, {{0, 5}, 0.3}, 
        {{1, 3}, 0.4}, {{1, 4}, 0.5}, {{1, 5}, 0.6}, 
        {{2, 3}, 0.7}, {{2, 4}, 0.8}, {{2, 5}, 0.9}, 
        {{3, 6}, 1.0}, {{4, 6}, 1.1}, {{5, 6}, 1.2}
    };

    // Criando a rede com as camadas e pesos definidos
    LayeredNetwork network(layerSizes, act_funcs, agg_funcs, w_vals);
    printGraph(network.get_graph());

    return 0;
}
