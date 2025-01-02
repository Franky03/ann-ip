#ifndef STD_NN_H
#define STD_NN_H

#include "graph.h"

class StdNeuralNetwork : public torch::nn::Module {
private:
    std::vector<torch::nn::Linear> layers;
    std::vector<std::function<torch::Tensor(torch::Tensor)>> activations;

public:
    // constructor
    StdNeuralNetwork(const std::vector<int>& layer_sizes, 
                     const std::vector<std::string>& act_funcs);

    // forward pass
    torch::Tensor forward(torch::Tensor x);
    void train_model(torch::Tensor X, torch::Tensor Y, int epochs = 1000, double lr = 0.001,bool print_loss = true);
    void initialize_weights(const std::vector<torch::Tensor>& weight_matrices,
                        const std::vector<torch::Tensor>& bias_vectors);
    std::unordered_map<std::pair<int, int>, double, pair_hash> extract_weights(const std::vector<int>& layer_sizes);
};



#endif
