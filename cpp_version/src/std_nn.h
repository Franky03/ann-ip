#ifndef STD_NN_H
#define STD_NN_H
#include <torch/torch.h>
#include <iostream>
#include <unordered_map>
#include <functional>
#include <vector>
#include <string>
#include <utility> // std::pair

struct SimpleEdge {
  int from;
  int to;

  SimpleEdge(int from, int to) : from(from), to(to) {}

  bool operator==(const SimpleEdge& other) const {
    return from == other.from && to == other.to;
  }

};

// hash function for SimpleEdge

namespace std {
  template <>
  struct hash<SimpleEdge> {
    std::size_t operator()(const SimpleEdge& edge) const {
      return std::hash<int>()(edge.from) ^ std::hash<int>()(edge.to);
    }
  };
}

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
    std::unordered_map<SimpleEdge, double> extract_weights(
                    const StdNeuralNetwork& model, const std::vector<int>& layer_sizes);
};



#endif
