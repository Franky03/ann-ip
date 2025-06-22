#include "std_nn.h" 

std::function<torch::Tensor(const torch::Tensor&)> get_activation_function_torch(const std::string& name) {
    static const std::unordered_map<std::string, std::function<torch::Tensor(const torch::Tensor&)>> activation_map = {
        {"sigmoid", torch::sigmoid},
        {"identity", identity},
        {"tanh", torch::tanh},
        {"relu", torch::relu},
        {"hard_tanh", [](torch::Tensor x) { return torch::clamp(x, -1.0, 1.0); }},
        {"hard_sigmoid", [](torch::Tensor x) { 
            return torch::clamp((x + 1.0) / 2.0, 0.0, 1.0); 
        }},
        {"leaky_relu", [](torch::Tensor x) {
            return torch::max(x * 0.01, x);
        }}
    };

    auto it = activation_map.find(name);
    if (it != activation_map.end()) {
        return it->second;
    }

    std::string error_message = "Activation function '" + name + "' not found. Available functions are: ";
    for (const auto& pair : activation_map) {
        error_message += pair.first + ", ";
    }
    error_message.pop_back(); 
    error_message.pop_back(); 
    throw std::invalid_argument(error_message);
}

StdNeuralNetwork::StdNeuralNetwork(const std::vector<int>& layer_sizes, 
                       const std::vector<std::string>& act_funcs) {
  // map activation functions to your implementations
    // create layers and activations
    
    for(size_t i = 0; i < layer_sizes.size() - 1; ++i){
      // linear layer applies an affine transformation to the incoming data
      auto linear = torch::nn::Linear(layer_sizes[i], layer_sizes[i + 1]);
      register_module("linear" + std::to_string(i), linear);
      layers.push_back(linear);
      
      // activation function

      activations.push_back(get_activation_function_torch(act_funcs[i]));
    }
  
  std::cout << "Model created." << std::endl;
}

torch::Tensor StdNeuralNetwork::forward(torch::Tensor x)
{
  for(size_t i = 0; i < layers.size(); ++i){
    x = layers[i]->forward(x); // apply linear transformation
    x = activations[i](x); // apply activation function
  }
  return x;
}

void StdNeuralNetwork::train_model(torch::Tensor X, torch::Tensor Y, int epochs, double lr, bool print_loss) {

    bool use_cuda = torch::cuda::is_available();
    if (use_cuda) {
        X = X.to(torch::kCUDA);
        Y = Y.to(torch::kCUDA);
        this->to(torch::kCUDA);
    }

    // define loss as mae
    auto loss_fn = [](torch::Tensor y_pred, torch::Tensor y_true) {
        return torch::mean(torch::abs(y_pred - y_true)); // mean absolute error
    };

    // define optimizer
    torch::optim::SGD optimizer(this->parameters(), lr);
    
    // print initial loss
    if(print_loss){
      std::cout << "Initial loss: " << loss_fn(this->forward(X), Y).item<double>() << std::endl;
    }
    std::cout << "Training..." << std::endl;
    
    for(int epoch = 1; epoch <= epochs; ++epoch){
        optimizer.zero_grad(); // clear gradients
        // forward pass
        torch::Tensor predictions = this->forward(X);
        torch::Tensor loss = loss_fn(predictions, Y);
        
        loss.backward(); // backward pass
        optimizer.step(); // update weights

        if(print_loss && epoch % 100 == 0){
          std::cout << "Epoch [" << epoch << "/" << epochs << "], Loss: " << loss.item<float>() << std::endl;
        }
    }

    std::cout << "Final loss: " << loss_fn(this->forward(X), Y).item<double>() << std::endl;
}

void StdNeuralNetwork::initialize_weights(const std::vector<torch::Tensor>& weight_matrices,
                        const std::vector<torch::Tensor>& bias_vectors) {
  if (weight_matrices.size() != layers.size() || bias_vectors.size() != layers.size()) {
      throw std::invalid_argument("Mismatch in size of weights/biases and layers.");
  }

  for (size_t i = 0; i < layers.size(); ++i) {
        layers[i]->weight.copy_(weight_matrices[i]);
        layers[i]->bias.copy_(bias_vectors[i]);
  }
}


std::unordered_map<std::pair<int, int>, double, pair_hash> StdNeuralNetwork::extract_weights(const std::vector<int>& layer_sizes) {

  std::unordered_map<std::pair<int, int>, double, pair_hash> weights;
  std::vector<int> layer_sizes_copy = layer_sizes;

  // add the bias node to each layer
  for (size_t i = 0; i < layer_sizes_copy.size() - 1; ++i) {
    layer_sizes_copy[i] += 1;
  }

  // create nodes for each layer

  std::vector<std::vector<int>> layer_nodes(layer_sizes_copy.size());
  int node_index = 0;

  for (size_t i = 0; i < layer_sizes_copy.size(); ++i) {
    for (int j = 0; j < layer_sizes_copy[i]; ++j) {
      layer_nodes[i].push_back(node_index++);
    }
  }

  // extract weights

  for (size_t layer_idx = 0; layer_idx < this->layers.size(); ++layer_idx){
    auto& layer = this->layers[layer_idx];

    const auto& current_nodes = layer_nodes[layer_idx];
    const auto& next_nodes = layer_nodes[layer_idx + 1];

    std::vector<int> actual_nodes(current_nodes.begin(), current_nodes.end() - 1);
    int bias_node = current_nodes.back();

    auto weight = layer->weight;
    auto bias = layer->bias;  

    for (int j = 0; j < weight.size(0); ++j) { // next layer
      for (int k = 0; k < weight.size(1); ++k) { // current layer
        std::pair<int, int> edge(actual_nodes[k], next_nodes[j]);
        weights[edge] = weight[j][k].item<double>();
      }

      std::pair<int, int> bias_edge(bias_node, next_nodes[j]);
      weights[bias_edge] = bias[j].item<double>();
    }
  }

  return weights;
}
