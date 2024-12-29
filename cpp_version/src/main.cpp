#include "iostream"
#include "std_nn.h"

int main() {
    std::vector<int> layer_sizes = {3, 5, 2};
    std::vector<std::string> act_funcs = {"relu", "relu"};

    StdNeuralNetwork model(layer_sizes, act_funcs);

    std::cout << "Model created." << std::endl;
    
    
    return 0;
}
