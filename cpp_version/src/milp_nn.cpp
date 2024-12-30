#include "milp_nn.h"
#include <stdexcept>

MilpNeuralNetwork::MilpNeuralNetwork(
    const std::vector<std::vector<double>>& X,
    const std::vector<std::vector<double>>& Y,
    int n,
    const std::unordered_map<int, NodeProperties>& nodeProperties,
    const std::unordered_map<int, EdgeProperties>& edgeProperties
) : X(X), Y(Y), n(n), nodeProperties(nodeProperties), edgeProperties(edgeProperties) {

    this->env = GRBEnv(true);
    this->env.start();
    this->q = Y[0].size();

    // initialize variables
    
    z.resize(q, std::vector<GRBVar>(n));
    h.resize(nodeProperties.size(), std::vector<GRBVar>(n));
    theta.resize(edgeProperties.size(), std::vector<GRBVar>(n));
    pi.resize(nodeProperties.size(), std::vector<GRBVar>(n));

    for(const auto& [node, props] : nodeProperties){
        for (int k = 0; k < n; ++k) {

        }
    }

}