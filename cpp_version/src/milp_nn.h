#ifndef MILP_NEURAL_NETWORK_H
#define MILP_NEURAL_NETWORK_H

#include "gurobi_c++.h"
#include <vector>
#include <unordered_map>
#include <string>
#include <tuple>
#include <iostream>

struct NodeProperties {
    std::unordered_map<std::string, std::vector<double>> properties;
};

struct EdgeProperties {
    std::unordered_map<std::string, double> properties;
};

class MilpNeuralNetwork {
    public:
        MilpNeuralNetwork(
            const std::vector<std::vector<double>>& X,
            const std::vector<std::vector<double>>& Y,
            int n,
            const std::unordered_map<int, NodeProperties>& nodeProperties,
            const std::unordered_map<int, EdgeProperties>& edgeProperties
        );

        void buildModel();
        void optimizeModel();
        std::unordered_map<int, double> getEdgeWeights();

    private:
        GRBEnv env;
        GRBModel model;

        std::vector<std::vector<GRBVar>> z;
        std::vector<std::vector<GRBVar>> h;
        std::unordered_map<int, GRBVar> w;
        std::vector<std::vector<GRBVar>> theta;
        std::vector<std::vector<GRBVar>> pi;

        std::vector<std::vector<double>> X;
        std::vector<std::vector<double>> Y;
        int n;
        int q;
        
        std::unordered_map<int, NodeProperties> nodeProperties;
        std::unordered_map<int, EdgeProperties> edgeProperties;

        void setBounds();
        void addMcCormickConstraints();
        void addObjectiveFunction();
        void linkNodeInputsOutputs();
        void generateNodeOutputConstraints(int node, int k, const std::string& agg, const std::string& act);
};



#endif