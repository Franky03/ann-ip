#ifndef FORMULATION_H
#define FORMULATION_H

#include "gurobi_c++.h"
#include "network.h"
#include "globals.h"

class Formulation {
    private:
        GRBEnv env = GRBEnv();
        GRBModel model = GRBModel(env);
        GRBVar** z;
        std::unordered_map<int, std::vector<GRBVar>> h;
        std::unordered_map<std::pair<int, int>, GRBVar, pair_hash> w;
        std::unordered_map<std::pair<int, int>, std::vector<GRBVar>, pair_hash> theta;
        
        std::unordered_map<int, GRBVar> pi;
        int M = 1e3;

        int n, p, q; // number of samples, number of inputs, number of outputs

    public:
        Formulation(
            LayeredNetwork& , 
            const torch::Tensor& X,
            const torch::Tensor& Y,
            std::vector<int> node_order
        );

        ~Formulation();
        void generate_node_output_constraints(const Graph& graph, int j, int k, Activation& activation, Aggregation& aggregation);
        std::unordered_map<std::pair<int, int>, double, pair_hash> optimize_();
        
        void printActiveNodes();
};



#endif
