#ifndef FORMULATION_H
#define FORMULATION_H

#include "gurobi_c++.h"
#include "network.h"
#include "globals.h"

struct SolveStats {
    double obj_val = 0.0;
    double best_bound = 0.0;
    double mip_gap = 0.0;
    double runtime = 0.0;
    int status = 0;
    int sol_count = 0;
    int num_vars = 0;
    int num_constrs = 0;
    int num_bin_vars = 0;
    int num_qconstrs = 0;
};

class Formulation {
    private:
        GRBEnv env = GRBEnv();
        GRBModel model = GRBModel(env);
        GRBVar** z = nullptr;
        std::unordered_map<int, std::vector<GRBVar>> h;
        std::unordered_map<std::pair<int, int>, GRBVar, pair_hash> w;
        std::unordered_map<std::pair<int, int>, GRBVar, pair_hash> u_w; // |w| for L1 regularization
        std::unordered_map<std::pair<int, int>, std::vector<GRBVar>, pair_hash> theta;

        std::unordered_map<int, GRBVar> pi;
        std::unordered_map<std::pair<int, int>, double, pair_hash> w_fixed;
        std::vector<std::vector<double>> h_init; // h_init[k][node] for warm start & BCD constants

        int active_layer = -1; // -1: global MIQCP (arch_mode=0) or pruning (arch_mode=1); >=0: BCD layer
        double lambda_l1 = 0.0;
        double lambda_arch = 0.05;
        int M = 1e3;

        int n = 0, p = 0, q = 0;
        SolveStats stats;

    public:
        Formulation(
            LayeredNetwork& layeredNetwork,
            const torch::Tensor& X,
            const torch::Tensor& Y,
            const std::vector<int>& node_order,
            int active_layer = -1,
            double lambda_l1 = 0.01,
            double lambda_arch = 0.05,
            double time_limit = 60.0,
            bool verbose = true
        );

        ~Formulation();
        void generate_node_output_constraints(
            const LayeredNetwork& layeredNetwork,
            int j, int k,
            const Activation& activation,
            const Aggregation& aggregation
        );
        std::unordered_map<std::pair<int, int>, double, pair_hash> optimize_();
        SolveStats get_stats() const { return stats; }
        void printActiveNodes();
};

#endif
