#ifndef SCALABLE_BCD_H
#define SCALABLE_BCD_H

#include "std_nn.h"
#include "gurobi_c++.h"
#include <vector>
#include <string>

struct ScalableBCDConfig {
    int sweeps = 2;
    int batch_size = 128;
    double delta = 0.25;
    double lambda_l1 = 0.01;
    double target_step = 0.02;
    double neuron_time_limit = 1.5;
    double lp_time_limit = 30.0;
    int num_threads = 16;
    bool is_classification = false;
    bool use_convex_bce = true;       // Piecewise-linear convex BCE (0 binaries) vs Hinge
    bool use_sensitivity = true;      // Weight neuron MIPs by |dL/dh| (ablation toggle)
    bool do_finetune = true;          // Mode 4: masked AdamW fine-tune after MIP (ablation toggle)
    int finetune_epochs = 80;
    double pos_weight = 1.0;          // Class weight for imbalanced classification
    int fair_col = -1;                // Protected feature column for hard Demographic Parity
    double fair_eps = -1.0;           // Max allowed mean-score disparity between groups
    int mono_col = -1;                // Feature column for certified monotonicity (w >= 0)
    int seed = 42;
    bool verbose = true;
};

struct LayerBCDStats {
    int sweep = 0;
    int layer_idx = 0;
    std::string type;
    int num_neurons = 0;
    int total_bins = 0;
    double avg_bins_per_neuron = 0.0;
    double mean_gap_pct = 0.0;
    double max_gap_pct = 0.0;
    int optimal_neurons = 0;
    double wall_time = 0.0;
    double train_metric = 0.0;
    double test_metric = 0.0;
    double test_extra = 0.0;
    double l1_norm = 0.0;
    double sparsity_pct = 0.0;
};

struct EvalMetrics {
    double mae = 0.0;
    double rmse = 0.0;
    double r2 = 0.0;
    double accuracy = 0.0;        // 0..100
    double f1 = 0.0;              // 0..100
    double precision = 0.0;       // 0..100
    double recall = 0.0;          // 0..100
    double log_loss = 0.0;        // binary cross-entropy
    double fair_pred_disp = 0.0;  // |P(y_hat=1|G=1) - P(y_hat=1|G=0)| in %
    double fair_prob_disp = 0.0;  // |E[p|G=1] - E[p|G=0]| in %
    double mono_viol_pct = 0.0;   // % test samples violating monotonicity on mono_col
};

EvalMetrics evaluate_torch_model(
    StdNeuralNetwork& model,
    const torch::Tensor& X,
    const torch::Tensor& Y_orig,
    bool is_classification,
    double y_mean = 0.0,
    double y_std = 1.0,
    int fair_col = -1,
    int mono_col = -1
);

LayerBCDStats solve_output_layer_lp(
    StdNeuralNetwork& model,
    const torch::Tensor& X_train,
    const torch::Tensor& Y_train,
    const ScalableBCDConfig& cfg
);

// Mode 3: Scalable Parallel Neuron-Wise MIP + Full-Dataset Convex Output LP
std::vector<LayerBCDStats> run_scalable_bcd(
    StdNeuralNetwork& model,
    const torch::Tensor& X_train,
    const torch::Tensor& Y_train,
    const torch::Tensor& X_test,
    const torch::Tensor& Y_train_orig,
    const torch::Tensor& Y_test_orig,
    double y_mean,
    double y_std,
    const ScalableBCDConfig& cfg
);

// Mode 4: Hybrid Extreme Compression (Sensitivity-Weighted MIP -> Masked Fine-Tune -> Convex Output LP)
std::vector<LayerBCDStats> run_hybrid_compression(
    StdNeuralNetwork& model,
    const torch::Tensor& X_train,
    const torch::Tensor& Y_train,
    const torch::Tensor& X_test,
    const torch::Tensor& Y_train_orig,
    const torch::Tensor& Y_test_orig,
    double y_mean,
    double y_std,
    const ScalableBCDConfig& cfg
);

// Mode 5: Exact Bottom-Up Sensitivity-Weighted Ternary MIP (1.58-bit {-1, 0, +1}) + Convex Output LP
std::vector<LayerBCDStats> run_ternary_mip(
    StdNeuralNetwork& model,
    const torch::Tensor& X_train,
    const torch::Tensor& Y_train,
    const torch::Tensor& X_test,
    const torch::Tensor& Y_train_orig,
    const torch::Tensor& Y_test_orig,
    double y_mean,
    double y_std,
    const ScalableBCDConfig& cfg
);

#endif
