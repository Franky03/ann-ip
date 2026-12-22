#ifndef STD_NN_H
#define STD_NN_H

#include "graph.h"
#include <utility>
#include <tuple>

class StdNeuralNetwork : public torch::nn::Module {
private:
    std::vector<torch::nn::Linear> layers;
    std::vector<std::function<torch::Tensor(torch::Tensor)>> activations;
    std::vector<std::string> act_names;
    std::vector<int> layer_sizes_stored;

public:
    StdNeuralNetwork(const std::vector<int>& layer_sizes,
                     const std::vector<std::string>& act_funcs);

    torch::Tensor forward(torch::Tensor x);
    std::vector<torch::Tensor> forward_all_layers(torch::Tensor x);

    void train_model(torch::Tensor X, torch::Tensor Y, int epochs = 1000, double lr = 0.005, bool print_loss = true);

    void train_model_strong(
        torch::Tensor X, torch::Tensor Y,
        bool is_classification = false,
        int epochs = 300,
        double lr = 0.005,
        double weight_decay = 1e-4,
        int batch_size = 256,
        bool print_loss = false,
        int fair_col = -1,
        double fair_penalty = 0.0,
        double pos_weight = 1.0
    );

    // Fine-tune ONLY active (non-zero) weights, preserving the exact binary sparsity mask
    void train_model_masked_finetune(
        torch::Tensor X, torch::Tensor Y,
        bool is_classification = false,
        int epochs = 80,
        double lr = 0.002,
        double weight_decay = 1e-4,
        int batch_size = 256,
        double pos_weight = 1.0
    );

    // Strong PyTorch QAT baseline using Straight-Through Estimator (BitNet / TWN)
    // Produces exact ternary hidden weights w = alpha_l * q with q in {-1, 0, +1}
    void train_model_ternary_ste(
        torch::Tensor X, torch::Tensor Y,
        bool is_classification = false,
        int epochs = 250,
        double lr = 0.005,
        int batch_size = 256,
        bool quantize_output = false,
        double pos_weight = 1.0
    );

    // Post-training ternary quantization (TWN optimal threshold rounding)
    // Returns per-layer scales alpha_l
    std::vector<double> quantize_ternary_ptq(bool quantize_output = false);

    // Compute local post-activation targets AND sensitivity weights |dL/dh| for hidden layer `layer_idx`
    // Returns {H_in [B, d_in], H_out_cur [B, d_out], T_out [B, d_out], Sens [B, d_out]}
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> compute_layer_targets(
        torch::Tensor X_batch,
        torch::Tensor Y_batch,
        int layer_idx,
        bool is_classification,
        double target_step,
        double pos_weight = 1.0
    );

    void initialize_weights(const std::vector<torch::Tensor>& weight_matrices,
                            const std::vector<torch::Tensor>& bias_vectors);
    std::unordered_map<std::pair<int, int>, double, pair_hash> extract_weights(const std::vector<int>& layer_sizes);
    void load_weights_from_map(const std::unordered_map<std::pair<int, int>, double, pair_hash>& weights,
                               const std::vector<int>& layer_sizes);

    void apply_magnitude_pruning(double sparsity_frac);
    void apply_layerwise_magnitude_pruning(const std::vector<double>& layer_sparsity_fracs);
    std::vector<double> per_layer_sparsities() const;
    std::pair<double, double> weight_stats() const;
    bool verify_ternary(bool check_output = false, double tol = 1e-3) const;

    int num_linear_layers() const { return static_cast<int>(layers.size()); }
    torch::nn::Linear& get_linear_layer(int idx) { return layers[idx]; }
    const std::string& get_activation_name(int idx) const { return act_names[idx]; }
    const std::vector<int>& get_layer_sizes() const { return layer_sizes_stored; }
};

#endif
