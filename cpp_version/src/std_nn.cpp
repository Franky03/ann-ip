#include "std_nn.h"
#include <cmath>
#include <algorithm>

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
    if (it != activation_map.end()) return it->second;
    throw std::invalid_argument("Activation function '" + name + "' not found.");
}

StdNeuralNetwork::StdNeuralNetwork(const std::vector<int>& layer_sizes,
                                   const std::vector<std::string>& act_funcs)
    : act_names(act_funcs), layer_sizes_stored(layer_sizes) {
    for (size_t i = 0; i < layer_sizes.size() - 1; ++i) {
        auto linear = torch::nn::Linear(layer_sizes[i], layer_sizes[i + 1]);
        register_module("linear" + std::to_string(i), linear);
        layers.push_back(linear);
        activations.push_back(get_activation_function_torch(act_funcs[i]));
    }
}

torch::Tensor StdNeuralNetwork::forward(torch::Tensor x) {
    for (size_t i = 0; i < layers.size(); ++i) {
        x = layers[i]->forward(x);
        x = activations[i](x);
    }
    return x;
}

std::vector<torch::Tensor> StdNeuralNetwork::forward_all_layers(torch::Tensor x) {
    torch::NoGradGuard no_grad;
    std::vector<torch::Tensor> acts;
    acts.reserve(layers.size() + 1);
    acts.push_back(x.clone());
    for (size_t i = 0; i < layers.size(); ++i) {
        x = layers[i]->forward(x);
        x = activations[i](x);
        acts.push_back(x.clone());
    }
    return acts;
}

void StdNeuralNetwork::train_model(torch::Tensor X, torch::Tensor Y, int epochs, double lr, bool print_loss) {
    train_model_strong(X, Y, false, epochs, lr, 1e-4, 256, print_loss);
}

static torch::Tensor compute_task_loss(
    const torch::Tensor& pred,
    const torch::Tensor& target,
    bool is_classification,
    double pos_weight
) {
    if (is_classification) {
        if (std::abs(pos_weight - 1.0) > 1e-6) {
            auto pw = torch::tensor({pos_weight}, pred.options());
            return torch::binary_cross_entropy_with_logits(pred, target, {}, pw);
        }
        return torch::binary_cross_entropy_with_logits(pred, target);
    }
    return torch::mean(torch::abs(pred - target));
}

void StdNeuralNetwork::train_model_strong(
    torch::Tensor X, torch::Tensor Y,
    bool is_classification,
    int epochs,
    double lr,
    double weight_decay,
    int batch_size,
    bool print_loss,
    int fair_col,
    double fair_penalty,
    double pos_weight
) {
    bool use_cuda = torch::cuda::is_available();
    torch::Device device = use_cuda ? torch::kCUDA : torch::kCPU;

    int N = X.size(0);
    bool use_val = (N >= 200);
    int n_val = use_val ? std::max(30, static_cast<int>(N * 0.15)) : 0;
    int n_tr = N - n_val;

    torch::Tensor X_tr = X.slice(0, 0, n_tr).to(device);
    torch::Tensor Y_tr = Y.slice(0, 0, n_tr).to(device);
    torch::Tensor X_val = use_val ? X.slice(0, n_tr, N).to(device) : X_tr;
    torch::Tensor Y_val = use_val ? Y.slice(0, n_tr, N).to(device) : Y_tr;

    this->to(device);

    auto full_loss = [&](const torch::Tensor& x_in, const torch::Tensor& pred, const torch::Tensor& tgt) -> torch::Tensor {
        auto loss = compute_task_loss(pred, tgt, is_classification, pos_weight);
        if (fair_col >= 0 && fair_penalty > 0.0) {
            auto col = x_in.select(1, fair_col);
            auto mask1 = (col > 0.0).to(pred.dtype()).unsqueeze(1);
            auto mask0 = (col <= 0.0).to(pred.dtype()).unsqueeze(1);
            auto probs = is_classification ? torch::sigmoid(pred) : pred;
            auto m1 = (probs * mask1).sum() / (mask1.sum() + 1e-6);
            auto m0 = (probs * mask0).sum() / (mask0.sum() + 1e-6);
            loss = loss + fair_penalty * torch::abs(m1 - m0);
        }
        return loss;
    };

    torch::optim::AdamW optimizer(
        this->parameters(),
        torch::optim::AdamWOptions(lr).weight_decay(weight_decay)
    );

    double best_val_loss = std::numeric_limits<double>::infinity();
    std::vector<torch::Tensor> best_weights(layers.size()), best_biases(layers.size());
    auto save_best = [&]() {
        torch::NoGradGuard ng;
        for (size_t i = 0; i < layers.size(); ++i) {
            best_weights[i] = layers[i]->weight.detach().clone();
            best_biases[i] = layers[i]->bias.detach().clone();
        }
    };
    save_best();

    const double pi_const = 3.14159265358979323846;
    bool use_minibatch = (n_tr > batch_size);

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        double cos_lr = lr * 0.5 * (1.0 + std::cos(pi_const * static_cast<double>(epoch - 1) / std::max(1, epochs)));
        cos_lr = std::max(cos_lr, lr * 0.01);
        for (auto& group : optimizer.param_groups()) {
            static_cast<torch::optim::AdamWOptions&>(group.options()).lr(cos_lr);
        }

        if (use_minibatch) {
            auto perm = torch::randperm(n_tr, torch::TensorOptions().dtype(torch::kLong).device(device));
            for (int start = 0; start < n_tr; start += batch_size) {
                int end = std::min(start + batch_size, n_tr);
                auto idx = perm.slice(0, start, end);
                auto xb = X_tr.index_select(0, idx);
                auto yb = Y_tr.index_select(0, idx);
                optimizer.zero_grad();
                auto pred = this->forward(xb);
                auto loss = full_loss(xb, pred, yb);
                loss.backward();
                optimizer.step();
            }
        } else {
            optimizer.zero_grad();
            auto pred = this->forward(X_tr);
            auto loss = full_loss(X_tr, pred, Y_tr);
            loss.backward();
            optimizer.step();
        }

        if (epoch % 5 == 0 || epoch == epochs) {
            torch::NoGradGuard ng;
            double vloss = full_loss(X_val, this->forward(X_val), Y_val).item<double>();
            if (vloss < best_val_loss) {
                best_val_loss = vloss;
                save_best();
            }
            if (print_loss && epoch % 50 == 0) {
                std::cout << "Epoch [" << epoch << "/" << epochs << "] val_loss=" << vloss << std::endl;
            }
        }
    }

    {
        torch::NoGradGuard ng;
        for (size_t i = 0; i < layers.size(); ++i) {
            layers[i]->weight.copy_(best_weights[i]);
            layers[i]->bias.copy_(best_biases[i]);
        }
    }

    if (use_cuda) {
        for (auto& p : this->parameters()) p.mutable_grad() = torch::Tensor();
        this->to(torch::kCPU);
    }
}

void StdNeuralNetwork::train_model_masked_finetune(
    torch::Tensor X, torch::Tensor Y,
    bool is_classification,
    int epochs,
    double lr,
    double weight_decay,
    int batch_size,
    double pos_weight
) {
    bool use_cuda = torch::cuda::is_available();
    torch::Device device = use_cuda ? torch::kCUDA : torch::kCPU;

    int N = X.size(0);
    bool use_val = (N >= 200);
    int n_val = use_val ? std::max(30, static_cast<int>(N * 0.15)) : 0;
    int n_tr = N - n_val;

    torch::Tensor X_tr = X.slice(0, 0, n_tr).to(device);
    torch::Tensor Y_tr = Y.slice(0, 0, n_tr).to(device);
    torch::Tensor X_val = use_val ? X.slice(0, n_tr, N).to(device) : X_tr;
    torch::Tensor Y_val = use_val ? Y.slice(0, n_tr, N).to(device) : Y_tr;

    this->to(device);

    // Freeze exact binary sparsity mask (|w| >= 1e-4)
    std::vector<torch::Tensor> masks;
    masks.reserve(layers.size());
    {
        torch::NoGradGuard ng;
        for (auto& layer : layers) {
            auto m = (layer->weight.abs() >= 1e-4).to(layer->weight.dtype());
            layer->weight.mul_(m);
            masks.push_back(m);
        }
    }

    torch::optim::AdamW optimizer(
        this->parameters(),
        torch::optim::AdamWOptions(lr).weight_decay(weight_decay)
    );

    double best_val_loss = std::numeric_limits<double>::infinity();
    std::vector<torch::Tensor> best_weights(layers.size()), best_biases(layers.size());
    auto save_best = [&]() {
        torch::NoGradGuard ng;
        for (size_t i = 0; i < layers.size(); ++i) {
            best_weights[i] = layers[i]->weight.detach().clone();
            best_biases[i] = layers[i]->bias.detach().clone();
        }
    };
    {
        torch::NoGradGuard ng;
        best_val_loss = compute_task_loss(this->forward(X_val), Y_val, is_classification, pos_weight).item<double>();
        save_best();
    }

    const double pi_const = 3.14159265358979323846;
    bool use_minibatch = (n_tr > batch_size);

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        double cos_lr = lr * 0.5 * (1.0 + std::cos(pi_const * static_cast<double>(epoch - 1) / std::max(1, epochs)));
        cos_lr = std::max(cos_lr, lr * 0.01);
        for (auto& group : optimizer.param_groups()) {
            static_cast<torch::optim::AdamWOptions&>(group.options()).lr(cos_lr);
        }

        auto step_batch = [&](const torch::Tensor& xb, const torch::Tensor& yb) {
            optimizer.zero_grad();
            auto loss = compute_task_loss(this->forward(xb), yb, is_classification, pos_weight);
            loss.backward();
            {
                torch::NoGradGuard ng;
                for (size_t i = 0; i < layers.size(); ++i) {
                    if (layers[i]->weight.grad().defined()) {
                        layers[i]->weight.grad().mul_(masks[i]);
                    }
                }
            }
            optimizer.step();
            {
                torch::NoGradGuard ng;
                for (size_t i = 0; i < layers.size(); ++i) {
                    layers[i]->weight.mul_(masks[i]);
                }
            }
        };

        if (use_minibatch) {
            auto perm = torch::randperm(n_tr, torch::TensorOptions().dtype(torch::kLong).device(device));
            for (int start = 0; start < n_tr; start += batch_size) {
                int end = std::min(start + batch_size, n_tr);
                auto idx = perm.slice(0, start, end);
                step_batch(X_tr.index_select(0, idx), Y_tr.index_select(0, idx));
            }
        } else {
            step_batch(X_tr, Y_tr);
        }

        if (epoch % 5 == 0 || epoch == epochs) {
            torch::NoGradGuard ng;
            double vloss = compute_task_loss(this->forward(X_val), Y_val, is_classification, pos_weight).item<double>();
            if (vloss < best_val_loss) {
                best_val_loss = vloss;
                save_best();
            }
        }
    }

    {
        torch::NoGradGuard ng;
        for (size_t i = 0; i < layers.size(); ++i) {
            layers[i]->weight.copy_(best_weights[i]);
            layers[i]->weight.mul_(masks[i]);
            layers[i]->bias.copy_(best_biases[i]);
        }
    }

    if (use_cuda) {
        for (auto& p : this->parameters()) p.mutable_grad() = torch::Tensor();
        this->to(torch::kCPU);
    }
}

// Helper: Per-channel (per-neuron) BitNet / TWN ternary quantization: w_ij = alpha_j * q_ij, q_ij in {-1, 0, +1}
static std::pair<torch::Tensor, double> ternary_quantize_tensor(const torch::Tensor& w) {
    // Per-row scale alpha_j = clamp(mean(|w_{j,:}|), min=1e-6)
    auto alpha = torch::clamp(w.detach().abs().mean(/*dim=*/1, /*keepdim=*/true), 1e-6);
    auto q = torch::clamp(torch::round(w.detach() / alpha), -1.0, 1.0);
    return {q * alpha, alpha.mean().item<double>()};
}

void StdNeuralNetwork::train_model_ternary_ste(
    torch::Tensor X, torch::Tensor Y,
    bool is_classification,
    int epochs,
    double lr,
    int batch_size,
    bool quantize_output,
    double pos_weight
) {
    bool use_cuda = torch::cuda::is_available();
    torch::Device device = use_cuda ? torch::kCUDA : torch::kCPU;

    int N = X.size(0);
    bool use_val = (N >= 200);
    int n_val = use_val ? std::max(30, static_cast<int>(N * 0.15)) : 0;
    int n_tr = N - n_val;

    torch::Tensor X_tr = X.slice(0, 0, n_tr).to(device);
    torch::Tensor Y_tr = Y.slice(0, 0, n_tr).to(device);
    torch::Tensor X_val = use_val ? X.slice(0, n_tr, N).to(device) : X_tr;
    torch::Tensor Y_val = use_val ? Y.slice(0, n_tr, N).to(device) : Y_tr;

    this->to(device);

    auto forward_ste = [&](torch::Tensor x) -> torch::Tensor {
        int n_lin = static_cast<int>(layers.size());
        for (int i = 0; i < n_lin; ++i) {
            bool do_q = (i < n_lin - 1) || quantize_output;
            torch::Tensor w_eff = layers[i]->weight;
            if (do_q) {
                auto [w_tern, _alpha] = ternary_quantize_tensor(layers[i]->weight);
                // Straight-Through Estimator: forward uses w_tern, backward passes grad to layers[i]->weight
                w_eff = layers[i]->weight + (w_tern - layers[i]->weight).detach();
            }
            x = torch::nn::functional::linear(x, w_eff, layers[i]->bias);
            x = activations[i](x);
        }
        return x;
    };

    torch::optim::AdamW optimizer(this->parameters(), torch::optim::AdamWOptions(lr).weight_decay(1e-5));

    double best_val_loss = std::numeric_limits<double>::infinity();
    std::vector<torch::Tensor> best_weights(layers.size()), best_biases(layers.size());
    auto save_best = [&]() {
        torch::NoGradGuard ng;
        int n_lin = static_cast<int>(layers.size());
        for (int i = 0; i < n_lin; ++i) {
            bool do_q = (i < n_lin - 1) || quantize_output;
            if (do_q) {
                auto [w_tern, _a] = ternary_quantize_tensor(layers[i]->weight);
                best_weights[i] = w_tern.clone();
            } else {
                best_weights[i] = layers[i]->weight.detach().clone();
            }
            best_biases[i] = layers[i]->bias.detach().clone();
        }
    };
    save_best();

    const double pi_const = 3.14159265358979323846;
    bool use_minibatch = (n_tr > batch_size);

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        double cos_lr = lr * 0.5 * (1.0 + std::cos(pi_const * static_cast<double>(epoch - 1) / std::max(1, epochs)));
        cos_lr = std::max(cos_lr, lr * 0.01);
        for (auto& group : optimizer.param_groups()) {
            static_cast<torch::optim::AdamWOptions&>(group.options()).lr(cos_lr);
        }

        if (use_minibatch) {
            auto perm = torch::randperm(n_tr, torch::TensorOptions().dtype(torch::kLong).device(device));
            for (int start = 0; start < n_tr; start += batch_size) {
                int end = std::min(start + batch_size, n_tr);
                auto idx = perm.slice(0, start, end);
                optimizer.zero_grad();
                auto loss = compute_task_loss(forward_ste(X_tr.index_select(0, idx)), Y_tr.index_select(0, idx), is_classification, pos_weight);
                loss.backward();
                optimizer.step();
            }
        } else {
            optimizer.zero_grad();
            auto loss = compute_task_loss(forward_ste(X_tr), Y_tr, is_classification, pos_weight);
            loss.backward();
            optimizer.step();
        }

        if (epoch % 5 == 0 || epoch == epochs) {
            torch::NoGradGuard ng;
            double vloss = compute_task_loss(forward_ste(X_val), Y_val, is_classification, pos_weight).item<double>();
            if (vloss < best_val_loss) {
                best_val_loss = vloss;
                save_best();
            }
        }
    }

    // Materialize the exact best ternary weights into layers
    {
        torch::NoGradGuard ng;
        for (size_t i = 0; i < layers.size(); ++i) {
            layers[i]->weight.copy_(best_weights[i]);
            layers[i]->bias.copy_(best_biases[i]);
        }
    }

    if (use_cuda) {
        for (auto& p : this->parameters()) p.mutable_grad() = torch::Tensor();
        this->to(torch::kCPU);
    }
}

std::vector<double> StdNeuralNetwork::quantize_ternary_ptq(bool quantize_output) {
    torch::NoGradGuard ng;
    int n_lin = static_cast<int>(layers.size());
    std::vector<double> alphas(n_lin, 1.0);
    for (int i = 0; i < n_lin; ++i) {
        bool do_q = (i < n_lin - 1) || quantize_output;
        if (do_q) {
            auto [w_tern, alpha] = ternary_quantize_tensor(layers[i]->weight);
            layers[i]->weight.copy_(w_tern);
            alphas[i] = alpha;
        }
    }
    return alphas;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> StdNeuralNetwork::compute_layer_targets(
    torch::Tensor X_batch,
    torch::Tensor Y_batch,
    int layer_idx,
    bool is_classification,
    double target_step,
    double pos_weight
) {
    this->to(torch::kCPU);
    X_batch = X_batch.to(torch::kCPU);
    Y_batch = Y_batch.to(torch::kCPU);

    torch::Tensor h_in;
    torch::Tensor h_out;
    torch::Tensor x = X_batch;

    for (int i = 0; i < static_cast<int>(layers.size()); ++i) {
        if (i == layer_idx) h_in = x.detach().clone();
        x = layers[i]->forward(x);
        x = activations[i](x);
        if (i == layer_idx) {
            h_out = x;
            h_out.retain_grad();
        }
    }

    auto loss = compute_task_loss(x, Y_batch, is_classification, pos_weight);

    for (auto& p : this->parameters()) p.mutable_grad() = torch::Tensor();
    loss.backward();

    torch::NoGradGuard ng;
    torch::Tensor g = h_out.grad().detach().clone();
    // Normalized & clipped per-sample-per-neuron sensitivity weight |dL/dh|
    // Clipping prevents single outlier gradients (e.g. misclassified samples) from dominating the MIP
    torch::Tensor sens = g.abs();
    double mean_sens = sens.mean().item<double>();
    if (mean_sens > 1e-12) {
        sens = sens / mean_sens;
    } else {
        sens = torch::ones_like(g);
    }
    sens = torch::clamp(0.25 + 0.75 * sens, 0.25, 3.0);

    torch::Tensor target = h_out.detach().clone();
    if (target_step > 0.0) {
        double rms = std::sqrt(torch::mean(g * g).item<double>()) + 1e-8;
        target = target - (target_step / rms) * g;
        if (act_names[layer_idx] == "relu") target = torch::relu(target);
    }
    return {h_in, h_out.detach().clone(), target, sens};
}

void StdNeuralNetwork::initialize_weights(const std::vector<torch::Tensor>& weight_matrices,
                                          const std::vector<torch::Tensor>& bias_vectors) {
    if (weight_matrices.size() != layers.size() || bias_vectors.size() != layers.size()) {
        throw std::invalid_argument("Mismatch in size of weights/biases and layers.");
    }
    torch::NoGradGuard ng;
    for (size_t i = 0; i < layers.size(); ++i) {
        layers[i]->weight.copy_(weight_matrices[i]);
        layers[i]->bias.copy_(bias_vectors[i]);
    }
}

std::unordered_map<std::pair<int, int>, double, pair_hash> StdNeuralNetwork::extract_weights(const std::vector<int>& layer_sizes) {
    std::unordered_map<std::pair<int, int>, double, pair_hash> weights;
    std::vector<int> layer_sizes_copy = layer_sizes;
    for (size_t i = 0; i < layer_sizes_copy.size() - 1; ++i) layer_sizes_copy[i] += 1;

    std::vector<std::vector<int>> layer_nodes(layer_sizes_copy.size());
    int node_index = 0;
    for (size_t i = 0; i < layer_sizes_copy.size(); ++i) {
        for (int j = 0; j < layer_sizes_copy[i]; ++j) layer_nodes[i].push_back(node_index++);
    }

    for (size_t layer_idx = 0; layer_idx < this->layers.size(); ++layer_idx) {
        auto& layer = this->layers[layer_idx];
        const auto& current_nodes = layer_nodes[layer_idx];
        const auto& next_nodes = layer_nodes[layer_idx + 1];
        std::vector<int> actual_nodes(current_nodes.begin(), current_nodes.end() - 1);
        int bias_node = current_nodes.back();

        auto weight = layer->weight.detach().to(torch::kCPU);
        auto bias = layer->bias.detach().to(torch::kCPU);

        for (int j = 0; j < weight.size(0); ++j) {
            for (int k = 0; k < weight.size(1); ++k) {
                weights[{actual_nodes[k], next_nodes[j]}] = weight[j][k].item<double>();
            }
            weights[{bias_node, next_nodes[j]}] = bias[j].item<double>();
        }
    }
    return weights;
}

void StdNeuralNetwork::load_weights_from_map(
    const std::unordered_map<std::pair<int, int>, double, pair_hash>& weights,
    const std::vector<int>& layer_sizes
) {
    std::vector<int> layer_sizes_copy = layer_sizes;
    for (size_t i = 0; i < layer_sizes_copy.size() - 1; ++i) layer_sizes_copy[i] += 1;

    std::vector<std::vector<int>> layer_nodes(layer_sizes_copy.size());
    int node_index = 0;
    for (size_t i = 0; i < layer_sizes_copy.size(); ++i) {
        for (int j = 0; j < layer_sizes_copy[i]; ++j) layer_nodes[i].push_back(node_index++);
    }

    torch::NoGradGuard ng;
    for (size_t layer_idx = 0; layer_idx < this->layers.size(); ++layer_idx) {
        auto& layer = this->layers[layer_idx];
        const auto& current_nodes = layer_nodes[layer_idx];
        const auto& next_nodes = layer_nodes[layer_idx + 1];
        std::vector<int> actual_nodes(current_nodes.begin(), current_nodes.end() - 1);
        int bias_node = current_nodes.back();

        auto w_acc = layer->weight.accessor<float, 2>();
        auto b_acc = layer->bias.accessor<float, 1>();

        for (int j = 0; j < layer->weight.size(0); ++j) {
            for (int k = 0; k < layer->weight.size(1); ++k) {
                w_acc[j][k] = static_cast<float>(weights.at({actual_nodes[k], next_nodes[j]}));
            }
            b_acc[j] = static_cast<float>(weights.at({bias_node, next_nodes[j]}));
        }
    }
}

void StdNeuralNetwork::apply_magnitude_pruning(double sparsity_frac) {
    if (sparsity_frac <= 0.0) return;
    if (sparsity_frac >= 1.0) sparsity_frac = 0.999;

    // Exact deterministic k-smallest selection (fixes strict '>' tie/off-by-one bug)
    std::vector<std::tuple<float, int, int64_t>> entries;
    int n_layers = static_cast<int>(layers.size());
    for (int l = 0; l < n_layers; ++l) {
        auto flat = layers[l]->weight.detach().abs().flatten().to(torch::kCPU);
        auto acc = flat.accessor<float, 1>();
        for (int64_t i = 0; i < flat.size(0); ++i) {
            entries.emplace_back(acc[i], l, i);
        }
    }
    if (entries.empty()) return;

    size_t k = static_cast<size_t>(std::llround(sparsity_frac * static_cast<double>(entries.size())));
    if (k >= entries.size()) k = entries.size() - 1;
    std::nth_element(entries.begin(), entries.begin() + k, entries.end(),
                     [](const auto& a, const auto& b) { return std::get<0>(a) < std::get<0>(b); });

    torch::NoGradGuard ng;
    std::vector<torch::Tensor> flat_masks;
    for (int l = 0; l < n_layers; ++l) {
        flat_masks.push_back(torch::ones({layers[l]->weight.numel()}, torch::kFloat32));
    }
    for (size_t idx = 0; idx < k; ++idx) {
        int l = std::get<1>(entries[idx]);
        int64_t pos = std::get<2>(entries[idx]);
        flat_masks[l][pos] = 0.0f;
    }
    for (int l = 0; l < n_layers; ++l) {
        auto mask = flat_masks[l].view_as(layers[l]->weight).to(layers[l]->weight.device(), layers[l]->weight.dtype());
        layers[l]->weight.mul_(mask);
    }
}

void StdNeuralNetwork::apply_layerwise_magnitude_pruning(const std::vector<double>& layer_sparsity_fracs) {
    torch::NoGradGuard ng;
    int n_layers = static_cast<int>(layers.size());
    for (int l = 0; l < n_layers && l < static_cast<int>(layer_sparsity_fracs.size()); ++l) {
        double frac = layer_sparsity_fracs[l];
        if (frac <= 0.0) continue;
        if (frac >= 1.0) frac = 0.999;
        auto flat = layers[l]->weight.detach().abs().flatten().to(torch::kCPU);
        auto acc = flat.accessor<float, 1>();
        std::vector<std::pair<float, int64_t>> entries;
        entries.reserve(flat.size(0));
        for (int64_t i = 0; i < flat.size(0); ++i) entries.emplace_back(acc[i], i);
        size_t k = static_cast<size_t>(std::llround(frac * static_cast<double>(entries.size())));
        if (k >= entries.size()) k = entries.size() - 1;
        std::nth_element(entries.begin(), entries.begin() + k, entries.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        auto mask_flat = torch::ones({flat.size(0)}, torch::kFloat32);
        for (size_t idx = 0; idx < k; ++idx) mask_flat[entries[idx].second] = 0.0f;
        auto mask = mask_flat.view_as(layers[l]->weight).to(layers[l]->weight.device(), layers[l]->weight.dtype());
        layers[l]->weight.mul_(mask);
    }
}

std::vector<double> StdNeuralNetwork::per_layer_sparsities() const {
    std::vector<double> out;
    for (const auto& layer : layers) {
        auto w = layer->weight.detach().to(torch::kCPU);
        int64_t tot = w.numel();
        int64_t nz = (w.abs() < 1e-4).sum().item<int64_t>();
        out.push_back(tot > 0 ? (static_cast<double>(nz) / static_cast<double>(tot)) : 0.0);
    }
    return out;
}

std::pair<double, double> StdNeuralNetwork::weight_stats() const {
    double l1 = 0.0;
    int64_t total = 0, near_zero = 0;
    for (const auto& layer : layers) {
        auto w = layer->weight.detach().to(torch::kCPU);
        l1 += w.abs().sum().item<double>();
        total += w.numel();
        near_zero += (w.abs() < 1e-4).sum().item<int64_t>();
    }
    double sparsity = total > 0 ? (100.0 * static_cast<double>(near_zero) / static_cast<double>(total)) : 0.0;
    return {l1, sparsity};
}

bool StdNeuralNetwork::verify_ternary(bool check_output, double tol) const {
    // Verifies per-neuron (per-channel) ternary weights: each row j has weights in {-alpha_j, 0, +alpha_j}
    int n_lin = static_cast<int>(layers.size());
    for (int i = 0; i < n_lin; ++i) {
        if (i == n_lin - 1 && !check_output) continue;
        auto w = layers[i]->weight.detach().to(torch::kCPU).to(torch::kFloat64);
        auto acc = w.accessor<double, 2>();
        for (int r = 0; r < w.size(0); ++r) {
            double scale = 0.0;
            for (int c = 0; c < w.size(1); ++c) {
                if (std::abs(acc[r][c]) > tol) {
                    if (scale == 0.0) scale = std::abs(acc[r][c]);
                    else if (std::abs(std::abs(acc[r][c]) - scale) > tol * std::max(1.0, scale)) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}
