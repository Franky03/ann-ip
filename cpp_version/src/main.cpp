#include "std_nn.h"
#include "formulation.h"
#include "scalable_bcd.h"
#include "network.h"
#include "globals.h"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <random>
#include <numeric>
#include <cmath>
#include <sstream>

std::vector<int> get_node_order(const std::vector<int>& layerSizes) {
    std::vector<int> node_order;
    int acc = 0;
    for (size_t layer = 0; layer < layerSizes.size(); ++layer) {
        if (layer == 0) {
            node_order.push_back(layerSizes[layer]);
            acc += layerSizes[layer];
        } else if (layer > 0 && layer < layerSizes.size() - 1) {
            node_order.push_back(layerSizes[layer] + acc + 1);
            acc += layerSizes[layer] + 1;
        }
    }

    acc = 0;
    for (size_t layer = 0; layer < layerSizes.size(); ++layer) {
        if (layer == 0) {
            for (int i = layerSizes[layer] - 1; i >= 0; --i) node_order.push_back(i + acc);
        } else {
            for (int i = 0; i < layerSizes[layer]; ++i) node_order.push_back(i + acc);
        }
        acc += layerSizes[layer] + 1;
    }
    return node_order;
}

torch::Tensor vector_to_tensor(const std::vector<std::vector<double>>& vec) {
    std::vector<torch::Tensor> rows;
    rows.reserve(vec.size());
    for (const auto& row : vec) {
        rows.push_back(torch::tensor(row, torch::TensorOptions().dtype(torch::kFloat64)));
    }
    return torch::stack(rows);
}

void trim(std::string& str) {
    str.erase(str.begin(), std::find_if(str.begin(), str.end(), [](unsigned char ch) { return !std::isspace(ch); }));
    str.erase(std::find_if(str.rbegin(), str.rend(), [](unsigned char ch) { return !std::isspace(ch); }).base(), str.end());
}

void read_config(const std::string& filename, std::vector<std::string>& act_funcs, std::vector<std::string>& aggg_funcs, std::vector<int>& layer_sizes) {
    std::ifstream file(filename);
    if (!file.is_open()) throw std::runtime_error("Error opening config file: " + filename);

    std::string line;
    std::getline(file, line);
    std::stringstream ss_activations(line.substr(line.find(":") + 1));
    std::string activation;
    while (std::getline(ss_activations, activation, ',')) { trim(activation); act_funcs.push_back(activation); }

    std::getline(file, line);
    std::stringstream ss_aggregations(line.substr(line.find(":") + 1));
    std::string aggregation;
    while (std::getline(ss_aggregations, aggregation, ',')) { trim(aggregation); aggg_funcs.push_back(aggregation); }

    std::getline(file, line);
    std::stringstream ss_layer_sizes(line.substr(line.find(":") + 1));
    int size;
    while (ss_layer_sizes >> size) {
        layer_sizes.push_back(size);
        if (ss_layer_sizes.peek() == ',') ss_layer_sizes.ignore();
    }
    file.close();
}

std::pair<torch::Tensor, torch::Tensor> read_csv_data(const std::string& filename, int input_dim, int output_dim, int seed) {
    std::ifstream file(filename);
    if (!file.is_open()) throw std::runtime_error("Nao foi possivel abrir o arquivo: " + filename);

    std::vector<std::vector<double>> X_data, Y_data;
    std::string line;
    std::getline(file, line); // skip header

    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string cell;
        std::vector<double> row;
        while (std::getline(ss, cell, ',')) row.push_back(std::stod(cell));
        if (static_cast<int>(row.size()) < input_dim + output_dim) continue;
        X_data.emplace_back(row.begin(), row.end() - output_dim);
        Y_data.emplace_back(row.end() - output_dim, row.end());
    }

    std::vector<size_t> perm(X_data.size());
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<std::vector<double>> X_shuf(X_data.size()), Y_shuf(Y_data.size());
    for (size_t i = 0; i < perm.size(); ++i) {
        X_shuf[i] = std::move(X_data[perm[i]]);
        Y_shuf[i] = std::move(Y_data[perm[i]]);
    }

    torch::Tensor X = vector_to_tensor(X_shuf).to(torch::kFloat32).view({-1, input_dim});
    torch::Tensor Y = vector_to_tensor(Y_shuf).to(torch::kFloat32).view({-1, output_dim});
    return {X, Y};
}

int arch_mode = 0;

std::vector<int> get_pruned_layer_sizes(
    const std::vector<int>& original_sizes,
    const std::vector<int>& turned_off,
    const std::unordered_map<int, std::vector<int>>& layers_map
) {
    std::vector<int> pruned = original_sizes;
    for (int node_id : turned_off) {
        for (const auto& [layer, nodes] : layers_map) {
            if (layer == 0 || layer == static_cast<int>(layers_map.size()) - 1) continue;
            if (node_id == nodes.back()) continue;
            for (int n : nodes) {
                if (n == node_id) { pruned[layer]--; break; }
            }
        }
    }
    return pruned;
}

std::pair<double, torch::Tensor> evaluate_network(
    LayeredNetwork& network,
    torch::Tensor& X_eval,
    const torch::Tensor& Y_eval,
    const std::vector<int>& node_order,
    int output_dim
) {
    network.setup_network_inputs(X_eval);
    int n_eval = X_eval.size(0);
    std::vector<std::vector<double>> outputs;
    outputs.reserve(n_eval);
    for (int k = 0; k < n_eval; ++k) outputs.push_back(compute_network_output(network, k, node_order, output_dim));
    auto outputs_tensor = vector_to_tensor(outputs);
    double mae = torch::mean(torch::abs(outputs_tensor - Y_eval.to(torch::kFloat64))).item<double>();
    return {mae, outputs_tensor};
}

void write_results_csv(const std::string& path, const torch::Tensor& Y_true_orig, const torch::Tensor& Y_pred_orig) {
    std::ofstream outCSV(path);
    if (!outCSV.is_open()) return;
    int n_cols = Y_true_orig.size(1);
    outCSV << "y_test";
    for (int j = 0; j < n_cols; j++) outCSV << ",y_pred_" << j;
    outCSV << "\n";
    int n_rows = Y_true_orig.size(0);
    for (int i = 0; i < n_rows; i++) {
        for (int j = 0; j < n_cols; j++) {
            if (j == 0) outCSV << Y_true_orig[i][j].item<double>();
            else outCSV << "," << Y_true_orig[i][j].item<double>();
        }
        for (int j = 0; j < n_cols; j++) outCSV << "," << Y_pred_orig[i][j].item<double>();
        outCSV << "\n";
    }
}

std::pair<double, double> compute_weight_stats(const LayeredNetwork& net) {
    double l1 = 0.0;
    int total = 0, near_zero = 0;
    const Graph& g = net.get_graph();
    for (const auto& e : g.get_edges()) {
        if (g.get_node(e.from).aggregation.name == "bias") continue;
        l1 += std::abs(e.properties.weight);
        total++;
        if (std::abs(e.properties.weight) < 1e-4) near_zero++;
    }
    return {l1, total > 0 ? (100.0 * near_zero / total) : 0.0};
}

static std::string metrics_to_json(const std::string& name, const EvalMetrics& tr, const EvalMetrics& te,
                                   double l1, double sp, double time_s) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(6);
    os << "\"" << name << "\":{"
       << "\"train_mae\":" << tr.mae << ",\"test_mae\":" << te.mae
       << ",\"test_rmse\":" << te.rmse << ",\"test_r2\":" << te.r2
       << ",\"train_acc\":" << tr.accuracy << ",\"test_acc\":" << te.accuracy
       << ",\"test_f1\":" << te.f1 << ",\"test_logloss\":" << te.log_loss
       << ",\"fair_pred_disp\":" << te.fair_pred_disp << ",\"fair_prob_disp\":" << te.fair_prob_disp
       << ",\"train_fair_disp\":" << tr.fair_pred_disp
       << ",\"mono_viol\":" << te.mono_viol_pct
       << ",\"l1\":" << l1 << ",\"sparsity\":" << sp << ",\"time\":" << time_s << "}";
    return os.str();
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cout << "Usage: ./ann-ip <n_samples (0=all)> <mode (0=miqcp,1=prune,2=bcd,3=scalable,4=hybrid,5=ternary)> "
                  << "[delta] [lambda] [sweeps] [time_limit]\n"
                  << "Flags:\n"
                  << "  --data <csv>           --task <reg|cls>         --layers <s0,s1,...>\n"
                  << "  --seed <int>           --batch <int>            --target-step <double>\n"
                  << "  --threads <int>        --epochs <int>           --ft-epochs <int>\n"
                  << "  --fair-col <int>       --fair-eps <double>      --fair-penalty <double>\n"
                  << "  --mono-col <int>       --pos-weight <double>\n"
                  << "  --no-sensitivity       --no-finetune            --use-hinge        --quiet\n";
        return 1;
    }

    int n_samples_arg = std::atoi(argv[1]);
    int mode = std::atoi(argv[2]);

    double delta = 0.25;
    double lambda_reg = (mode == 1 ? 0.02 : (mode == 5 ? 0.0 : 0.01));
    int bcd_sweeps = (mode == 5 ? 1 : (mode >= 3 ? 2 : 3));
    double time_limit = (mode >= 3 ? 1.5 : 30.0);

    std::string data_path = "../../data/processed_data.csv";
    bool is_classification = false;
    std::string layers_override;
    int seed = 42;
    int batch_size = 128;
    double target_step = 0.02;
    int num_threads = 16;
    int epochs_override = -1;
    int ft_epochs = 80;
    int fair_col = -1;
    double fair_eps = -1.0;
    double fair_penalty = 2.0;
    int mono_col = -1;
    double pos_weight = 1.0;
    bool use_sensitivity = true;
    bool do_finetune = true;
    bool use_convex_bce = true;
    bool refine_ste = false;
    bool quiet = false;

    std::vector<std::string> pos_args;
    for (int i = 3; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--data" && i + 1 < argc) data_path = argv[++i];
        else if (arg == "--task" && i + 1 < argc) { std::string t = argv[++i]; is_classification = (t == "cls" || t == "classification"); }
        else if (arg == "--layers" && i + 1 < argc) layers_override = argv[++i];
        else if (arg == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (arg == "--batch" && i + 1 < argc) batch_size = std::atoi(argv[++i]);
        else if (arg == "--target-step" && i + 1 < argc) target_step = std::atof(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) num_threads = std::atoi(argv[++i]);
        else if (arg == "--epochs" && i + 1 < argc) epochs_override = std::atoi(argv[++i]);
        else if (arg == "--ft-epochs" && i + 1 < argc) ft_epochs = std::atoi(argv[++i]);
        else if (arg == "--fair-col" && i + 1 < argc) fair_col = std::atoi(argv[++i]);
        else if (arg == "--fair-eps" && i + 1 < argc) fair_eps = std::atof(argv[++i]);
        else if (arg == "--fair-penalty" && i + 1 < argc) fair_penalty = std::atof(argv[++i]);
        else if (arg == "--mono-col" && i + 1 < argc) mono_col = std::atoi(argv[++i]);
        else if (arg == "--pos-weight" && i + 1 < argc) pos_weight = std::atof(argv[++i]);
        else if (arg == "--no-sensitivity") use_sensitivity = false;
        else if (arg == "--no-finetune") do_finetune = false;
        else if (arg == "--use-hinge") use_convex_bce = false;
        else if (arg == "--refine-ste") refine_ste = true;
        else if (arg == "--quiet") quiet = true;
        else pos_args.push_back(arg);
    }

    if (pos_args.size() >= 1) delta = std::stod(pos_args[0]);
    if (pos_args.size() >= 2) lambda_reg = std::stod(pos_args[1]);
    if (pos_args.size() >= 3) bcd_sweeps = std::stoi(pos_args[2]);
    if (pos_args.size() >= 4) time_limit = std::stod(pos_args[3]);

    arch_mode = (mode == 1) ? 1 : 0;
    torch::manual_seed(seed);

    std::vector<std::string> act_funcs, aggg_funcs;
    std::vector<int> layer_sizes;
    if (!layers_override.empty()) {
        std::stringstream ss(layers_override);
        std::string tok;
        while (std::getline(ss, tok, ',')) { trim(tok); if (!tok.empty()) layer_sizes.push_back(std::stoi(tok)); }
        act_funcs.resize(layer_sizes.size(), "relu");
        act_funcs.front() = "identity";
        act_funcs.back() = "identity";
        aggg_funcs.resize(layer_sizes.size(), "sum");
    } else {
        read_config("../config.txt", act_funcs, aggg_funcs, layer_sizes);
    }

    int input_dim = layer_sizes.front();
    int output_dim = layer_sizes.back();
    int64_t total_params = 0;
    for (size_t i = 0; i + 1 < layer_sizes.size(); ++i)
        total_params += static_cast<int64_t>(layer_sizes[i] + 1) * layer_sizes[i + 1];

    auto [X, Y] = read_csv_data(data_path, input_dim, output_dim, seed);

    int n_train_full = static_cast<int>(X.size(0) * 0.8);
    int n_test = X.size(0) - n_train_full;

    auto X_train_raw = X.slice(0, 0, n_train_full);
    auto Y_train_raw = Y.slice(0, 0, n_train_full);
    auto X_test_raw = X.slice(0, n_train_full, X.size(0));
    auto Y_test_raw = Y.slice(0, n_train_full, Y.size(0));

    if (n_samples_arg > 0 && n_samples_arg < n_train_full) {
        X_train_raw = X_train_raw.slice(0, 0, n_samples_arg);
        Y_train_raw = Y_train_raw.slice(0, 0, n_samples_arg);
    }
    int n_samples = X_train_raw.size(0);

    const double eps = 1e-6;
    torch::Tensor X_mean = X_train_raw.mean(0, true);
    torch::Tensor X_std = X_train_raw.std(0, false, true) + eps;
    torch::Tensor X_train = (X_train_raw - X_mean) / X_std;
    torch::Tensor X_test = (X_test_raw - X_mean) / X_std;

    double y_mean_val = 0.0, y_std_val = 1.0;
    torch::Tensor Y_train = Y_train_raw, Y_test = Y_test_raw;
    torch::Tensor Y_mean = torch::zeros({1, output_dim}), Y_std = torch::ones({1, output_dim});

    if (!is_classification) {
        Y_mean = Y_train_raw.mean(0, true);
        Y_std = Y_train_raw.std(0, false, true) + eps;
        Y_train = (Y_train_raw - Y_mean) / Y_std;
        Y_test = (Y_test_raw - Y_mean) / Y_std;
        y_mean_val = Y_mean[0][0].item<double>();
        y_std_val = Y_std[0][0].item<double>();
    }

    if (!quiet) {
        std::cout << "Dataset: " << data_path << " | Task: " << (is_classification ? "CLS" : "REG")
                  << " | Seed=" << seed << " | n_train=" << n_samples << ", n_test=" << n_test
                  << " | Params=" << total_params << " | Mode=" << mode << std::endl;
    }

    // ====== BASELINE PYTORCH ADAMW (STRONG) ======
    int epochs = (epochs_override > 0) ? epochs_override : (n_samples >= 500 ? 150 : 1200);
    auto t0_torch = std::chrono::high_resolution_clock::now();
    StdNeuralNetwork model(layer_sizes, {act_funcs.begin() + 1, act_funcs.end()});
    model.train_model_strong(X_train, Y_train, is_classification, epochs, 0.005, 1e-4, 256, false, -1, 0.0, pos_weight);
    double time_torch = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0_torch).count();

    auto torch_tr = evaluate_torch_model(model, X_train, Y_train_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
    auto torch_te = evaluate_torch_model(model, X_test, Y_test_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
    auto [torch_l1, torch_sp] = model.weight_stats();
    auto torch_init_weights = model.extract_weights(layer_sizes);

    if (!quiet) {
        std::cout << std::fixed << std::setprecision(4);
        if (!is_classification) {
            std::cout << "PyTorch AdamW (" << time_torch << "s): TestMAE=" << torch_te.mae
                      << " RMSE=" << torch_te.rmse << " R2=" << torch_te.r2
                      << " MonoViol=" << torch_te.mono_viol_pct << "% Sparse=" << torch_sp << "%" << std::endl;
        } else {
            std::cout << "PyTorch AdamW (" << time_torch << "s): TestAcc=" << torch_te.accuracy
                      << "% F1=" << torch_te.f1 << "% LogLoss=" << torch_te.log_loss
                      << " FairDisp=" << torch_te.fair_pred_disp << "%" << std::endl;
        }
    }

    // ====== MODES 3, 4, 5 (Scalable MIP / Hybrid / Ternary) ======
    if (mode == 3 || mode == 4 || mode == 5) {
        try {
            ScalableBCDConfig cfg;
            cfg.sweeps = bcd_sweeps;
            cfg.batch_size = batch_size;
            cfg.delta = delta;
            cfg.lambda_l1 = lambda_reg;
            cfg.target_step = target_step;
            cfg.neuron_time_limit = time_limit;
            cfg.lp_time_limit = 30.0;
            cfg.num_threads = num_threads;
            cfg.is_classification = is_classification;
            cfg.use_convex_bce = use_convex_bce;
            cfg.use_sensitivity = use_sensitivity;
            cfg.do_finetune = do_finetune;
            cfg.finetune_epochs = ft_epochs;
            cfg.pos_weight = pos_weight;
            cfg.fair_col = fair_col;
            cfg.fair_eps = fair_eps;
            cfg.mono_col = mono_col;
            cfg.seed = seed;
            cfg.verbose = !quiet;

            auto t0_mip = std::chrono::high_resolution_clock::now();
            if (mode == 3) {
                run_scalable_bcd(model, X_train, Y_train, X_test, Y_train_raw, Y_test_raw, y_mean_val, y_std_val, cfg);
            } else if (mode == 4) {
                run_hybrid_compression(model, X_train, Y_train, X_test, Y_train_raw, Y_test_raw, y_mean_val, y_std_val, cfg);
            } else {
                // Mode 5: If --refine-ste is set, first train QAT-STE then refine its ternary weights via Exact MIP!
                if (refine_ste) {
                    torch::manual_seed(seed);
                    model.train_model_ternary_ste(X_train, Y_train, is_classification, epochs, 0.005, 256, false, pos_weight);
                }
                run_ternary_mip(model, X_train, Y_train, X_test, Y_train_raw, Y_test_raw, y_mean_val, y_std_val, cfg);
            }
            double time_mip = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0_mip).count();

            auto mip_tr = evaluate_torch_model(model, X_train, Y_train_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
            auto mip_te = evaluate_torch_model(model, X_test, Y_test_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
            auto [mip_l1, mip_sp] = model.weight_stats();

            std::vector<std::string> json_entries;
            json_entries.push_back(metrics_to_json("torch_dense", torch_tr, torch_te, torch_l1, torch_sp, time_torch));
            json_entries.push_back(metrics_to_json("annip", mip_tr, mip_te, mip_l1, mip_sp, time_mip));

            // Extra fair baselines depending on experiment type
            if (mode == 3 || mode == 4) {
                // Baseline 2: PyTorch + Magnitude Pruning (at exact matching sparsity %)
                StdNeuralNetwork mp_model(layer_sizes, {act_funcs.begin() + 1, act_funcs.end()});
                mp_model.load_weights_from_map(torch_init_weights, layer_sizes);
                mp_model.apply_magnitude_pruning(mip_sp / 100.0);
                auto mp_tr = evaluate_torch_model(mp_model, X_train, Y_train_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
                auto mp_te = evaluate_torch_model(mp_model, X_test, Y_test_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
                auto [mp_l1, mp_sp] = mp_model.weight_stats();
                json_entries.push_back(metrics_to_json("torch_mp", mp_tr, mp_te, mp_l1, mp_sp, 0.0));

                // Baseline 3: PyTorch + Magnitude Pruning + Masked Fine-Tune (STRONG fair baseline!)
                auto t0_mpft = std::chrono::high_resolution_clock::now();
                mp_model.train_model_masked_finetune(X_train, Y_train, is_classification, ft_epochs, 0.002, 1e-4, 256, pos_weight);
                double time_mpft = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0_mpft).count();
                auto mpft_tr = evaluate_torch_model(mp_model, X_train, Y_train_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
                auto mpft_te = evaluate_torch_model(mp_model, X_test, Y_test_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
                auto [mpft_l1, mpft_sp] = mp_model.weight_stats();
                json_entries.push_back(metrics_to_json("torch_mp_ft", mpft_tr, mpft_te, mpft_l1, mpft_sp, time_mpft));

                // Baseline 3B (Astra Ablation #6): Global MagPrune + 80ep FT + SAME Convex Output LP!
                {
                    auto t0_lp = std::chrono::high_resolution_clock::now();
                    ScalableBCDConfig lp_cfg = cfg;
                    lp_cfg.verbose = false;
                    solve_output_layer_lp(mp_model, X_train, Y_train, lp_cfg);
                    double t_lp = time_mpft + std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0_lp).count();
                    auto tr_m = evaluate_torch_model(mp_model, X_train, Y_train_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
                    auto te_m = evaluate_torch_model(mp_model, X_test, Y_test_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
                    auto [l1_m, sp_m] = mp_model.weight_stats();
                    json_entries.push_back(metrics_to_json("torch_mp_ft_lp", tr_m, te_m, l1_m, sp_m, t_lp));
                }

                // Baseline 3C (Astra Ablation #6): Layer-Matched MagPrune (exact per-layer sparsity of MIP!) + 80ep FT + LP
                {
                    auto layer_sp = model.per_layer_sparsities();
                    StdNeuralNetwork mpl_model(layer_sizes, {act_funcs.begin() + 1, act_funcs.end()});
                    mpl_model.load_weights_from_map(torch_init_weights, layer_sizes);
                    mpl_model.apply_layerwise_magnitude_pruning(layer_sp);
                    auto t0_mpl = std::chrono::high_resolution_clock::now();
                    mpl_model.train_model_masked_finetune(X_train, Y_train, is_classification, ft_epochs, 0.002, 1e-4, 256, pos_weight);
                    ScalableBCDConfig lp_cfg = cfg;
                    lp_cfg.verbose = false;
                    solve_output_layer_lp(mpl_model, X_train, Y_train, lp_cfg);
                    double t_mpl = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0_mpl).count();
                    auto tr_m = evaluate_torch_model(mpl_model, X_train, Y_train_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
                    auto te_m = evaluate_torch_model(mpl_model, X_test, Y_test_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
                    auto [l1_m, sp_m] = mpl_model.weight_stats();
                    json_entries.push_back(metrics_to_json("torch_mp_layer_ft_lp", tr_m, te_m, l1_m, sp_m, t_mpl));
                }

                // Baseline 4 (when fairness enabled): PyTorch + Soft Fairness Penalty
                if (fair_col >= 0 && fair_eps >= 0.0) {
                    torch::manual_seed(seed);
                    auto t0_f = std::chrono::high_resolution_clock::now();
                    StdNeuralNetwork fair_torch(layer_sizes, {act_funcs.begin() + 1, act_funcs.end()});
                    fair_torch.train_model_strong(X_train, Y_train, is_classification, epochs, 0.005, 1e-4, 256, false,
                                                  fair_col, fair_penalty, pos_weight);
                    double time_f = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0_f).count();
                    auto f_tr = evaluate_torch_model(fair_torch, X_train, Y_train_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
                    auto f_te = evaluate_torch_model(fair_torch, X_test, Y_test_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
                    auto [f_l1, f_sp] = fair_torch.weight_stats();
                    json_entries.push_back(metrics_to_json("torch_fair_soft", f_tr, f_te, f_l1, f_sp, time_f));
                }
            } else if (mode == 5) {
                // Baseline 2: PyTorch Ternary PTQ (1.58-bit rounding of dense model)
                StdNeuralNetwork ptq_model(layer_sizes, {act_funcs.begin() + 1, act_funcs.end()});
                ptq_model.load_weights_from_map(torch_init_weights, layer_sizes);
                ptq_model.quantize_ternary_ptq(false);
                auto ptq_tr = evaluate_torch_model(ptq_model, X_train, Y_train_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
                auto ptq_te = evaluate_torch_model(ptq_model, X_test, Y_test_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
                auto [ptq_l1, ptq_sp] = ptq_model.weight_stats();
                json_entries.push_back(metrics_to_json("torch_ptq", ptq_tr, ptq_te, ptq_l1, ptq_sp, 0.0));

                // Baseline 2B (Astra Ablation #6): PyTorch Ternary RTN + SAME 8,000-sample Output Convex LP!
                {
                    auto t0_plp = std::chrono::high_resolution_clock::now();
                    ScalableBCDConfig lp_cfg = cfg;
                    lp_cfg.verbose = false;
                    solve_output_layer_lp(ptq_model, X_train, Y_train, lp_cfg);
                    double t_plp = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0_plp).count();
                    auto tr_m = evaluate_torch_model(ptq_model, X_train, Y_train_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
                    auto te_m = evaluate_torch_model(ptq_model, X_test, Y_test_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
                    auto [l1_m, sp_m] = ptq_model.weight_stats();
                    json_entries.push_back(metrics_to_json("torch_ptq_lp", tr_m, te_m, l1_m, sp_m, t_plp));
                }

                // Baseline 3: PyTorch Ternary QAT with Straight-Through Estimator (BitNet / TWN strong baseline!)
                torch::manual_seed(seed);
                auto t0_ste = std::chrono::high_resolution_clock::now();
                StdNeuralNetwork ste_model(layer_sizes, {act_funcs.begin() + 1, act_funcs.end()});
                ste_model.train_model_ternary_ste(X_train, Y_train, is_classification, epochs, 0.005, 256, false, pos_weight);
                double time_ste = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0_ste).count();
                auto ste_tr = evaluate_torch_model(ste_model, X_train, Y_train_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
                auto ste_te = evaluate_torch_model(ste_model, X_test, Y_test_raw, is_classification, y_mean_val, y_std_val, fair_col, mono_col);
                auto [ste_l1, ste_sp] = ste_model.weight_stats();
                json_entries.push_back(metrics_to_json("torch_ste", ste_tr, ste_te, ste_l1, ste_sp, time_ste));
            }

            // Emit machine-readable JSON line for statistical significance runner
            std::cout << "JSON_RESULT:{" << "\"seed\":" << seed << ",\"mode\":" << mode;
            for (const auto& e : json_entries) std::cout << "," << e;
            std::cout << "}" << std::endl;
            return 0;
        } catch (GRBException& e) {
            std::cerr << "Gurobi Error code: " << e.getErrorCode() << ": " << e.getMessage() << std::endl;
            return 1;
        }
    }

    // ====== MODES 0, 1, 2 (Graph-based Formulation) ======
    auto weights = torch_init_weights;
    LayeredNetwork network(layer_sizes, act_funcs, aggg_funcs, weights, delta);
    std::vector<int> node_order = get_node_order(layer_sizes);

    try {
        if (mode == 0) {
            network.setup_network_inputs(X_train);
            network.set_all_weight_bounds(delta);
            network.set_node_bounds(n_samples, node_order, false);
            Formulation formulation(network, X_train, Y_train, node_order, -1, lambda_reg, 0.0, time_limit, !quiet);
            weights = formulation.optimize_();
            network.set_network_weights(weights);
        } else if (mode == 1) {
            turned_off_nodes.clear();
            network.setup_network_inputs(X_train);
            network.set_fixed_weight_bounds();
            network.set_node_bounds(n_samples, node_order, true);
            {
                Formulation formulation(network, X_train, Y_train, node_order, -1, 0.0, lambda_reg, time_limit, !quiet);
                weights = formulation.optimize_();
            }
            auto pruned_sizes = get_pruned_layer_sizes(layer_sizes, turned_off_nodes, *network.get_layers_map());
            if (!turned_off_nodes.empty()) {
                turned_off_nodes.clear();
                torch::manual_seed(seed);
                StdNeuralNetwork pruned_model(pruned_sizes, {act_funcs.begin() + 1, act_funcs.end()});
                pruned_model.train_model_strong(X_train, Y_train, is_classification, epochs, 0.005, 1e-4, 256, false);
                weights = pruned_model.extract_weights(pruned_sizes);
                layer_sizes = pruned_sizes;
                network = LayeredNetwork(layer_sizes, act_funcs, aggg_funcs, weights, delta);
                node_order = get_node_order(layer_sizes);
            }
        } else if (mode == 2) {
            int num_layers = network.get_num_layers();
            for (int sweep = 1; sweep <= bcd_sweeps; ++sweep) {
                for (int layer = num_layers - 2; layer >= 0; --layer) {
                    double layer_delta = (layer == num_layers - 2) ? std::max(delta, 2.0) : delta;
                    network.setup_network_inputs(X_train);
                    network.set_bcd_weight_bounds(layer, layer_delta);
                    network.set_node_bounds(n_samples, node_order, false);
                    Formulation formulation(network, X_train, Y_train, node_order, layer, lambda_reg, 0.0, time_limit, false);
                    weights = formulation.optimize_();
                    network.set_network_weights(weights);
                }
            }
        }

        auto [final_tr, _1] = evaluate_network(network, X_train, Y_train, node_order, output_dim);
        auto [final_te, out_te] = evaluate_network(network, X_test, Y_test, node_order, output_dim);
        auto [final_l1, final_sp] = compute_weight_stats(network);
        std::cout << "AFTER GUROBI -> Train MAE: " << final_tr * y_std_val
                  << " | Test MAE: " << final_te * y_std_val
                  << " | L1(W): " << final_l1 << " | Sparsity: " << final_sp << "%" << std::endl;
    } catch (GRBException& e) {
        std::cerr << "Gurobi Error code: " << e.getErrorCode() << ": " << e.getMessage() << std::endl;
        return 1;
    }

    return 0;
}
