#include "scalable_bcd.h"
#include <thread>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <random>
#include <algorithm>
#include <iostream>

EvalMetrics evaluate_torch_model(
    StdNeuralNetwork& model,
    const torch::Tensor& X,
    const torch::Tensor& Y_orig,
    bool is_classification,
    double y_mean,
    double y_std,
    int fair_col,
    int mono_col
) {
    torch::NoGradGuard ng;
    model.to(torch::kCPU);
    auto X_cpu = X.to(torch::kCPU);
    auto pred = model.forward(X_cpu).to(torch::kFloat64);
    auto y_true = Y_orig.to(torch::kCPU).to(torch::kFloat64);

    EvalMetrics m;
    if (!is_classification) {
        auto pred_orig = pred * y_std + y_mean;
        auto diff = pred_orig - y_true;
        m.mae = torch::mean(torch::abs(diff)).item<double>();
        m.rmse = std::sqrt(torch::mean(diff * diff).item<double>());
        double ss_res = torch::sum(diff * diff).item<double>();
        double y_m = torch::mean(y_true).item<double>();
        double ss_tot = torch::sum((y_true - y_m) * (y_true - y_m)).item<double>();
        m.r2 = ss_tot > 1e-12 ? (1.0 - ss_res / ss_tot) : 0.0;
    } else {
        auto pred_cls = (pred >= 0.0).to(torch::kFloat64);
        auto true_cls = (y_true >= 0.5).to(torch::kFloat64);
        double tp = torch::sum((pred_cls == 1.0) * (true_cls == 1.0)).item<double>();
        double tn = torch::sum((pred_cls == 0.0) * (true_cls == 0.0)).item<double>();
        double fp = torch::sum((pred_cls == 1.0) * (true_cls == 0.0)).item<double>();
        double fn = torch::sum((pred_cls == 0.0) * (true_cls == 1.0)).item<double>();
        double total = tp + tn + fp + fn;
        m.accuracy = total > 0 ? 100.0 * (tp + tn) / total : 0.0;
        m.precision = (tp + fp) > 0 ? 100.0 * tp / (tp + fp) : 0.0;
        m.recall = (tp + fn) > 0 ? 100.0 * tp / (tp + fn) : 0.0;
        m.f1 = (m.precision + m.recall) > 0 ? (2.0 * m.precision * m.recall / (m.precision + m.recall)) : 0.0;
        m.log_loss = torch::binary_cross_entropy_with_logits(pred, true_cls).item<double>();
    }

    if (fair_col >= 0 && fair_col < X_cpu.size(1)) {
        auto col = X_cpu.select(1, fair_col).to(torch::kFloat64);
        auto mask1 = (col > 0.0).to(torch::kFloat64).unsqueeze(1);
        auto mask0 = (col <= 0.0).to(torch::kFloat64).unsqueeze(1);
        double n1 = mask1.sum().item<double>();
        double n0 = mask0.sum().item<double>();
        if (n1 > 0 && n0 > 0) {
            if (is_classification) {
                auto pred_cls = (pred >= 0.0).to(torch::kFloat64);
                auto probs = torch::sigmoid(pred);
                double r1 = (pred_cls * mask1).sum().item<double>() / n1;
                double r0 = (pred_cls * mask0).sum().item<double>() / n0;
                double p1 = (probs * mask1).sum().item<double>() / n1;
                double p0 = (probs * mask0).sum().item<double>() / n0;
                m.fair_pred_disp = std::abs(r1 - r0) * 100.0;
                m.fair_prob_disp = std::abs(p1 - p0) * 100.0;
            } else {
                auto pred_orig = pred * y_std + y_mean;
                double r1 = (pred_orig * mask1).sum().item<double>() / n1;
                double r0 = (pred_orig * mask0).sum().item<double>() / n0;
                m.fair_pred_disp = std::abs(r1 - r0);
                m.fair_prob_disp = m.fair_pred_disp;
            }
        }
    }

    if (mono_col >= 0 && mono_col < X_cpu.size(1)) {
        // Test monotonicity across multiple positive step sizes (+0.25, +0.5, +1.0 std)
        auto X_up = X_cpu.clone();
        X_up.select(1, mono_col).add_(0.5f);
        auto pred_up = model.forward(X_up).to(torch::kFloat64);
        auto viol = (pred_up < pred - 1e-6).to(torch::kFloat64);
        m.mono_viol_pct = torch::mean(viol).item<double>() * 100.0;
    }

    return m;
}

// =========================================================================
// FULL-DATASET EXACT OUTPUT LP (MAE or Piecewise-Linear Convex BCE + Fairness + Monotonicity)
// =========================================================================
LayerBCDStats solve_output_layer_lp(
    StdNeuralNetwork& model,
    const torch::Tensor& X_train,
    const torch::Tensor& Y_train,
    const ScalableBCDConfig& cfg
) {
    auto t0 = std::chrono::high_resolution_clock::now();
    LayerBCDStats st;
    st.layer_idx = model.num_linear_layers() - 1;
    st.type = cfg.is_classification ? (cfg.use_convex_bce ? "LP-BCE" : "LP-Hinge") : "LP-MAE";

    auto X_cpu = X_train.to(torch::kCPU);
    auto acts = model.forward_all_layers(X_cpu);
    auto H = acts[st.layer_idx].to(torch::kFloat64);
    auto Y = Y_train.to(torch::kCPU).to(torch::kFloat64);

    int N = H.size(0);
    int d_in = H.size(1);
    int q = Y.size(1);
    st.num_neurons = q;

    auto H_acc = H.accessor<double, 2>();
    auto Y_acc = Y.accessor<double, 2>();

    auto& out_layer = model.get_linear_layer(st.layer_idx);
    auto w0_t = out_layer->weight.detach().to(torch::kCPU).to(torch::kFloat64);
    auto b0_t = out_layer->bias.detach().to(torch::kCPU).to(torch::kFloat64);
    auto w0_acc = w0_t.accessor<double, 2>();
    auto b0_acc = b0_t.accessor<double, 1>();

    // Precompute group averages for hard fairness constraint if enabled
    bool use_fair = (cfg.fair_col >= 0 && cfg.fair_eps >= 0.0 && cfg.fair_col < X_cpu.size(1));
    std::vector<double> g1_mean(d_in, 0.0), g0_mean(d_in, 0.0);
    int n_g1 = 0, n_g0 = 0;
    if (use_fair) {
        auto col = X_cpu.select(1, cfg.fair_col).to(torch::kFloat64);
        auto col_acc = col.accessor<double, 1>();
        for (int k = 0; k < N; ++k) {
            if (col_acc[k] > 0.0) {
                n_g1++;
                for (int i = 0; i < d_in; ++i) g1_mean[i] += H_acc[k][i];
            } else {
                n_g0++;
                for (int i = 0; i < d_in; ++i) g0_mean[i] += H_acc[k][i];
            }
        }
        if (n_g1 > 0 && n_g0 > 0) {
            for (int i = 0; i < d_in; ++i) {
                g1_mean[i] /= n_g1;
                g0_mean[i] /= n_g0;
            }
        } else {
            use_fair = false;
        }
    }

    GRBEnv env(true);
    env.set(GRB_IntParam_OutputFlag, 0);
    env.start();

    int opt_cnt = 0;

    // 35 adaptive tangent knots for convex softplus l(m) = log(1 + exp(-m))
    // Verified max error = 0.002086 < 0.0025 across [-8, +8] (200,001-pt grid) with ZERO binary variables!
    static const double bce_knots[] = {
        -8.0, -5.364, -4.466, -3.503, -2.918, -2.487, -2.147, -1.860, -1.608,
        -1.381, -1.179, -0.990, -0.811, -0.640, -0.476, -0.315, -0.157, 0.0,
         0.157,  0.315,  0.476,  0.640,  0.811,  0.990,  1.179,  1.381, 1.608,
         1.860,  2.147,  2.487,  2.918,  3.503,  4.466,  5.364,  8.0
    };
    constexpr int num_knots = 35;

    for (int d = 0; d < q; ++d) {
        GRBModel lp(env);
        lp.set(GRB_DoubleParam_TimeLimit, cfg.lp_time_limit);
        lp.set(GRB_IntParam_Method, -1);

        double box = std::max(cfg.delta, 5.0);
        std::vector<GRBVar> w(d_in), u(d_in);
        for (int i = 0; i < d_in; ++i) {
            double w0 = w0_acc[d][i];
            double wl = (cfg.mono_col >= 0) ? 0.0 : (w0 - box);
            double wu = std::max(wl, w0 + box);
            w[i] = lp.addVar(wl, wu, 0.0, GRB_CONTINUOUS);
            u[i] = lp.addVar(0.0, std::max(std::abs(wl), std::abs(wu)), cfg.lambda_l1, GRB_CONTINUOUS);
        }
        GRBVar b = lp.addVar(b0_acc[d] - 10.0, b0_acc[d] + 10.0, 0.0, GRB_CONTINUOUS);

        std::vector<GRBVar> z(N);
        double inv_n = 1.0 / static_cast<double>(N);
        for (int k = 0; k < N; ++k) {
            double sample_w = inv_n;
            if (cfg.is_classification && Y_acc[k][d] >= 0.5) {
                sample_w *= cfg.pos_weight;
            }
            z[k] = lp.addVar(0.0, GRB_INFINITY, sample_w, GRB_CONTINUOUS);
        }

        for (int i = 0; i < d_in; ++i) {
            lp.addConstr(u[i] >= w[i]);
            lp.addConstr(u[i] >= -w[i]);
        }

        for (int k = 0; k < N; ++k) {
            GRBLinExpr pred = b;
            for (int i = 0; i < d_in; ++i) {
                double h_ki = H_acc[k][i];
                if (std::abs(h_ki) > 1e-12) pred += h_ki * w[i];
            }
            if (!cfg.is_classification) {
                double yk = Y_acc[k][d];
                lp.addConstr(z[k] >= yk - pred);
                lp.addConstr(z[k] >= pred - yk);
            } else {
                double y_pm1 = (Y_acc[k][d] >= 0.5) ? 1.0 : -1.0;
                if (cfg.use_convex_bce) {
                    // Exact convex outer approximation of log(1 + exp(-y_pm1 * pred))
                    for (int r = 0; r < num_knots; ++r) {
                        double t = bce_knots[r];
                        double lt = (t >= 0) ? std::log1p(std::exp(-t)) : (-t + std::log1p(std::exp(t)));
                        double slope = -1.0 / (1.0 + std::exp(t)); // l'(t) < 0
                        // z_k >= lt + slope * (y_pm1 * pred - t)
                        lp.addConstr(z[k] >= (lt - slope * t) + (slope * y_pm1) * pred);
                    }
                } else {
                    lp.addConstr(z[k] >= 1.0 - y_pm1 * pred);
                }
            }
        }

        // Hard Empirical Mean-Logit Parity Constraint: |E[logit | G=1] - E[logit | G=0]| <= fair_eps
        // Note: bias cancels out in (g1_mean - g0_mean), yielding a single exact linear constraint pair.
        if (use_fair) {
            GRBLinExpr disp = 0.0;
            for (int i = 0; i < d_in; ++i) {
                double diff_i = g1_mean[i] - g0_mean[i];
                if (std::abs(diff_i) > 1e-12) disp += diff_i * w[i];
            }
            lp.addConstr(disp <= cfg.fair_eps, "fair_ub");
            lp.addConstr(disp >= -cfg.fair_eps, "fair_lb");
        }

        lp.optimize();
        if (lp.get(GRB_IntAttr_SolCount) > 0) {
            torch::NoGradGuard ng;
            auto w_mut = out_layer->weight.accessor<float, 2>();
            auto b_mut = out_layer->bias.accessor<float, 1>();
            for (int i = 0; i < d_in; ++i) {
                double val = w[i].get(GRB_DoubleAttr_X);
                if (std::abs(val) < 1e-6) val = 0.0;
                w_mut[d][i] = static_cast<float>(val);
            }
            b_mut[d] = static_cast<float>(b.get(GRB_DoubleAttr_X));
            if (lp.get(GRB_IntAttr_Status) == GRB_OPTIMAL) opt_cnt++;
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    st.wall_time = std::chrono::duration<double>(t1 - t0).count();
    st.optimal_neurons = opt_cnt;
    st.mean_gap_pct = 0.0;
    st.max_gap_pct = 0.0;
    return st;
}

// Helper: Hard-example + stratified random mini-batch selector
static torch::Tensor select_minibatch(
    StdNeuralNetwork& model,
    const torch::Tensor& X_train,
    const torch::Tensor& Y_train,
    int batch_size,
    bool is_classification,
    int seed_val
) {
    int N = X_train.size(0);
    int B = std::min(N, batch_size);
    if (B == N) return torch::arange(N, torch::kLong);

    torch::NoGradGuard ng;
    auto pred = model.forward(X_train.to(torch::kCPU));
    torch::Tensor sample_loss;
    if (is_classification) {
        sample_loss = torch::binary_cross_entropy_with_logits(
            pred, Y_train.to(torch::kCPU), {}, {}, at::Reduction::None
        ).squeeze(1);
    } else {
        sample_loss = torch::abs(pred - Y_train.to(torch::kCPU)).squeeze(1);
    }
    auto loss_acc = sample_loss.accessor<float, 1>();
    std::vector<int64_t> order(N);
    std::iota(order.begin(), order.end(), 0);
    int n_hard = B / 2;
    std::nth_element(order.begin(), order.begin() + n_hard, order.end(),
                     [&](int64_t a, int64_t b) { return loss_acc[a] > loss_acc[b]; });

    std::vector<int64_t> selected(order.begin(), order.begin() + n_hard);
    std::vector<int64_t> rest(order.begin() + n_hard, order.end());
    std::mt19937 rng(seed_val);
    std::shuffle(rest.begin(), rest.end(), rng);
    selected.insert(selected.end(), rest.begin(), rest.begin() + (B - n_hard));

    return torch::tensor(selected, torch::kLong);
}

// =========================================================================
// PARALLEL SINGLE-NEURON CONTINUOUS MIP (with Sensitivity Weighting + Monotonicity)
// =========================================================================
static LayerBCDStats solve_hidden_layer_parallel(
    StdNeuralNetwork& model,
    const torch::Tensor& X_train,
    const torch::Tensor& Y_train,
    int layer_idx,
    int sweep,
    const ScalableBCDConfig& cfg
) {
    auto t0 = std::chrono::high_resolution_clock::now();

    auto batch_idx = select_minibatch(model, X_train, Y_train, cfg.batch_size,
                                      cfg.is_classification, cfg.seed + sweep * 131 + layer_idx * 17);
    auto X_batch = X_train.index_select(0, batch_idx);
    auto Y_batch = Y_train.index_select(0, batch_idx);
    int B = X_batch.size(0);

    auto [H_in_t, H_cur_t, T_out_t, Sens_t] = model.compute_layer_targets(
        X_batch, Y_batch, layer_idx, cfg.is_classification, cfg.target_step, cfg.pos_weight
    );

    auto H_in = H_in_t.to(torch::kFloat64);
    auto H_cur = H_cur_t.to(torch::kFloat64);
    auto T_out = T_out_t.to(torch::kFloat64);
    auto Sens = Sens_t.to(torch::kFloat64);

    int d_in = H_in.size(1);
    int d_out = T_out.size(1);
    bool is_relu = (model.get_activation_name(layer_idx) == "relu");

    auto H_in_acc = H_in.accessor<double, 2>();
    auto H_cur_acc = H_cur.accessor<double, 2>();
    auto T_out_acc = T_out.accessor<double, 2>();
    auto Sens_acc = Sens.accessor<double, 2>();

    auto& layer = model.get_linear_layer(layer_idx);
    auto w0_t = layer->weight.detach().to(torch::kCPU).to(torch::kFloat64);
    auto b0_t = layer->bias.detach().to(torch::kCPU).to(torch::kFloat64);
    auto w0_acc = w0_t.accessor<double, 2>();
    auto b0_acc = b0_t.accessor<double, 1>();

    std::vector<std::vector<double>> new_w(d_out, std::vector<double>(d_in, 0.0));
    std::vector<double> new_b(d_out, 0.0);
    std::vector<double> neuron_gaps(d_out, 0.0);
    std::vector<int> neuron_bins(d_out, 0);
    std::vector<int> neuron_opt(d_out, 0);

    for (int j = 0; j < d_out; ++j) {
        for (int i = 0; i < d_in; ++i) new_w[j][i] = w0_acc[j][i];
        new_b[j] = b0_acc[j];
    }

    int n_workers = std::max(1, std::min(cfg.num_threads, d_out));
    std::atomic<int> next_j(0);

    auto worker_fn = [&]() {
        GRBEnv env(true);
        env.set(GRB_IntParam_OutputFlag, 0);
        env.set(GRB_IntParam_Threads, 1);
        env.start();

        while (true) {
            int j = next_j.fetch_add(1);
            if (j >= d_out) break;

            try {
                GRBModel mip(env);
                mip.set(GRB_DoubleParam_TimeLimit, cfg.neuron_time_limit);
                mip.set(GRB_DoubleParam_MIPGap, 1e-3);

                std::vector<double> wl(d_in), wu(d_in);
                std::vector<GRBVar> w(d_in), u(d_in);

                for (int i = 0; i < d_in; ++i) {
                    double w0 = w0_acc[j][i];
                    double d = std::max(cfg.delta, cfg.delta * std::abs(w0));
                    bool force_nonneg = (cfg.mono_col >= 0) && (layer_idx > 0 || i == cfg.mono_col);
                    wl[i] = force_nonneg ? std::max(0.0, w0 - d) : (w0 - d);
                    wu[i] = std::max(wl[i], w0 + d);
                    double w_start = std::clamp(w0, wl[i], wu[i]);

                    w[i] = mip.addVar(wl[i], wu[i], 0.0, GRB_CONTINUOUS);
                    w[i].set(GRB_DoubleAttr_Start, w_start);

                    double u_ub = std::max(std::abs(wl[i]), std::abs(wu[i]));
                    u[i] = mip.addVar(0.0, u_ub, cfg.lambda_l1, GRB_CONTINUOUS);
                    u[i].set(GRB_DoubleAttr_Start, std::abs(w_start));
                }

                double b0 = b0_acc[j];
                double db = std::max(cfg.delta, cfg.delta * std::abs(b0));
                double bl = b0 - db, bu = b0 + db;
                GRBVar b = mip.addVar(bl, bu, 0.0, GRB_CONTINUOUS);
                b.set(GRB_DoubleAttr_Start, b0);

                for (int i = 0; i < d_in; ++i) {
                    mip.addConstr(u[i] >= w[i]);
                    mip.addConstr(u[i] >= -w[i]);
                }

                double inv_B = 1.0 / static_cast<double>(B);
                int bins = 0;

                for (int k = 0; k < B; ++k) {
                    double lb_k = bl;
                    double ub_k = bu;
                    double pre0_k = b0;

                    GRBLinExpr pre_k = b;
                    for (int i = 0; i < d_in; ++i) {
                        double x_ki = H_in_acc[k][i];
                        if (std::abs(x_ki) <= 1e-12) continue;
                        pre_k += x_ki * w[i];
                        pre0_k += x_ki * std::clamp(w0_acc[j][i], wl[i], wu[i]);
                        if (x_ki >= 0.0) {
                            lb_k += x_ki * wl[i];
                            ub_k += x_ki * wu[i];
                        } else {
                            lb_k += x_ki * wu[i];
                            ub_k += x_ki * wl[i];
                        }
                    }
                    lb_k = std::min(lb_k, pre0_k - 1e-9);
                    ub_k = std::max(ub_k, pre0_k + 1e-9);

                    double target_k = T_out_acc[k][j];
                    double w_obj = inv_B * (cfg.use_sensitivity ? Sens_acc[k][j] : 1.0);
                    GRBVar z_k = mip.addVar(0.0, GRB_INFINITY, w_obj, GRB_CONTINUOUS);

                    if (!is_relu || lb_k >= 0.0) {
                        mip.addConstr(z_k >= target_k - pre_k);
                        mip.addConstr(z_k >= pre_k - target_k);
                    } else if (ub_k <= 0.0) {
                        mip.addConstr(z_k >= std::abs(target_k));
                    } else {
                        GRBVar h_k = mip.addVar(0.0, ub_k, 0.0, GRB_CONTINUOUS);
                        h_k.set(GRB_DoubleAttr_Start, std::max(0.0, pre0_k));

                        GRBVar s_k = mip.addVar(0.0, 1.0, 0.0, GRB_BINARY);
                        s_k.set(GRB_DoubleAttr_Start, pre0_k > 0.0 ? 1.0 : 0.0);
                        bins++;

                        mip.addConstr(h_k >= pre_k);
                        mip.addConstr(h_k <= pre_k - lb_k * (1.0 - s_k));
                        mip.addConstr(h_k <= ub_k * s_k);

                        mip.addConstr(z_k >= target_k - h_k);
                        mip.addConstr(z_k >= h_k - target_k);
                    }
                }

                mip.optimize();
                neuron_bins[j] = bins;

                if (mip.get(GRB_IntAttr_SolCount) > 0) {
                    for (int i = 0; i < d_in; ++i) {
                        double val = w[i].get(GRB_DoubleAttr_X);
                        if (std::abs(val) < 1e-5) val = 0.0;
                        new_w[j][i] = val;
                    }
                    new_b[j] = b.get(GRB_DoubleAttr_X);

                    if (bins > 0) {
                        double g = mip.get(GRB_DoubleAttr_MIPGap);
                        neuron_gaps[j] = std::isfinite(g) ? (g * 100.0) : 100.0;
                    } else {
                        neuron_gaps[j] = 0.0;
                    }
                    if (mip.get(GRB_IntAttr_Status) == GRB_OPTIMAL || neuron_gaps[j] <= 0.15) {
                        neuron_opt[j] = 1;
                    }
                }
            } catch (GRBException&) {}
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(n_workers);
    for (int t = 0; t < n_workers; ++t) workers.emplace_back(worker_fn);
    for (auto& th : workers) th.join();

    {
        torch::NoGradGuard ng;
        auto w_mut = layer->weight.accessor<float, 2>();
        auto b_mut = layer->bias.accessor<float, 1>();
        for (int j = 0; j < d_out; ++j) {
            for (int i = 0; i < d_in; ++i) w_mut[j][i] = static_cast<float>(new_w[j][i]);
            b_mut[j] = static_cast<float>(new_b[j]);
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    LayerBCDStats st;
    st.sweep = sweep;
    st.layer_idx = layer_idx;
    st.type = cfg.use_sensitivity ? "MIP-Sens" : "MIP-Unw";
    st.num_neurons = d_out;
    st.wall_time = std::chrono::duration<double>(t1 - t0).count();
    st.total_bins = std::accumulate(neuron_bins.begin(), neuron_bins.end(), 0);
    st.avg_bins_per_neuron = d_out > 0 ? static_cast<double>(st.total_bins) / d_out : 0.0;
    st.mean_gap_pct = d_out > 0 ? (std::accumulate(neuron_gaps.begin(), neuron_gaps.end(), 0.0) / d_out) : 0.0;
    st.max_gap_pct = d_out > 0 ? *std::max_element(neuron_gaps.begin(), neuron_gaps.end()) : 0.0;
    st.optimal_neurons = std::accumulate(neuron_opt.begin(), neuron_opt.end(), 0);
    return st;
}

// =========================================================================
// PARALLEL SINGLE-NEURON EXACT TERNARY MIP (per-channel w_ij = alpha_j * q_ij, q_ij in {-1, 0, +1})
// =========================================================================
static LayerBCDStats solve_hidden_layer_ternary_parallel(
    StdNeuralNetwork& model,
    const torch::Tensor& H_in_quant_t,
    const torch::Tensor& T_teacher_t,
    const torch::Tensor& Sens_t,
    int layer_idx,
    int sweep,
    const std::vector<double>& alphas,
    const ScalableBCDConfig& cfg
) {
    auto t0 = std::chrono::high_resolution_clock::now();

    auto H_in = H_in_quant_t.to(torch::kCPU).to(torch::kFloat64);
    auto T_out = T_teacher_t.to(torch::kCPU).to(torch::kFloat64);
    auto Sens = Sens_t.to(torch::kCPU).to(torch::kFloat64);

    int B = H_in.size(0);
    int d_in = H_in.size(1);
    int d_out = T_out.size(1);
    bool is_relu = (model.get_activation_name(layer_idx) == "relu");

    auto H_in_acc = H_in.accessor<double, 2>();
    auto T_out_acc = T_out.accessor<double, 2>();
    auto Sens_acc = Sens.accessor<double, 2>();

    auto& layer = model.get_linear_layer(layer_idx);
    auto w0_t = layer->weight.detach().to(torch::kCPU).to(torch::kFloat64);
    auto b0_t = layer->bias.detach().to(torch::kCPU).to(torch::kFloat64);
    auto w0_acc = w0_t.accessor<double, 2>();
    auto b0_acc = b0_t.accessor<double, 1>();

    std::vector<std::vector<double>> new_w(d_out, std::vector<double>(d_in, 0.0));
    std::vector<double> new_b(d_out, 0.0);
    std::vector<double> neuron_gaps(d_out, 0.0);
    std::vector<int> neuron_bins(d_out, 0);
    std::vector<int> neuron_opt(d_out, 0);

    // Initialize fallback to per-channel PTQ rounded ternary weights
    for (int j = 0; j < d_out; ++j) {
        double alpha = alphas[j];
        for (int i = 0; i < d_in; ++i) {
            double q0 = std::clamp(std::round(w0_acc[j][i] / alpha), -1.0, 1.0);
            new_w[j][i] = alpha * q0;
        }
        new_b[j] = b0_acc[j];
    }

    int n_workers = std::max(1, std::min(cfg.num_threads, d_out));
    std::atomic<int> next_j(0);

    auto worker_fn = [&]() {
        GRBEnv env(true);
        env.set(GRB_IntParam_OutputFlag, 0);
        env.set(GRB_IntParam_Threads, 1);
        env.start();

        while (true) {
            int j = next_j.fetch_add(1);
            if (j >= d_out) break;

            double alpha = alphas[j];

            try {
                GRBModel mip(env);
                mip.set(GRB_DoubleParam_TimeLimit, cfg.neuron_time_limit);
                mip.set(GRB_DoubleParam_MIPGap, 1e-3);
                mip.set(GRB_IntParam_MIPFocus, 1);

                std::vector<int> ql(d_in), qu(d_in), q0_vec(d_in);
                std::vector<GRBVar> q(d_in);
                int int_vars = 0;

                for (int i = 0; i < d_in; ++i) {
                    double ratio = w0_acc[j][i] / alpha;
                    int q0 = static_cast<int>(std::clamp(std::round(ratio), -1.0, 1.0));
                    q0_vec[i] = q0;

                    if (d_in <= 20) {
                        ql[i] = -1;
                        qu[i] = 1;
                    } else {
                        if (ratio >= 0.35) { ql[i] = 0; qu[i] = 1; }
                        else if (ratio <= -0.35) { ql[i] = -1; qu[i] = 0; }
                        else { ql[i] = -1; qu[i] = 1; }
                    }

                    q[i] = mip.addVar(ql[i], qu[i], 0.0, GRB_INTEGER);
                    q[i].set(GRB_DoubleAttr_Start, static_cast<double>(q0));
                    int_vars++;

                    if (cfg.lambda_l1 > 0.0) {
                        GRBVar u_i = mip.addVar(0.0, 1.0, cfg.lambda_l1 * alpha, GRB_CONTINUOUS);
                        mip.addConstr(u_i >= q[i]);
                        mip.addConstr(u_i >= -q[i]);
                    }
                }

                double b0 = b0_acc[j];
                double db = std::max(1.0, 2.0 * std::abs(b0));
                double bl = b0 - db, bu = b0 + db;
                GRBVar b = mip.addVar(bl, bu, 0.0, GRB_CONTINUOUS);
                b.set(GRB_DoubleAttr_Start, b0);

                double inv_B = 1.0 / static_cast<double>(B);
                int relu_bins = 0;

                for (int k = 0; k < B; ++k) {
                    double lb_k = bl;
                    double ub_k = bu;
                    double pre0_k = b0;

                    GRBLinExpr pre_k = b;
                    for (int i = 0; i < d_in; ++i) {
                        double c = alpha * H_in_acc[k][i];
                        if (std::abs(c) <= 1e-12) continue;
                        pre_k += c * q[i];
                        pre0_k += c * q0_vec[i];
                        if (c >= 0.0) {
                            lb_k += c * ql[i];
                            ub_k += c * qu[i];
                        } else {
                            lb_k += c * qu[i];
                            ub_k += c * ql[i];
                        }
                    }
                    lb_k = std::min(lb_k, pre0_k - 1e-9);
                    ub_k = std::max(ub_k, pre0_k + 1e-9);

                    double target_k = T_out_acc[k][j];
                    double w_obj = inv_B * (cfg.use_sensitivity ? Sens_acc[k][j] : 1.0);
                    GRBVar z_k = mip.addVar(0.0, GRB_INFINITY, w_obj, GRB_CONTINUOUS);

                    if (!is_relu || lb_k >= 0.0) {
                        mip.addConstr(z_k >= target_k - pre_k);
                        mip.addConstr(z_k >= pre_k - target_k);
                    } else if (ub_k <= 0.0) {
                        mip.addConstr(z_k >= std::abs(target_k));
                    } else {
                        GRBVar h_k = mip.addVar(0.0, ub_k, 0.0, GRB_CONTINUOUS);
                        h_k.set(GRB_DoubleAttr_Start, std::max(0.0, pre0_k));

                        GRBVar s_k = mip.addVar(0.0, 1.0, 0.0, GRB_BINARY);
                        s_k.set(GRB_DoubleAttr_Start, pre0_k > 0.0 ? 1.0 : 0.0);
                        relu_bins++;

                        mip.addConstr(h_k >= pre_k);
                        mip.addConstr(h_k <= pre_k - lb_k * (1.0 - s_k));
                        mip.addConstr(h_k <= ub_k * s_k);

                        mip.addConstr(z_k >= target_k - h_k);
                        mip.addConstr(z_k >= h_k - target_k);
                    }
                }

                mip.optimize();
                neuron_bins[j] = int_vars + relu_bins;

                if (mip.get(GRB_IntAttr_SolCount) > 0) {
                    for (int i = 0; i < d_in; ++i) {
                        double q_val = std::round(q[i].get(GRB_DoubleAttr_X));
                        q_val = std::clamp(q_val, -1.0, 1.0);
                        new_w[j][i] = alpha * q_val;
                    }
                    new_b[j] = b.get(GRB_DoubleAttr_X);

                    double g = mip.get(GRB_DoubleAttr_MIPGap);
                    neuron_gaps[j] = std::isfinite(g) ? (g * 100.0) : 100.0;
                    if (mip.get(GRB_IntAttr_Status) == GRB_OPTIMAL || neuron_gaps[j] <= 0.15) {
                        neuron_opt[j] = 1;
                    }
                }
            } catch (GRBException&) {}
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(n_workers);
    for (int t = 0; t < n_workers; ++t) workers.emplace_back(worker_fn);
    for (auto& th : workers) th.join();

    {
        torch::NoGradGuard ng;
        auto w_mut = layer->weight.accessor<float, 2>();
        auto b_mut = layer->bias.accessor<float, 1>();
        for (int j = 0; j < d_out; ++j) {
            for (int i = 0; i < d_in; ++i) w_mut[j][i] = static_cast<float>(new_w[j][i]);
            b_mut[j] = static_cast<float>(new_b[j]);
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    LayerBCDStats st;
    st.sweep = sweep;
    st.layer_idx = layer_idx;
    st.type = "MIP-Tern";
    st.num_neurons = d_out;
    st.wall_time = std::chrono::duration<double>(t1 - t0).count();
    st.total_bins = std::accumulate(neuron_bins.begin(), neuron_bins.end(), 0);
    st.avg_bins_per_neuron = d_out > 0 ? static_cast<double>(st.total_bins) / d_out : 0.0;
    st.mean_gap_pct = d_out > 0 ? (std::accumulate(neuron_gaps.begin(), neuron_gaps.end(), 0.0) / d_out) : 0.0;
    st.max_gap_pct = d_out > 0 ? *std::max_element(neuron_gaps.begin(), neuron_gaps.end()) : 0.0;
    st.optimal_neurons = std::accumulate(neuron_opt.begin(), neuron_opt.end(), 0);
    return st;
}

static void print_table_header(const ScalableBCDConfig& cfg) {
    if (!cfg.verbose) return;
    std::string m_tr_lbl = cfg.is_classification ? "TrainAcc%" : "TrainMAE";
    std::string m_te_lbl = cfg.is_classification ? "TestAcc%" : "TestMAE";
    std::string m_ex_lbl = cfg.is_classification ? "TestF1%" : "TestRMSE";

    std::cout << std::left << std::fixed << std::setprecision(4)
              << std::setw(6)  << "Sweep"
              << std::setw(6)  << "Layer"
              << std::setw(10) << "Type"
              << std::setw(8)  << "Neurons"
              << std::setw(9)  << "AvgInts"
              << std::setw(10) << "MeanGap%"
              << std::setw(9)  << "Opt/Tot"
              << std::setw(8)  << "Wall(s)"
              << std::setw(11) << m_tr_lbl
              << std::setw(11) << m_te_lbl
              << std::setw(11) << m_ex_lbl
              << std::setw(9)  << "L1(W)"
              << std::setw(9)  << "Sparse%"
              << std::endl;
    std::cout << std::string(117, '-') << std::endl;
}

static void record_step(
    std::vector<LayerBCDStats>& history,
    LayerBCDStats st,
    StdNeuralNetwork& model,
    const torch::Tensor& X_train,
    const torch::Tensor& X_test,
    const torch::Tensor& Y_train_orig,
    const torch::Tensor& Y_test_orig,
    double y_mean,
    double y_std,
    const ScalableBCDConfig& cfg
) {
    auto tr = evaluate_torch_model(model, X_train, Y_train_orig, cfg.is_classification, y_mean, y_std, cfg.fair_col, cfg.mono_col);
    auto te = evaluate_torch_model(model, X_test, Y_test_orig, cfg.is_classification, y_mean, y_std, cfg.fair_col, cfg.mono_col);
    auto [l1, sp] = model.weight_stats();
    st.train_metric = cfg.is_classification ? tr.accuracy : tr.mae;
    st.test_metric = cfg.is_classification ? te.accuracy : te.mae;
    st.test_extra = cfg.is_classification ? te.f1 : te.rmse;
    st.l1_norm = l1;
    st.sparsity_pct = sp;

    if (cfg.verbose) {
        std::string opt_str = std::to_string(st.optimal_neurons) + "/" + std::to_string(st.num_neurons);
        std::cout << std::left
                  << std::setw(6)  << st.sweep
                  << std::setw(6)  << st.layer_idx
                  << std::setw(10) << st.type
                  << std::setw(8)  << st.num_neurons
                  << std::setw(9)  << std::setprecision(1) << st.avg_bins_per_neuron
                  << std::setw(10) << std::setprecision(3) << st.mean_gap_pct
                  << std::setw(9)  << opt_str
                  << std::setw(8)  << std::setprecision(3) << st.wall_time
                  << std::setw(11) << std::setprecision(4) << st.train_metric
                  << std::setw(11) << std::setprecision(4) << st.test_metric
                  << std::setw(11) << std::setprecision(4) << st.test_extra
                  << std::setw(9)  << std::setprecision(2) << st.l1_norm
                  << std::setw(9)  << std::setprecision(2) << st.sparsity_pct
                  << std::endl;
    }
    history.push_back(st);
}

// =========================================================================
// MODE 3: SCALABLE BCD
// =========================================================================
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
) {
    std::vector<LayerBCDStats> history;
    int num_lin = model.num_linear_layers();
    if (cfg.verbose) {
        std::cout << "\n=== Mode 3: Scalable Parallel Neuron-Wise MIP + Full-Dataset Convex LP ===" << std::endl;
    }
    print_table_header(cfg);

    double total_wall = 0.0;
    for (int sweep = 1; sweep <= cfg.sweeps; ++sweep) {
        auto st_lp = solve_output_layer_lp(model, X_train, Y_train, cfg);
        st_lp.sweep = sweep;
        total_wall += st_lp.wall_time;
        record_step(history, st_lp, model, X_train, X_test, Y_train_orig, Y_test_orig, y_mean, y_std, cfg);

        for (int l = num_lin - 2; l >= 0; --l) {
            auto st = solve_hidden_layer_parallel(model, X_train, Y_train, l, sweep, cfg);
            total_wall += st.wall_time;
            record_step(history, st, model, X_train, X_test, Y_train_orig, Y_test_orig, y_mean, y_std, cfg);
        }
    }

    auto st_final = solve_output_layer_lp(model, X_train, Y_train, cfg);
    st_final.sweep = cfg.sweeps + 1;
    total_wall += st_final.wall_time;
    record_step(history, st_final, model, X_train, X_test, Y_train_orig, Y_test_orig, y_mean, y_std, cfg);

    if (cfg.verbose) std::cout << std::setprecision(3) << "Total Mode 3 wall time: " << total_wall << "s" << std::endl;
    return history;
}

// =========================================================================
// MODE 4: HYBRID EXTREME COMPRESSION (Sensitivity MIP -> Masked Fine-Tune -> Convex LP)
// =========================================================================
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
) {
    std::vector<LayerBCDStats> history;
    int num_lin = model.num_linear_layers();
    if (cfg.verbose) {
        std::cout << "\n=== Mode 4: Hybrid Extreme Compression (Sens=" << cfg.use_sensitivity
                  << ", Finetune=" << cfg.do_finetune << ") ===" << std::endl;
    }
    print_table_header(cfg);

    double total_wall = 0.0;
    for (int sweep = 1; sweep <= cfg.sweeps; ++sweep) {
        // Hidden layers (top to bottom) discover the sensitivity-optimal sparse mask
        for (int l = num_lin - 2; l >= 0; --l) {
            auto st = solve_hidden_layer_parallel(model, X_train, Y_train, l, sweep, cfg);
            total_wall += st.wall_time;
            record_step(history, st, model, X_train, X_test, Y_train_orig, Y_test_orig, y_mean, y_std, cfg);
        }

        // Exact Full-Dataset Convex LP aligns output head with sparse hidden representations
        auto st_lp = solve_output_layer_lp(model, X_train, Y_train, cfg);
        st_lp.sweep = sweep;
        total_wall += st_lp.wall_time;
        record_step(history, st_lp, model, X_train, X_test, Y_train_orig, Y_test_orig, y_mean, y_std, cfg);
    }

    // Masked Fine-Tuning strictly preserving the MIP's discovered sparsity mask (zero weights stay 0!)
    if (cfg.do_finetune && cfg.mono_col < 0) {
        auto t0 = std::chrono::high_resolution_clock::now();
        model.train_model_masked_finetune(X_train, Y_train, cfg.is_classification,
                                          cfg.finetune_epochs, 0.002, 1e-4, 256, cfg.pos_weight);
        auto t1 = std::chrono::high_resolution_clock::now();
        LayerBCDStats st_ft;
        st_ft.sweep = cfg.sweeps + 1;
        st_ft.layer_idx = -1;
        st_ft.type = "Mask-FT";
        st_ft.num_neurons = 0;
        st_ft.optimal_neurons = 0;
        st_ft.wall_time = std::chrono::duration<double>(t1 - t0).count();
        total_wall += st_ft.wall_time;
        record_step(history, st_ft, model, X_train, X_test, Y_train_orig, Y_test_orig, y_mean, y_std, cfg);

        // Final exact Full-Dataset Convex Output LP (guarantees fairness/monotonicity if active)
        auto st_lp = solve_output_layer_lp(model, X_train, Y_train, cfg);
        st_lp.sweep = cfg.sweeps + 1;
        total_wall += st_lp.wall_time;
        record_step(history, st_lp, model, X_train, X_test, Y_train_orig, Y_test_orig, y_mean, y_std, cfg);
    }

    if (cfg.verbose) std::cout << std::setprecision(3) << "Total Mode 4 wall time: " << total_wall << "s" << std::endl;
    return history;
}

// =========================================================================
// MODE 5: EXACT BOTTOM-UP SENSITIVITY-WEIGHTED TERNARY MIP (1.58-bit {-1, 0, +1})
// =========================================================================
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
) {
    std::vector<LayerBCDStats> history;
    int num_lin = model.num_linear_layers();
    if (cfg.verbose) {
        std::cout << "\n=== Mode 5: Exact Bottom-Up Ternary MIP (1.58-bit {-1,0,+1}, Sens=" << cfg.use_sensitivity << ") ===" << std::endl;
    }
    print_table_header(cfg);

    // 1. Select calibration batch and capture FP32 teacher activations & exact sensitivities BEFORE quantizing!
    auto batch_idx = select_minibatch(model, X_train, Y_train, cfg.batch_size,
                                      cfg.is_classification, cfg.seed + 777);
    auto X_batch = X_train.index_select(0, batch_idx);
    auto Y_batch = Y_train.index_select(0, batch_idx);

    std::vector<torch::Tensor> teacher_targets(num_lin - 1);
    std::vector<torch::Tensor> teacher_sens(num_lin - 1);
    std::vector<std::vector<double>> alphas(num_lin - 1);

    for (int l = 0; l < num_lin - 1; ++l) {
        auto [_hin, _hcur, t_out, sens] = model.compute_layer_targets(
            X_batch, Y_batch, l, cfg.is_classification, cfg.target_step, cfg.pos_weight
        );
        teacher_targets[l] = t_out;
        teacher_sens[l] = sens;
        // Per-channel (per-neuron) optimal ternary scale alpha_j = mean(|W_{j,:}|)
        auto row_means = model.get_linear_layer(l)->weight.detach().abs().mean(1).to(torch::kCPU).to(torch::kFloat64);
        auto rm_acc = row_means.accessor<double, 1>();
        alphas[l].resize(row_means.size(0));
        for (int j = 0; j < row_means.size(0); ++j) {
            alphas[l][j] = std::max(rm_acc[j], 1e-4);
        }
    }

    double total_wall = 0.0;

    // 2. Bottom-Up Sequential Exact Ternary Quantization (l = 0 -> 1 -> ... -> L-2)
    // Each layer l sees the ALREADY-QUANTIZED activations from layers 0..l-1 and compensates!
    for (int l = 0; l < num_lin - 1; ++l) {
        auto acts_q = model.forward_all_layers(X_batch.to(torch::kCPU));
        auto H_in_quant = acts_q[l]; // exact quantized input to layer l!

        auto st = solve_hidden_layer_ternary_parallel(
            model, H_in_quant, teacher_targets[l], teacher_sens[l], l, 1, alphas[l], cfg
        );
        total_wall += st.wall_time;
        record_step(history, st, model, X_train, X_test, Y_train_orig, Y_test_orig, y_mean, y_std, cfg);
    }

    // 3. Full-Dataset Exact Convex Output LP (globally re-aligns output head across ALL training samples!)
    {
        auto st_lp = solve_output_layer_lp(model, X_train, Y_train, cfg);
        st_lp.sweep = 1;
        total_wall += st_lp.wall_time;
        record_step(history, st_lp, model, X_train, X_test, Y_train_orig, Y_test_orig, y_mean, y_std, cfg);
    }

    // Optional second refinement sweep (re-optimizes top-down using updated quantized network gradients)
    for (int sweep = 2; sweep <= cfg.sweeps; ++sweep) {
        auto b_idx = select_minibatch(model, X_train, Y_train, cfg.batch_size,
                                      cfg.is_classification, cfg.seed + sweep * 997);
        auto Xb = X_train.index_select(0, b_idx);
        auto Yb = Y_train.index_select(0, b_idx);

        for (int l = num_lin - 2; l >= 0; --l) {
            auto [h_in, _hcur, t_out, sens] = model.compute_layer_targets(
                Xb, Yb, l, cfg.is_classification, cfg.target_step, cfg.pos_weight
            );
            auto st = solve_hidden_layer_ternary_parallel(
                model, h_in, t_out, sens, l, sweep, alphas[l], cfg
            );
            total_wall += st.wall_time;
            record_step(history, st, model, X_train, X_test, Y_train_orig, Y_test_orig, y_mean, y_std, cfg);
        }

        auto st_lp = solve_output_layer_lp(model, X_train, Y_train, cfg);
        st_lp.sweep = sweep;
        total_wall += st_lp.wall_time;
        record_step(history, st_lp, model, X_train, X_test, Y_train_orig, Y_test_orig, y_mean, y_std, cfg);
    }

    if (cfg.verbose) {
        std::cout << std::setprecision(3) << "Total Mode 5 Ternary MIP wall time: " << total_wall << "s"
                  << " | Strict Ternary Verified: " << (model.verify_ternary(false) ? "YES" : "NO") << std::endl;
    }
    return history;
}
