#include "formulation.h"
#include <fstream>
#include <cmath>
#include <algorithm>
#include "globals.h"

std::vector<int> turned_off_nodes;

Formulation::Formulation(
    LayeredNetwork& layeredNetwork,
    const torch::Tensor& X,
    const torch::Tensor& Y,
    const std::vector<int>& node_order,
    int active_layer_arg,
    double lambda_l1_arg,
    double lambda_arch_arg,
    double time_limit,
    bool verbose
) : active_layer(active_layer_arg), lambda_l1(lambda_l1_arg), lambda_arch(lambda_arch_arg) {

    const bool bcd_mode = (active_layer >= 0);
    const bool prune_mode = (!bcd_mode && arch_mode == 1);
    const bool global_miqcp = (!bcd_mode && arch_mode == 0);

    model.getEnv().set(GRB_DoubleParam_TimeLimit, time_limit);
    model.getEnv().set(GRB_IntParam_LogToConsole, verbose ? 1 : 0);
    // Let Gurobi choose the best LP/MIP method automatically (avoid forcing PDHGGPU on MIP/MIQCP)
    model.getEnv().set(GRB_IntParam_Method, -1);
    model.getEnv().set(GRB_IntParam_Presolve, 2);
    if (global_miqcp) {
        model.getEnv().set(GRB_IntParam_NonConvex, 2);
        model.getEnv().set(GRB_IntParam_MIPFocus, 2);
    }

    const Graph& graph = layeredNetwork.get_graph();
    const auto* layersMap = layeredNetwork.get_layers_map();
    const int numNodes = layeredNetwork.get_num_nodes();
    const int numLayers = layeredNetwork.get_num_layers();

    p = X.size(1);
    q = Y.size(1);
    n = X.size(0);

    if (verbose) {
        std::cout << "(n, p, q) = (" << n << ", " << p << ", " << q << ")"
                  << " | mode=" << (bcd_mode ? ("BCD layer " + std::to_string(active_layer))
                                             : (prune_mode ? "ARCH_PRUNE" : "GLOBAL_MIQCP"))
                  << std::endl;
    }

    // Precompute exact current activations for every sample (used for warm start and BCD fixed layers)
    h_init.resize(n);
    for (int k = 0; k < n; ++k) {
        h_init[k] = compute_all_node_outputs(layeredNetwork, k, node_order);
    }

    // Store all current weights as w_fixed baseline
    for (const auto& edge : graph.get_edges()) {
        w_fixed[{edge.from, edge.to}] = edge.properties.weight;
    }

    // Create objective slack variables z >= 0
    z = new GRBVar*[q];
    for (int d = 0; d < q; ++d) {
        z[d] = new GRBVar[n];
        for (int k = 0; k < n; ++k) {
            z[d][k] = model.addVar(0.0, GRB_INFINITY, 0.0, GRB_CONTINUOUS,
                                   "z_" + std::to_string(d) + "_" + std::to_string(k));
        }
    }

    // Create node variables h[i][k] and (in prune_mode) pi[i]
    for (const auto& [i, node] : graph.get_nodes()) {
        int layer = layeredNetwork.get_node_layer(i);

        if (prune_mode) {
            pi[i] = model.addVar(0.0, 1.0, 0.0, GRB_BINARY, "pi_" + std::to_string(i));
            pi[i].set(GRB_DoubleAttr_Start, 1.0);
        }

        // In BCD mode, nodes in layers <= active_layer and all bias nodes are fixed constants
        bool is_fixed_node_bcd = bcd_mode && (layer <= active_layer || node.aggregation.name == "bias");
        if (is_fixed_node_bcd) {
            continue;
        }

        // In global_miqcp, input & bias nodes are constants — no need for h vars
        bool is_fixed_node_global = global_miqcp && (node.aggregation.name == "input" || node.aggregation.name == "bias");
        if (is_fixed_node_global) {
            continue;
        }

        h[i] = std::vector<GRBVar>(n);
        for (int k = 0; k < n; ++k) {
            double lb = node.lb_out[k];
            double ub = node.ub_out[k];
            // Ensure current value lies safely inside bounds (guard tiny float drift)
            double init_val = h_init[k][i];
            lb = std::min(lb, init_val - 1e-9);
            ub = std::max(ub, init_val + 1e-9);
            h[i][k] = model.addVar(lb, ub, 0.0, GRB_CONTINUOUS,
                                   "h_" + std::to_string(i) + "_" + std::to_string(k));
            h[i][k].set(GRB_DoubleAttr_Start, init_val);
        }
    }

    // Create weight variables w (and L1 auxiliary vars u_w, and bilinear theta only when truly needed)
    for (const auto& edge : graph.get_edges()) {
        int from = edge.from;
        int to = edge.to;
        int from_layer = layeredNetwork.get_node_layer(from);
        const NodeProperties& fromNode = graph.get_node(from);

        bool is_var_edge = global_miqcp || (bcd_mode && from_layer == active_layer);
        if (!is_var_edge) continue;

        double wl = edge.properties.wl;
        double wu = edge.properties.wu;
        double w0 = edge.properties.weight;
        wl = std::min(wl, w0);
        wu = std::max(wu, w0);

        w[{from, to}] = model.addVar(wl, wu, 0.0, GRB_CONTINUOUS,
                                     "w_" + std::to_string(from) + "_" + std::to_string(to));
        w[{from, to}].set(GRB_DoubleAttr_Start, w0);

        // L1 regularization on non-bias weights
        if (lambda_l1 > 0.0 && fromNode.aggregation.name != "bias") {
            double u_ub = std::max(std::abs(wl), std::abs(wu));
            u_w[{from, to}] = model.addVar(0.0, u_ub, 0.0, GRB_CONTINUOUS,
                                           "u_" + std::to_string(from) + "_" + std::to_string(to));
            u_w[{from, to}].set(GRB_DoubleAttr_Start, std::abs(w0));
        }

        // Only create bilinear theta in global_miqcp when fromNode is NOT input/bias
        if (global_miqcp && fromNode.aggregation.name != "input" && fromNode.aggregation.name != "bias") {
            theta[{from, to}] = std::vector<GRBVar>(n);
            for (int k = 0; k < n; ++k) {
                double hL = fromNode.lb_out[k];
                double hU = fromNode.ub_out[k];
                double tL = std::min({wl * hL, wu * hL, wl * hU, wu * hU});
                double tU = std::max({wl * hL, wu * hL, wl * hU, wu * hU});
                double t0 = w0 * h_init[k][from];
                tL = std::min(tL, t0 - 1e-9);
                tU = std::max(tU, t0 + 1e-9);
                theta[{from, to}][k] = model.addVar(tL, tU, 0.0, GRB_CONTINUOUS,
                    "theta_" + std::to_string(from) + "_" + std::to_string(to) + "_" + std::to_string(k));
                theta[{from, to}][k].set(GRB_DoubleAttr_Start, t0);
            }
        }
    }

    model.update();

    // L1 linearization constraints: u_w >= w and u_w >= -w
    for (const auto& [edge, u_var] : u_w) {
        model.addConstr(u_var >= w.at(edge),
                        "l1_pos_" + std::to_string(edge.first) + "_" + std::to_string(edge.second));
        model.addConstr(u_var >= -w.at(edge),
                        "l1_neg_" + std::to_string(edge.first) + "_" + std::to_string(edge.second));
    }

    // Exact bilinear constraints ONLY in global_miqcp for hidden-to-* edges
    // (No redundant manual McCormick — Gurobi generates its own tighter envelopes under NonConvex=2)
    if (global_miqcp) {
        for (const auto& [edge, t_vec] : theta) {
            int from = edge.first;
            int to = edge.second;
            for (int k = 0; k < n; ++k) {
                model.addQConstr(t_vec[k] == w.at(edge) * h.at(from)[k],
                    "bilinear_" + std::to_string(from) + "_" + std::to_string(to) + "_" + std::to_string(k));
            }
        }
    }

    // Objective function: MAE + regularization
    GRBLinExpr obj = 0.0;
    for (int d = 0; d < q; ++d) {
        for (int k = 0; k < n; ++k) {
            obj += z[d][k] * (1.0 / (n * q));
        }
    }

    // L1 regularization on variable weights (prevents z*=0, breaks ReLU scaling symmetry, induces sparsity)
    if (lambda_l1 > 0.0) {
        for (const auto& [edge, u_var] : u_w) {
            obj += lambda_l1 * u_var;
        }
    }

    // Architecture pruning penalty: ONLY on prunable hidden nodes (not fixed input/output/bias nodes)
    if (prune_mode) {
        for (const auto& [i, var] : pi) {
            if (layeredNetwork.is_prunable_node(i)) {
                obj += lambda_arch * var;
            }
        }
    }

    model.setObjective(obj, GRB_MINIMIZE);

    // Objective MAE linking constraints
    for (int k = 0; k < n; ++k) {
        for (int d = 0; d < q; ++d) {
            int d1 = numNodes - q + d;
            double y_kd = Y[k][d].item<double>();
            model.addConstr(z[d][k] >= y_kd - h.at(d1)[k],
                            "obj_constr_1_" + std::to_string(d) + "_" + std::to_string(k));
            model.addConstr(z[d][k] >= -y_kd + h.at(d1)[k],
                            "obj_constr_2_" + std::to_string(d) + "_" + std::to_string(k));
        }
    }

    // Linking node inputs and outputs
    for (int k = 0; k < n; ++k) {
        for (int j : node_order) {
            // Skip nodes whose outputs are fixed constants
            if (h.find(j) == h.end()) continue;
            const NodeProperties& node = graph.get_node(j);
            generate_node_output_constraints(layeredNetwork, j, k, node.activation, node.aggregation);
        }
    }

    // Architecture mode constraints (layer activation & non-empty hidden layers)
    if (prune_mode) {
        for (const auto& [layer, nodes] : *layersMap) {
            // Fix input layer (0) and output layer (numLayers - 1) to active
            if (layer == 0 || layer == numLayers - 1) {
                for (int node_id : nodes) {
                    model.addConstr(pi.at(node_id) == 1.0, "fix_io_" + std::to_string(node_id));
                }
                continue;
            }

            int biasNode = nodes.back();
            GRBLinExpr sumActiveNodes = 0.0;
            for (size_t idx = 0; idx < nodes.size() - 1; ++idx) {
                sumActiveNodes += pi.at(nodes[idx]);
            }

            // Require at least 1 active neuron per hidden layer (prevents collapsing a layer to size 0)
            model.addConstr(sumActiveNodes >= 1.0, "nonempty_layer_" + std::to_string(layer));
            model.addConstr(pi.at(biasNode) <= sumActiveNodes, "bias_ub_" + std::to_string(layer));
            model.addConstr(sumActiveNodes <= static_cast<double>(nodes.size()) * pi.at(biasNode),
                            "bias_lb_" + std::to_string(layer));
        }
    }

    model.update();
    stats.num_vars = model.get(GRB_IntAttr_NumVars);
    stats.num_constrs = model.get(GRB_IntAttr_NumConstrs);
    stats.num_bin_vars = model.get(GRB_IntAttr_NumBinVars);
    stats.num_qconstrs = model.get(GRB_IntAttr_NumQConstrs);
}

void Formulation::generate_node_output_constraints(
    const LayeredNetwork& layeredNetwork,
    int j, int k,
    const Activation& activation,
    const Aggregation& aggregation
) {
    const Graph& graph = layeredNetwork.get_graph();
    const bool bcd_mode = (active_layer >= 0);
    const bool prune_mode = (!bcd_mode && arch_mode == 1);
    const bool global_miqcp = (!bcd_mode && arch_mode == 0);

    // Helper to build pre-activation linear expression I_jk = sum_{i in N^-(j)} w_{ij} * h_{ik}
    auto build_pre_activation = [&]() -> GRBLinExpr {
        GRBLinExpr expr = 0.0;
        const auto& edges = graph.get_edges();
        for (size_t idx : graph.get_in_edge_indices(j)) {
            const auto& e = edges[idx];
            int i = e.from;
            if (bcd_mode) {
                int from_layer = layeredNetwork.get_node_layer(i);
                if (from_layer == active_layer) {
                    // w variable * known constant h_init[k][i] -> LINEAR!
                    expr += w.at({i, j}) * h_init[k][i];
                } else {
                    // fixed weight * h variable (or constant 1.0 if bias) -> LINEAR!
                    double wv = w_fixed.at({i, j});
                    if (h.find(i) == h.end()) {
                        expr += wv * h_init[k][i];
                    } else {
                        expr += wv * h.at(i)[k];
                    }
                }
            } else if (prune_mode) {
                expr += w_fixed.at({i, j}) * h.at(i)[k];
            } else {
                // global_miqcp
                const NodeProperties& fromNode = graph.get_node(i);
                if (fromNode.aggregation.name == "input" || fromNode.aggregation.name == "bias") {
                    // Input / bias is constant -> LINEAR in w (no bilinear theta needed!)
                    expr += w.at({i, j}) * h_init[k][i];
                } else {
                    expr += theta.at({i, j})[k];
                }
            }
        }
        return expr;
    };

    // Helper to compute exact current pre-activation I_jk^0 for warm-starting ReLU binaries
    auto compute_init_pre_activation = [&]() -> double {
        double acc = 0.0;
        const auto& edges = graph.get_edges();
        for (size_t idx : graph.get_in_edge_indices(j)) {
            const auto& e = edges[idx];
            acc += w_fixed.at({e.from, j}) * h_init[k][e.from];
        }
        return acc;
    };

    try {
        if (aggregation.name == "input" && activation.name == "identity") {
            double agg_value = h_init[k][j];
            if (prune_mode) {
                model.addConstr(h[j][k] == agg_value * pi[j],
                                "input_identity_" + std::to_string(j) + "_" + std::to_string(k));
            } else {
                model.addConstr(h[j][k] == agg_value,
                                "input_identity_" + std::to_string(j) + "_" + std::to_string(k));
            }
            return;
        }

        if (aggregation.name == "bias" && activation.name == "identity") {
            if (prune_mode) {
                model.addConstr(h[j][k] == pi[j],
                                "bias_const_" + std::to_string(j) + "_" + std::to_string(k));
            } else {
                model.addConstr(h[j][k] == 1.0,
                                "bias_const_" + std::to_string(j) + "_" + std::to_string(k));
            }
            return;
        }

        if (aggregation.name == "sum" && activation.name == "identity") {
            GRBLinExpr expr = build_pre_activation();
            if (prune_mode && layeredNetwork.is_prunable_node(j)) {
                const NodeProperties& node = graph.get_node(j);
                double I_min = node.lb_in[k];
                double I_max = node.ub_in[k];
                model.addConstr(h[j][k] <= I_max * pi[j],
                                "arch_ub1_" + std::to_string(j) + "_" + std::to_string(k));
                model.addConstr(h[j][k] >= I_min * pi[j],
                                "arch_lb1_" + std::to_string(j) + "_" + std::to_string(k));
                model.addConstr(h[j][k] <= expr - I_min * (1 - pi[j]),
                                "arch_ub2_" + std::to_string(j) + "_" + std::to_string(k));
                model.addConstr(h[j][k] >= expr - I_max * (1 - pi[j]),
                                "arch_lb2_" + std::to_string(j) + "_" + std::to_string(k));
            } else {
                model.addConstr(h[j][k] == expr,
                                "sum_identity_" + std::to_string(j) + "_" + std::to_string(k));
            }
            return;
        }

        // Exact ReLU formulation with 0 or 1 binary
        if (aggregation.name == "sum" && activation.name == "relu") {
            const NodeProperties& node = graph.get_node(j);
            double lb = node.lb_in[k];
            double ub = node.ub_in[k];
            double init_pre = compute_init_pre_activation();
            lb = std::min(lb, init_pre - 1e-9);
            ub = std::max(ub, init_pre + 1e-9);

            // Fast path for prune_mode when pre-activation is constant (e.g. Layer 1 with fixed weights & inputs)
            if (prune_mode && std::abs(ub - lb) < 1e-7) {
                double fixed_out = std::max(0.0, init_pre);
                model.addConstr(h[j][k] == fixed_out * pi[j],
                                "relu_const_arch_" + std::to_string(j) + "_" + std::to_string(k));
                return;
            }

            GRBLinExpr I_jk = build_pre_activation();

            if (lb >= 0.0) {
                // Neuron always active: h = I_jk (or I_jk * pi in prune_mode)
                if (prune_mode) {
                    model.addConstr(h[j][k] <= ub * pi[j],
                                    "relu_arch_ub1_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] >= lb * pi[j],
                                    "relu_arch_lb1_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] <= I_jk - lb * (1 - pi[j]),
                                    "relu_arch_ub2_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] >= I_jk - ub * (1 - pi[j]),
                                    "relu_arch_lb2_" + std::to_string(j) + "_" + std::to_string(k));
                } else {
                    model.addConstr(h[j][k] == I_jk,
                                    "relu_active_" + std::to_string(j) + "_" + std::to_string(k));
                }
            } else if (ub <= 0.0) {
                // Neuron always inactive: h = 0
                model.addConstr(h[j][k] == 0.0,
                                "relu_inactive_" + std::to_string(j) + "_" + std::to_string(k));
            } else {
                // General case: 1 binary variable s_relu (warm-started from current activation!)
                GRBVar s = model.addVar(0.0, 1.0, 0.0, GRB_BINARY,
                                        "s_relu_" + std::to_string(j) + "_" + std::to_string(k));
                s.set(GRB_DoubleAttr_Start, init_pre > 0.0 ? 1.0 : 0.0);

                model.addConstr(h[j][k] >= 0.0,
                                "relu_lb1_" + std::to_string(j) + "_" + std::to_string(k));

                if (prune_mode) {
                    model.addConstr(h[j][k] >= I_jk - ub * (1 - pi[j]),
                                    "relu_lb2_" + std::to_string(j) + "_" + std::to_string(k));
                } else {
                    model.addConstr(h[j][k] >= I_jk,
                                    "relu_lb2_" + std::to_string(j) + "_" + std::to_string(k));
                }

                model.addConstr(h[j][k] <= I_jk - lb * (1 - s),
                                "relu_ub1_" + std::to_string(j) + "_" + std::to_string(k));
                model.addConstr(h[j][k] <= ub * s,
                                "relu_ub2_" + std::to_string(j) + "_" + std::to_string(k));

                if (prune_mode) {
                    model.addConstr(h[j][k] <= ub * pi[j],
                                    "relu_arch_off_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(s <= pi[j],
                                    "relu_arch_s_" + std::to_string(j) + "_" + std::to_string(k));
                }
            }
            return;
        }

        // Exact Leaky ReLU formulation with fixed bounds and proper arch_mode relaxations
        if (aggregation.name == "sum" && activation.name == "leaky_relu") {
            const NodeProperties& node = graph.get_node(j);
            double lb = node.lb_in[k];
            double ub = node.ub_in[k];
            double init_pre = compute_init_pre_activation();
            lb = std::min(lb, init_pre - 1e-9);
            ub = std::max(ub, init_pre + 1e-9);
            double a = 0.01;

            if (prune_mode && std::abs(ub - lb) < 1e-7) {
                double fixed_out = std::max(a * init_pre, init_pre);
                model.addConstr(h[j][k] == fixed_out * pi[j],
                                "lrelu_const_arch_" + std::to_string(j) + "_" + std::to_string(k));
                return;
            }

            GRBLinExpr I_jk = build_pre_activation();

            if (lb >= 0.0) {
                if (prune_mode) {
                    model.addConstr(h[j][k] <= ub * pi[j],
                                    "lrelu_arch_ub_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] >= lb * pi[j],
                                    "lrelu_arch_lb_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] <= I_jk - lb * (1 - pi[j]),
                                    "lrelu_arch_ub2_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] >= I_jk - ub * (1 - pi[j]),
                                    "lrelu_arch_lb2_" + std::to_string(j) + "_" + std::to_string(k));
                } else {
                    model.addConstr(h[j][k] == I_jk,
                                    "lrelu_active_" + std::to_string(j) + "_" + std::to_string(k));
                }
            } else if (ub <= 0.0) {
                if (prune_mode) {
                    // Fixed: a > 0 and lb <= ub <= 0 => a*lb <= a*ub <= 0
                    double out_lb = a * lb;
                    double out_ub = a * ub;
                    model.addConstr(h[j][k] <= out_ub * pi[j],
                                    "lrelu_arch_ub_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] >= out_lb * pi[j],
                                    "lrelu_arch_lb_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] <= a * I_jk - out_lb * (1 - pi[j]),
                                    "lrelu_arch_ub2_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] >= a * I_jk - out_ub * (1 - pi[j]),
                                    "lrelu_arch_lb2_" + std::to_string(j) + "_" + std::to_string(k));
                } else {
                    model.addConstr(h[j][k] == a * I_jk,
                                    "lrelu_leaky_" + std::to_string(j) + "_" + std::to_string(k));
                }
            } else {
                GRBVar s = model.addVar(0.0, 1.0, 0.0, GRB_BINARY,
                                        "s_lrelu_" + std::to_string(j) + "_" + std::to_string(k));
                s.set(GRB_DoubleAttr_Start, init_pre > 0.0 ? 1.0 : 0.0);

                double out_lb = a * lb; // < 0
                double out_ub = ub;     // > 0

                if (prune_mode) {
                    // Properly relax both lower bounds when pi=0 and clamp h=0 when pi=0
                    model.addConstr(h[j][k] >= a * I_jk - a * ub * (1 - pi[j]),
                                    "lrelu_lb1_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] >= I_jk - ub * (1 - pi[j]),
                                    "lrelu_lb2_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] <= I_jk - (1.0 - a) * lb * (1 - s) - lb * (1 - pi[j]),
                                    "lrelu_ub1_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] <= a * I_jk + (1.0 - a) * ub * s - out_lb * (1 - pi[j]),
                                    "lrelu_ub2_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] <= out_ub * pi[j],
                                    "lrelu_arch_off_ub_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] >= out_lb * pi[j],
                                    "lrelu_arch_off_lb_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(s <= pi[j],
                                    "lrelu_arch_s_" + std::to_string(j) + "_" + std::to_string(k));
                } else {
                    model.addConstr(h[j][k] >= a * I_jk,
                                    "lrelu_lb1_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] >= I_jk,
                                    "lrelu_lb2_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] <= I_jk - (1.0 - a) * lb * (1 - s),
                                    "lrelu_ub1_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] <= a * I_jk + (1.0 - a) * ub * s,
                                    "lrelu_ub2_" + std::to_string(j) + "_" + std::to_string(k));
                }
            }
            return;
        }

        // Fallback: piecewise linear for other activations (properly sorted breakpoints within [lb_in, ub_in])
        if (aggregation.name == "sum") {
            const NodeProperties& node = graph.get_node(j);
            double lb = node.lb_in[k];
            double ub = node.ub_in[k];

            auto [raw_x, raw_y] = get_activation_values(activation.name, 20);
            std::vector<double> x_vals;
            x_vals.push_back(lb);
            for (double xv : raw_x) {
                if (xv > lb + 1e-9 && xv < ub - 1e-9) {
                    x_vals.push_back(xv);
                }
            }
            if (ub > lb + 1e-9) {
                x_vals.push_back(ub);
            } else {
                x_vals.push_back(lb + 1e-6);
            }

            std::vector<double> y_vals;
            y_vals.reserve(x_vals.size());
            for (double xv : x_vals) {
                y_vals.push_back(activation.func(torch::tensor(xv)).item<double>());
            }

            int num_pieces = static_cast<int>(x_vals.size()) - 1;

            std::vector<GRBVar> conv_coeff(num_pieces + 1);
            for (int seg = 0; seg <= num_pieces; ++seg) {
                conv_coeff[seg] = model.addVar(0.0, 1.0, 0.0, GRB_CONTINUOUS,
                    "conv_coeff_" + std::to_string(j) + "_" + std::to_string(k) + "_" + std::to_string(seg));
            }

            std::vector<GRBVar> chosen_segment(num_pieces);
            for (int seg = 0; seg < num_pieces; ++seg) {
                chosen_segment[seg] = model.addVar(0.0, 1.0, 0.0, GRB_BINARY,
                    "cseg_" + std::to_string(j) + "_" + std::to_string(k) + "_" + std::to_string(seg));
            }

            GRBLinExpr sum_segments = 0.0;
            for (int seg = 0; seg < num_pieces; ++seg) sum_segments += chosen_segment[seg];
            model.addConstr(sum_segments == 1.0);

            GRBLinExpr conv_comb = 0.0;
            for (int seg = 0; seg <= num_pieces; ++seg) conv_comb += conv_coeff[seg];
            model.addConstr(conv_comb == 1.0);

            GRBLinExpr input_combination = 0.0;
            for (int seg = 0; seg <= num_pieces; ++seg) input_combination += conv_coeff[seg] * x_vals[seg];

            GRBLinExpr input_sum = build_pre_activation();
            model.addConstr(input_sum == input_combination,
                            "input_comb_" + std::to_string(j) + "_" + std::to_string(k));

            GRBLinExpr output_combination = 0.0;
            for (int seg = 0; seg <= num_pieces; ++seg) output_combination += conv_coeff[seg] * y_vals[seg];

            double y_lower = *std::min_element(y_vals.begin(), y_vals.end());
            double y_upper = *std::max_element(y_vals.begin(), y_vals.end());

            if (prune_mode) {
                model.addConstr(h[j][k] <= output_combination - y_lower * (1 - pi[j]),
                                "pw_arch_ub_" + std::to_string(j) + "_" + std::to_string(k));
                model.addConstr(h[j][k] >= output_combination - y_upper * (1 - pi[j]),
                                "pw_arch_lb_" + std::to_string(j) + "_" + std::to_string(k));
                model.addConstr(h[j][k] <= y_upper * pi[j],
                                "pw_arch_ub2_" + std::to_string(j) + "_" + std::to_string(k));
                model.addConstr(h[j][k] >= y_lower * pi[j],
                                "pw_arch_lb2_" + std::to_string(j) + "_" + std::to_string(k));
            } else {
                model.addConstr(h[j][k] == output_combination,
                                "output_comb_" + std::to_string(j) + "_" + std::to_string(k));
            }

            model.addConstr(conv_coeff[0] <= chosen_segment[0],
                            "less_than_" + std::to_string(j) + "_" + std::to_string(k) + "_0");
            for (int seg = 1; seg < num_pieces; ++seg) {
                model.addConstr(conv_coeff[seg] <= chosen_segment[seg - 1] + chosen_segment[seg],
                                "less_than_" + std::to_string(j) + "_" + std::to_string(k) + "_" + std::to_string(seg));
            }
            model.addConstr(conv_coeff[num_pieces] <= chosen_segment[num_pieces - 1],
                            "less_than_" + std::to_string(j) + "_" + std::to_string(k) + "_" + std::to_string(num_pieces));
        }
    } catch (GRBException& e) {
        std::cerr << "Error code = " << e.getErrorCode() << ": " << e.getMessage() << std::endl;
        throw;
    }
}

std::unordered_map<std::pair<int, int>, double, pair_hash> Formulation::optimize_() {
    model.optimize();

    stats.status = model.get(GRB_IntAttr_Status);
    stats.sol_count = model.get(GRB_IntAttr_SolCount);
    stats.runtime = model.get(GRB_DoubleAttr_Runtime);

    if (stats.sol_count > 0) {
        stats.obj_val = model.get(GRB_DoubleAttr_ObjVal);
        if (stats.num_bin_vars > 0 || stats.num_qconstrs > 0) {
            stats.best_bound = model.get(GRB_DoubleAttr_ObjBound);
            stats.mip_gap = model.get(GRB_DoubleAttr_MIPGap);
        } else {
            // Pure LP
            stats.best_bound = stats.obj_val;
            stats.mip_gap = 0.0;
        }
    } else {
        std::cerr << "Warning: No feasible solution found (status=" << stats.status << "). Keeping initial weights." << std::endl;
        return w_fixed;
    }

    // Start from current weights and update only the optimized ones
    std::unordered_map<std::pair<int, int>, double, pair_hash> weights = w_fixed;
    for (const auto& [edge, var] : w) {
        weights[edge] = var.get(GRB_DoubleAttr_X);
    }

    for (const auto& [i, var] : pi) {
        if (var.get(GRB_DoubleAttr_X) < 0.5) {
            turned_off_nodes.push_back(i);
        }
    }

    return weights;
}

Formulation::~Formulation() {
    if (z != nullptr) {
        for (int d = 0; d < q; ++d) {
            delete[] z[d];
        }
        delete[] z;
    }
}

void Formulation::printActiveNodes() {
    for (const auto& [i, var] : pi) {
        std::cout << "Node: " << i << " - Active: " << var.get(GRB_DoubleAttr_X) << std::endl;
    }
}
