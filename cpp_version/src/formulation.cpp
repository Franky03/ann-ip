#include "formulation.h"
#include <fstream>
#include "globals.h"

std::vector<int> turned_off_nodes;

Formulation::Formulation(
    LayeredNetwork& layeredNetwork, 
    const torch::Tensor& X,
    const torch::Tensor& Y,
    std::vector<int> node_order
){
    
    model.getEnv().set(GRB_DoubleParam_TimeLimit, 150);
    
    const Graph& graph = layeredNetwork.get_graph();

    const auto* layersMap = layeredNetwork.get_layers_map();

    int numNodes = layeredNetwork.get_num_nodes();
    
    p = X.size(1);
    q = Y.size(1);

    n = X.size(0);

    std::cout << "(n, p, q) = (" << n << ", " << p << ", " << q << ")" << std::endl;

    // create variables
    z = new GRBVar*[q];
    for(int d = 0; d < q; ++d){
        z[d] = new GRBVar[n];
        for(int k = 0; k < n; ++k){
            z[d][k] = model.addVar(-GRB_INFINITY, GRB_INFINITY, 0.0, GRB_CONTINUOUS, "z_" + std::to_string(d) + "_" + std::to_string(k));
        }
    }

    for(const auto& [i, node]: graph.get_nodes()){
        h[i] = std::vector<GRBVar>(n);
        if (arch_mode){ 
          pi[i] = model.addVar(0.0, 1.0, 1.0, GRB_BINARY, "pi_" + std::to_string(i));
          pi[i].set(GRB_DoubleAttr_Start, 1.0);
        }
        
        for(int k = 0; k < n; ++k){
            h[i][k] = model.addVar(node.lb_out[k], node.ub_out[k], 0.0, GRB_CONTINUOUS,"h_" + std::to_string(i) + "_" + std::to_string(k));
        }
    }

    std::vector<double> quantized_values = {-1.0, 0.0, 1.0};
    int num_quant_values = quantized_values.size();


    for(const auto& edge : graph.get_edges()){
        int from = edge.from;
        int to = edge.to;

        double original_weight = edge.properties.weight;
        int closest_idx = 0;
        double min_dist = std::abs(quantized_values[0] - original_weight);
        for(int v_idx = 1; v_idx < num_quant_values; v_idx++) {
            double dist = std::abs(quantized_values[v_idx] - original_weight);
            if(dist < min_dist) {
                min_dist = dist;
                closest_idx = v_idx;
            }
        }

        // 2. Crie variáveis binárias ESPECÍFICAS para esta aresta
        std::vector<GRBVar> w_bins(num_quant_values);
        GRBLinExpr w_expr = 0.0;
        
        for(int v_idx = 0; v_idx < num_quant_values; v_idx++) {
            w_bins[v_idx] = model.addVar(0.0, 1.0, 0.0, GRB_BINARY, 
                "w_bin_" + std::to_string(from) + "_" + std::to_string(to) + "_" + std::to_string(v_idx));
            w_expr += quantized_values[v_idx] * w_bins[v_idx];
        }

         w_bins[closest_idx].set(GRB_DoubleAttr_Start, 1.0);

        // 3. Restrição de seleção única POR ARESTA
        GRBLinExpr sum_bins = 0;
        for(int v_idx = 0; v_idx < num_quant_values; v_idx++) {
            sum_bins += w_bins[v_idx];
        }
        model.addConstr(sum_bins == 1, "one_hot_" + std::to_string(from) + "_" + std::to_string(to));
        
        // 4. Vincule o peso à escolha binária
        w[{from, to}] = model.addVar(-GRB_INFINITY, GRB_INFINITY, 0.0, GRB_CONTINUOUS, 
                                "w_" + std::to_string(from) + "_" + std::to_string(to));
        model.addConstr(w[{from, to}] == w_expr, "w_quant_" + std::to_string(from) + "_" + std::to_string(to));
        
        theta[{from, to}] = std::vector<GRBVar>(n);
        for(int k = 0; k < n; ++k){

            NodeProperties fromNode = graph.get_node(from);
            double hL = fromNode.lb_out[k];
            double hU = fromNode.ub_out[k];

            theta[{from, to}][k] = model.addVar(-GRB_INFINITY, GRB_INFINITY, 0.0, GRB_CONTINUOUS, "theta_" + std::to_string(from) + "_" + std::to_string(to) + "_" + std::to_string(k));

            GRBLinExpr theta_expr = 0;
            std::vector<GRBVar> y_aux(num_quant_values);
            
            for(int v_idx = 0; v_idx < num_quant_values; v_idx++) {
                // Variável auxiliar = bin * h[from][k]
                y_aux[v_idx] = model.addVar(-GRB_INFINITY, GRB_INFINITY, 0.0, GRB_CONTINUOUS, "Y_aux_" + std::to_string(from) + "_" + std::to_string(to) + "_" + std::to_string(k) + "_" + std::to_string(v_idx));
                
                // Restrições de linearização do produto binário * contínuo
                model.addConstr(y_aux[v_idx] <= hU * w_bins[v_idx]);  // Upper bound
                model.addConstr(y_aux[v_idx] >= hL * w_bins[v_idx]);  // Lower bound
                model.addConstr(y_aux[v_idx] <= h[from][k] - hL * (1 - w_bins[v_idx])); 
                model.addConstr(y_aux[v_idx] >= h[from][k] - hU * (1 - w_bins[v_idx]));
                
                // Contribuição para theta: valor_quantizado * auxiliar
                theta_expr += quantized_values[v_idx] * y_aux[v_idx];
            }
            
            model.addConstr(theta[{from, to}][k] == theta_expr);
        }
        
    }  

    model.update();

    for(int j: node_order){
        NodeProperties node = graph.get_node(j);
        if(node.aggregation.name != "input" && node.aggregation.name != "bias"){
            for(int k = 0; k < n; ++k){
                double I_min = 0.0;
                double I_max = 0.0;
                
                for(const int& i: graph.get_in_neighbors(j)){
                    double wl = graph.get_edge(i, j).properties.wl;
                    double wu = graph.get_edge(i, j).properties.wu;
                    double hL = graph.get_node(i).lb_out[k];
                    double hU = graph.get_node(i).ub_out[k];

                    // Calcular min e max para theta_{ij,k}
                    double theta_min = std::min({wl * hL, wl * hU, wu * hL, wu * hU});
                    double theta_max = std::max({wl * hL, wl * hU, wu * hL, wu * hU});

                    I_min += theta_min;
                    I_max += theta_max;

                }

                GRBLinExpr I_jk = 0.0;
                for (const int& i : graph.get_in_neighbors(j)) {
                    I_jk += theta[{i, j}][k];
                }

                model.addConstr(I_jk >= I_min, "I_min_" + std::to_string(j) + "_" + std::to_string(k));
                model.addConstr(I_jk <= I_max, "I_max_" + std::to_string(j) + "_" + std::to_string(k));

            }
        }
    }

    // objective function
    GRBLinExpr obj = 0.0;
    for(int d = 0; d < q; ++d){
        for(int k = 0; k < n; ++k){
            obj += z[d][k] * (1.0 / n);
        }
    }

    model.setObjective(obj, GRB_MINIMIZE);

    // add objective function constraints
    for(int k=0; k < n; ++k){
        for(int d = 0; d < q; ++d){
            int d1 = numNodes - q + d; 
            model.addConstr(z[d][k] >= Y[k][d].item<double>() - h[d1][k], "obj_constr_1_" + std::to_string(d) + "_" + std::to_string(k));
            model.addConstr(z[d][k] >= -Y[k][d].item<double>() + h[d1][k], "obj_constr_2_" + std::to_string(d) + "_" + std::to_string(k));
        }
    }

    // linking node inputs and outputs
    for(int k = 0; k < n; ++k){
        for(int j : node_order){
            NodeProperties node = graph.get_node(j);
            Activation activation = node.activation;
            Aggregation aggregation = node.aggregation;

            generate_node_output_constraints(graph, j, k, activation, aggregation);
        }
    }

    // pi constraints -> for nodes on/off modeling

    if (arch_mode){

        for(const auto& [layer, nodes] : *layersMap){

            if((nodes.size() < q + 1)) {// || (layer == 0)){
                for(int i = 0; i < nodes.size(); ++i){
                    std::cout << "Layer " << layer << " - Node " << nodes[i] << " == 1" << std::endl;
                    model.addConstr(pi[nodes[i]] == 1.0);
                }

                continue;

            }

            int biasNode = nodes.back();

            GRBLinExpr sumActiveNodes = 0.0;

            for(size_t i = 0; i < nodes.size() - 1; ++i){
                sumActiveNodes += pi[nodes[i]];
            }

            model.addConstr(pi[biasNode] <= sumActiveNodes);
            model.addConstr(sumActiveNodes <= M * pi[biasNode]);
            
        }

    }

    // Save model to file
    model.write("model.lp");
}


void Formulation::generate_node_output_constraints(const Graph& graph, int j, int k, Activation& activation, Aggregation& aggregation){
    try {
        if(aggregation.name == "input" && activation.name == "identity"){
            auto& agg = aggregation.func;
            double agg_value = agg({}, k).item<double>();
            
            if(arch_mode){
                model.addConstr(h[j][k] == agg_value * pi[j], "input_identity_" + std::to_string(j) + "_" + std::to_string(k));
            } else {
                model.addConstr(h[j][k] == agg_value, "input_identity_" + std::to_string(j) + "_" + std::to_string(k));
            }

            return;
        }

        if(aggregation.name == "bias" && activation.name == "identity"){

            if(arch_mode){
                model.addConstr(h[j][k] == pi[j], "bias_const_" + std::to_string(j) + "_" + std::to_string(k));
            } else {
                model.addConstr(h[j][k] == 1.0, "bias_const_" + std::to_string(j) + "_" + std::to_string(k));
            }

            return;
        }

        if(aggregation.name == "sum" && activation.name == "identity"){
            GRBLinExpr expr = 0.0;

            for(const int& i: graph.get_in_neighbors(j)){
                expr += (1.0) * theta[{i, j}][k];
            }
            
            if(arch_mode){
                model.addQConstr(h[j][k] == expr * pi[j], "sum_identity_" + std::to_string(j) + "_" + std::to_string(k));
            } else {
                model.addConstr(h[j][k] == expr, "sum_identity_" + std::to_string(j) + "_" + std::to_string(k));
            }

            return;
        }

        // piecewise activation functions

        if(aggregation.name == "sum"){

            if(activation.name == "relu"){
                GRBLinExpr input_sum = 0.0;
                for(const auto& edge : graph.get_edges()){
                    if(edge.to == j){
                        input_sum += theta[{edge.from, j}][k];
                    }
                }

                NodeProperties node = graph.get_node(j);
                double L = node.lb_in[k];  // Limite inferior
                double U = node.ub_in[k];  // Limite superior

                // Variável binária auxiliar para estado da ReLU
                GRBVar z = model.addVar(0.0, 1.0, 0.0, GRB_BINARY, 
                                       "z_relu_" + std::to_string(j) + "_" + std::to_string(k));
                
                // Constantes Big-M (ajustadas para os limites do nó)
                double M1 = (U - L) + 1e-5;
                double M2 = std::max(std::abs(L), std::abs(U)) * 2;

                if(arch_mode) {
                    // Modo arquitetura: integração com pi[j]
                    model.addConstr(h[j][k] <= M2 * pi[j], "relu_arch_upper");
                    model.addConstr(h[j][k] >= 0, "relu_nonneg");

                    // Restrições ReLU com relaxamento quando neurônio inativo
                    model.addConstr(h[j][k] >= input_sum - M1*(1 - pi[j]), "relu_act1");
                    model.addConstr(h[j][k] <= U*z + M2*(1 - pi[j]), "relu_act2");
                    model.addConstr(input_sum <= U*z + M1*(1 - pi[j]), "relu_act3");
                    model.addConstr(input_sum >= L*(1 - z) - M1*(1 - pi[j]), "relu_act4");
                    model.addConstr(h[j][k] <= input_sum - L*(1 - z) + M2*(1 - pi[j]), "relu_act5");
                } else {
                    // Formulação padrão Big-M para ReLU
                    model.addConstr(h[j][k] >= 0, "relu_nonneg");
                    model.addConstr(h[j][k] >= input_sum, "relu_act1");
                    model.addConstr(h[j][k] <= U*z, "relu_act2");
                    model.addConstr(input_sum <= U*z, "relu_act3");
                    model.addConstr(input_sum >= L*(1 - z), "relu_act4");
                    model.addConstr(h[j][k] <= input_sum - L*(1 - z), "relu_act5");
                }
            }
            else {
                auto [x_vals, y_vals] = get_activation_values(activation.name, 20);

                int num_pieces = x_vals.size() - 1;

                // replacing domain with [-M, M] (and codomain accordingly)
                NodeProperties node = graph.get_node(j);
                x_vals[0] = node.lb_in[k];
                x_vals[num_pieces] = node.ub_in[k];
                y_vals[0] = activation.func(torch::tensor(node.lb_in[k])).item<double>();
                y_vals[num_pieces] = activation.func(torch::tensor(node.ub_in[k])).item<double>();

                // convex comb. coefficients
                std::vector<GRBVar> conv_coeff(num_pieces + 1);
                for(int seg = 0; seg <= num_pieces; ++seg){
                    conv_coeff[seg] = model.addVar(0.0, 1.0, 0.0, GRB_CONTINUOUS, "conv_coeff_" + std::to_string(j) + "_" + std::to_string(k) + "_" + std::to_string(seg));
                }

                // binary variables that represents a choice of a segment
                std::vector<GRBVar> chosen_segment(num_pieces);
                for(int seg = 0; seg < num_pieces; ++seg){
                    chosen_segment[seg] = model.addVar(0.0, 1.0, 0.0, GRB_BINARY, "cseg_" + std::to_string(j) + "_" + std::to_string(k) + "_" + std::to_string(seg));
                }

                // only one segment can be chosen
                GRBLinExpr sum_segments = 0.0;
                for(int seg = 0; seg < num_pieces; ++seg){
                    sum_segments += chosen_segment[seg];
                }
                model.addConstr(sum_segments == 1.0);

                // conv coeff variables must behave as convex combination
                GRBLinExpr conv_comb = 0.0;
                for(int seg = 0; seg <= num_pieces; ++seg){
                    conv_comb += conv_coeff[seg];
                }
                model.addConstr(conv_comb == 1.0);

                // input as a convex combination of points
                GRBLinExpr input_combination = 0;
                for(int seg = 0; seg <= num_pieces; seg++){
                    input_combination += (conv_coeff[seg] * x_vals[seg]);
                }

                GRBLinExpr input_sum = 0;
                for(auto& edge : graph.get_edges()){
                    if(edge.to == j){
                        input_sum += theta[{edge.from, j}][k];
                    }
                }

                model.addConstr(input_sum == input_combination, "input_comb_" + std::to_string(j) + "_" + std::to_string(k));

                // output as a convex combination of points

                GRBLinExpr output_combination = 0;
                for(int seg = 0; seg <= num_pieces; ++seg){
                    output_combination += (conv_coeff[seg] * y_vals[seg]);
                }
                
                if(arch_mode){
                    double M = 1e3;

                    //model.addConstr(h[j][k] <= output_combination + M * (1 - pi[j]), "lin_upper_" + std::to_string(j) + "_" + std::to_string(k));
                    //model.addConstr(h[j][k] >= output_combination - M * (1 - pi[j]), "lin_lower_" + std::to_string(j) + "_" + std::to_string(k));
                    //model.addConstr(h[j][k] <= M * pi[j], "zero_upper_" + std::to_string(j) + "_" + std::to_string(k));
                    //model.addConstr(h[j][k] >= -M * pi[j], "zero_lower_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addQConstr(h[j][k] == output_combination * pi[j], "output_comb_" + std::to_string(j) + "_" + std::to_string(k));
                } else {
                    model.addConstr(h[j][k] == output_combination, "output_comb_" + std::to_string(j) + "_" + std::to_string(k));
                }

                double y_lower = y_vals[0];
                double y_upper = y_vals[num_pieces];
                
                if(arch_mode){
                    model.addConstr(h[j][k] >= y_lower * pi[j], "piecewise_lb_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] <= y_upper * pi[j], "piecewise_ub_" + std::to_string(j) + "_" + std::to_string(k));
                } else {
                    model.addConstr(h[j][k] >= y_lower, "piecewise_lb_" + std::to_string(j) + "_" + std::to_string(k));
                    model.addConstr(h[j][k] <= y_upper, "piecewise_ub_" + std::to_string(j) + "_" + std::to_string(k));
                }

                // limits for the coefficients of the convex combination
                model.addConstr(conv_coeff[0] <= chosen_segment[0], "less_than_" + std::to_string(j) + "_" + std::to_string(k) + "_0");
                for(int seg = 1; seg < num_pieces; ++seg){
                    model.addConstr(conv_coeff[seg] <= chosen_segment[seg - 1] + chosen_segment[seg], "less_than_" + std::to_string(j) + "_" + std::to_string(k) + "_" + std::to_string(seg));
                }
                model.addConstr(conv_coeff[num_pieces] <= chosen_segment[num_pieces - 1], "less_than_" + std::to_string(j) + "_" + std::to_string(k) + "_" + std::to_string(num_pieces));
                }
        }
    } catch(GRBException e){
        std::cout << "Error code = " << e.getErrorCode() << std::endl;
        std::cout << e.getMessage() << std::endl;
        exit(0);
    }

    return;
}

std::unordered_map<std::pair<int, int>, double, pair_hash> Formulation::optimize_(){
    //std::cout << "Start values of w:  " << std::endl;
    //for(const auto& [edge, var] : w){
    //    std::cout << "w_" << edge.first << "_" << edge.second << " = " << var.get(GRB_DoubleAttr_Start) << std::endl;
    //}

    model.optimize();

    if (model.get(GRB_IntAttr_Status) == GRB_TIME_LIMIT) {
        std::cout << "Time limit reached." << std::endl;
    }
    if (model.get(GRB_IntAttr_SolCount) > 0) {
        std::cout << "Objective value: " << model.get(GRB_DoubleAttr_ObjVal) << std::endl;
    } else {
        std::cout << "No solution found." << std::endl;
    }

    std::unordered_map<std::pair<int, int>, double, pair_hash> weights;
    for(const auto& [edge, var] : w){
        weights[edge] = var.get(GRB_DoubleAttr_X);
    }

    for(const auto& [i, var] : pi){
        if(var.get(GRB_DoubleAttr_X) < 0.5){
            turned_off_nodes.push_back(i);
        }
    }

    return weights;
}

Formulation::~Formulation(){
    for(int d=0; d < q; ++d){
        delete[] z[d];
    }
    delete[] z;
}

void Formulation::printActiveNodes(){
    for(const auto& [i, var] : pi){
        std::cout << "Node: " << i << " - Active: " << var.get(GRB_DoubleAttr_X) << std::endl;
    }
}
