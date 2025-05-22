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
    
    //model.getEnv().set(GRB_DoubleParam_TimeLimit, 150);

    model.set(GRB_IntParam_MIPFocus, 1);      // Foco em soluções viáveis
    model.set(GRB_IntParam_Cuts, 2);          // Cortes agressivos
    model.set(GRB_DoubleParam_Heuristics, 0.5); // Mais tempo em heurísticas
    model.set(GRB_IntParam_Presolve, 1);      // Ativar presolve
    model.set(GRB_IntParam_NonConvex, 2);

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

    for(const auto& edge : graph.get_edges()){
        int from = edge.from;
        int to = edge.to;

        double wl = edge.properties.wl;
        double wu = edge.properties.wu;
        //std::cout << "Edge: " << from << " -> " << to << " - Weight: " << edge.properties.weight << std::endl;
        w[{from, to}] = model.addVar(wl, wu, 0.0, GRB_CONTINUOUS, "w_" + std::to_string(from) + "_" + std::to_string(to));
        w[{from, to}].set(GRB_DoubleAttr_Start, edge.properties.weight);
        
        theta[{from, to}] = std::vector<GRBVar>(n);
        for(int k = 0; k < n; ++k){
            theta[{from, to}][k] = model.addVar(-GRB_INFINITY, GRB_INFINITY, 0.0, GRB_CONTINUOUS, "theta_" + std::to_string(from) + "_" + std::to_string(to) + "_" + std::to_string(k));
        }
    }  

    model.update();

    // add constraints
    for(const auto& edge : graph.get_edges()){
        int from = edge.from;
        int to = edge.to;

        double wl = edge.properties.wl;
        double wu = edge.properties.wu;

        for(int k = 0; k < n; ++k){
            NodeProperties fromNode = graph.get_node(from);
            double hL = fromNode.lb_out[k];
            double hU = fromNode.ub_out[k];

            //std::cout << "(hL, hU) : " << "(" << hL << "," << hU << ")" << std::endl;

            model.addConstr(theta[{from, to}][k] >= wl * h[from][k] + w[{from, to}] * hL - wl * hL,
                        "McCormick_LB1_" + std::to_string(from) + "_" + std::to_string(to) + "_" + std::to_string(k));
            model.addConstr(theta[{from, to}][k] >= wu * h[from][k] + w[{from, to}] * hU - wu * hU,
                        "McCormick_LB2_" + std::to_string(from) + "_" + std::to_string(to) + "_" + std::to_string(k));
            model.addConstr(theta[{from, to}][k] <= wu * h[from][k] + w[{from, to}] * hL - wu * hL,
                        "McCormick_UB1_" + std::to_string(from) + "_" + std::to_string(to) + "_" + std::to_string(k));
            model.addConstr(theta[{from, to}][k] <= wl * h[from][k] + w[{from, to}] * hU - wl * hU,
                        "McCormick_UB2_" + std::to_string(from) + "_" + std::to_string(to) + "_" + std::to_string(k));

            int opcode[3] = {GRB_OPCODE_MULTIPLY, GRB_OPCODE_VARIABLE, GRB_OPCODE_VARIABLE};
            int parent[3] = {-1, 0, 0};
            
            GRBVar wVars[1] = {w[{from, to}]};
            GRBVar hVars[1] = {h[from][k]};
            
            double data[3];
            data[0] = 0.0;
            data[1] = static_cast<double>(wVars->index());
            data[2] = static_cast<double>(hVars->index());

            model.addGenConstrNL(theta[{from, to}][k], 3, opcode, data, parent, "theta_" + std::to_string(from) + "_" + std::to_string(to) + "_" + std::to_string(k));
        }
    } 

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
