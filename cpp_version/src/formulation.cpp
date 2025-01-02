#include "formulation.h"

Formulation::Formulation(
    LayeredNetwork& layeredNetwork, 
    const torch::Tensor& X,
    const torch::Tensor& Y
){
    const Graph& graph = layeredNetwork.get_graph();
    int numNodes = layeredNetwork.get_num_nodes();
    
    p = X.size(1);
    n = X.size(0);
    q = Y.size(1);

    z = new GRBVar*[q];
    for(int d = 0; d < q; ++d){
        z[d] = model.addVars(n, GRB_CONTINUOUS);
    }

    for(const auto& [i, node]: graph.get_nodes()){
        h[i] = std::vector<GRBVar>(n);
        pi[i] = std::vector<GRBVar>(n);
        for(int k = 0; k < n; ++k){
            h[i][k] = model.addVar(node.lb_out[k], node.ub_out[k], 0.0, GRB_CONTINUOUS);
            pi[i][k] = model.addVar(0.0, 1.0, 0.0, GRB_BINARY);
        }
    }

    for(const auto& edge : graph.get_edges()){
        int from = edge.from;
        int to = edge.to;

        double wl = edge.properties.wl;
        double wu = edge.properties.wu;

        w[{from, to}] = model.addVar(wl, wu, 0.0, GRB_CONTINUOUS, "w_" + std::to_string(from) + "_" + std::to_string(to));
        w[{from, to}].set(GRB_DoubleAttr_Start, edge.properties.weight);

        theta[{from, to}] = std::vector<GRBVar>(n);
        for(int k = 0; k < n; ++k){
            theta[{from, to}][k] = model.addVar(0.0, GRB_INFINITY, 0.0, GRB_CONTINUOUS);

            NodeProperties fromNode = graph.get_node(from);
            double hL = fromNode.lb_out[k];
            double hU = fromNode.ub_out[k];

            model.addConstr(theta[{from, to}][k] >= wl * h[from][k] + w[{from, to}] * hL - wl * hL);
            model.addConstr(theta[{from, to}][k] >= wu * h[from][k] + w[{from, to}] * hU - wu * hU);
            model.addConstr(theta[{from, to}][k] <= wu * h[from][k] + w[{from, to}] * hL - wu * hL);
            model.addConstr(theta[{from, to}][k] <= w[{from, to}] * hU + wl * h[from][k] - wl * hU);

            // search how to change this bilinear constraint:
            model.addConstr(theta[{from, to}][k] == w[{from, to}] * h[from][k]);
        }
    }  

    // objective function
    GRBLinExpr obj = 0.0;
    // linearize the objective function
    for(int d = 0; d < q; ++d){
        for(int k = 0; k < n; ++k){
            obj += z[d][k] / n;
        }
    }

    model.setObjective(obj, GRB_MINIMIZE);

    // add objective function constraints
    for(int k=0; k < n; ++k){
        for(int d = 0; d < q; ++d){
            int d1 = numNodes - q + d; // nv(mg) - q + d
            model.addConstr(z[d][k] >= Y[k][d].item<double>() - h[d1][k]), "obj_constr_1_" + std::to_string(d) + "_" + std::to_string(k);
            model.addConstr(z[d][k] >= -Y[k][d].item<double>() + h[d1][k]), "obj_constr_2_" + std::to_string(d) + "_" + std::to_string(k);
        }
    }

    // Linking node inputs and outputs depending on their 
	// aggregation and activation functions



}

void Formulation::generate_node_output_constraints(Graph& graph, int j, int k, Activation& activation, Aggregation& aggregation){
    
}