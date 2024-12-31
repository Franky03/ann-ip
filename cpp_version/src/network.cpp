#include "network.h"

LayeredNetwork::LayeredNetwork(
    const std::vector<int>& layerSizes, 
    const std::vector<std::string>& act_funcs, 
    const std::vector<std::string>& agg_funcs,
    const std::unordered_map<std::pair<int, int>, double, pair_hash>& w_vals
){
    // add the bias node to each layer
    std::vector<int> adjustedLayerSizes = layerSizes;
    for(size_t i = 0; i < adjustedLayerSizes.size() - 1; ++i){
        adjustedLayerSizes[i] += 1;
    }

    // initialize graph
    network = Graph();

    int totalNodes = 0;
    std::vector<std::vector<int>> layerNodes;

    // create nodes for each layer
    for (size_t l = 0; l < adjustedLayerSizes.size(); ++l) {
        std::vector<int> nodesInLayer;
        for (int i = 0; i < adjustedLayerSizes[l]; ++i) {
            int nodeId = totalNodes++;
            network.add_node(nodeId, NodeProperties());
            nodesInLayer.push_back(nodeId);
        }
        layerNodes.push_back(nodesInLayer);
    }

    numNodes = totalNodes; // need this ? 

    // set the activation and aggregation functions all bias nodes
    for(int l = 0; l < layerNodes.size() - 1; ++l){
        NodeProperties props = NodeProperties();
        
        props.activation = get_activation_function("identity");
        props.aggregation = get_aggregation_function("bias");

        props.act_id = get_activation_id("identity");
        props.agg_id = get_aggregation_id("bias");
        network.set_node_attributes(layerNodes[l].back(), props);
    }

    for(int l = 0; l < layerNodes.size(); ++l){
        if (l > 0){
            for(auto u: layerNodes[l]){
                // consider if the node is regular node or if the layer is the output layer 
                if (u < layerNodes[l].back() || l == layerNodes.size() - 1){
                    NodeProperties props = NodeProperties();
                    props.activation = get_activation_function(act_funcs[l]);
                    props.act_id = get_activation_id(act_funcs[l]);
                    props.aggregation = get_aggregation_function(agg_funcs[l]);
                    props.agg_id = get_aggregation_id(agg_funcs[l]);
                    network.set_node_attributes(u, props);
                }
            }
        }
        

        if(l < layerNodes.size() - 1){
            auto bias_next = layerNodes[l + 1].back(); // identify the bias from de next layer

            for(int u : layerNodes[l]){
                // last regular layer connecting to the output layer
                if(l == layerNodes.size() - 2){
                    //connect all the nodes from the last regular layer to all the nodes in the output layer
                    for(auto v: layerNodes[l + 1]){
                        // take the weight from w_vals if it exists, otherwise use 0
                        double w = w_vals.count(std::make_pair(u, v)) > 0 ? w_vals.at(std::make_pair(u, v)) : 1.0;
                        double wu = std::max(1.0, w);
                        double wl = std::min(-1.0, w);

                        network.add_edge(u, v, w, wu, wl);

                    }
                }
                else {
                    // connect only the regular nodes from the current layer to the next layer (excluding the bias)
                    if(u != layerNodes[l].back()){
                       // for v in layer_nodes[l + 1][1:end-1]  # Excluir o último nó (bias) da próxima camada
                       for(auto v: layerNodes[l + 1]){
                            if(v == bias_next){
                                continue;
                            }
                           // take the weight from w_vals if it exists, otherwise use 0
                           double w = w_vals.count(std::make_pair(u, v)) > 0 ? w_vals.at(std::make_pair(u, v)) : 1.0;
                           double wu = std::max(1.0, w);
                           double wl = std::min(-1.0, w);

                           network.add_edge(u, v, w, wu, wl);
                       }
                    }

                    // connect the bias from the current layer to regular nodes in the next layer
                    if(u == layerNodes[l].back()){
                        for(auto v: layerNodes[l + 1]){
                            if(v != bias_next){
                                // take the weight from w_vals if it exists, otherwise use 0
                                double w = w_vals.count(std::make_pair(u, v)) > 0 ? w_vals.at(std::make_pair(u, v)) : 1.0;
                                double wu = std::max(1.0, w);
                                double wl = std::min(-1.0, w);

                                network.add_edge(u, v, w, wu, wl);
                            }
                        }
                    }

                }
                
            }
        }
    }
}

void LayeredNetwork::setup_network_inputs(torch::Tensor& X){
    int p = X.size(1);

    for(size_t i = 0; i < p; ++i){
        NodeProperties props = NodeProperties();
        props.activation = get_activation_function("identity");
        props.act_id = get_activation_id("identity");

        torch::Tensor inputColumn = X.select(1, i);
        auto aggFunction = InputAggregation(inputColumn);
        props.aggregation = [aggFunction](const torch::Tensor& wx, int k) {
            return aggFunction(wx, k); // Chama o operador() de InputAggregation
        };
        props.agg_id = 0;

        network.set_node_attributes(i, props);
    }
}

inline void LayeredNetwork::set_network_weights(std::vector<SimpleEdge> weights){
    for(auto& edge : weights){
       this->network.set_edge_weight(edge.from, edge.to, edge.properties.weight);
    }
}

Graph LayeredNetwork::get_graph() const {
    return network;
}

void compute_node_bounds(
    const LayeredNetwork& layeredNetwork,
    int k, const std::vector<int>& node_order,
    std::vector<double>& ub_in, std::vector<double>& lb_in,
    std::vector<double>& ub_out, std::vector<double>& lb_out
){
    const Graph& graph = layeredNetwork.get_graph();
    const auto& nodes = graph.get_nodes();

    ub_in.resize(nodes.size(), 0.0);
    lb_in.resize(nodes.size(), 0.0);
    ub_out.resize(nodes.size(), 0.0);
    lb_out.resize(nodes.size(), 0.0);

    for(int target: node_order){
        std::vector<double> wxl, wxu;

        for(const auto & edge: graph.get_edges()){
            if(edge.to == target){
                int source = edge.from;
                double wu = edge.properties.wu;
                double wl = edge.properties.wl;

                wxl.push_back(std::min({wl * lb_out[source], wu * lb_out[source], 
                                        wl * ub_out[source], wu * ub_out[source]}));
                wxu.push_back(std::max({wl * lb_out[source], wu * lb_out[source], 
                                        wl * ub_out[source], wu * ub_out[source]}));
            }
        }

        // get the activation and aggregation functions for the target node
        const auto& nodeProps = nodes.at(target);
        const auto& act = nodeProps.activation;
        const auto& agg = nodeProps.aggregation;

        // calculate the input and output bounds for the target node
        lb_in[target] = agg(torch::tensor(wxl), k).item<double>();
        ub_in[target] = agg(torch::tensor(wxu), k).item<double>();
        lb_out[target] = act(torch::tensor(lb_in[target])).item<double>();
        ub_out[target] = act(torch::tensor(ub_in[target])).item<double>();
    }
}

std::vector<double> compute_network_output(
    const LayeredNetwork& layeredNetwork, 
    int k, 
    const std::vector<int>& node_order, 
    int q
){
    const Graph& graph = layeredNetwork.get_graph();
    const auto& nodes = graph.get_nodes();
    std::vector<double> node_output(nodes.size(), 0.0);

    for (int target : node_order) {
        std::vector<double> wx;

        // calculate the weighted inputs for the target node
        for (const auto& edge : graph.get_edges()) {
            if (edge.to == target) {
                int source = edge.from;
                double w = edge.properties.weight;
                wx.push_back(w * node_output[source]);
            }
        }

        // get the activation and aggregation functions for the target node
        const auto& nodeProps = nodes.at(target);
        const auto& act = nodeProps.activation;
        const auto& agg = nodeProps.aggregation;

        // calculate the output for the target node

        node_output[target] = act(agg(torch::tensor(wx), k)).item<double>();
    }

    // return the output of the last layer
    return std::vector<double>(node_output.end() - q, node_output.end());
}

inline void LayeredNetwork::initialize_node_bounds(int n){
    for (auto& [nodeId, nodeProps] : this->network.get_nodes()) {
        nodeProps.ub_in = std::vector<double>(n, 0.0);
        nodeProps.lb_in = std::vector<double>(n, 0.0);
        nodeProps.ub_out = std::vector<double>(n, 0.0);
        nodeProps.lb_out = std::vector<double>(n, 0.0);
    }
}

void LayeredNetwork::set_node_bounds(int n, const std::vector<int>& node_order){
    initialize_node_bounds(n);

    for(int k = 0; k < n; ++k){
        // calculates the limit for point k
        std::vector<double> ub_in, lb_in, ub_out, lb_out;
        std::cout << "Calculating bounds for point " << k << std::endl;
        compute_node_bounds(*this, k, node_order, ub_in, lb_in, ub_out, lb_out);
        std::cout << "Bounds calculated for point " << k << std::endl;

        //print bounds
        for(int i = 0; i < ub_in.size(); ++i){
            std::cout << "Node " << i << " - ub_in: " << ub_in[i] << ", lb_in: " << lb_in[i] << ", ub_out: " << ub_out[i] << ", lb_out: " << lb_out[i] << std::endl;
        }

        for (auto& [nodeId, nodeProps] : this->network.get_nodes()) {
            std::cout << "Setting bounds for node " << nodeId << std::endl;
            nodeProps.ub_in[k] = ub_in[nodeId];
            nodeProps.lb_in[k] = lb_in[nodeId];
            nodeProps.ub_out[k] = ub_out[nodeId];
            nodeProps.lb_out[k] = lb_out[nodeId];
        }
    }
}