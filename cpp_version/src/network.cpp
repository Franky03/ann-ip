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

        std::cout << "Activation function of node " << layerNodes[l].back() << ": identity" << std::endl;
        network.set_node_attributes(layerNodes[l].back(), props);
    }

    for(int l = 0; l < layerNodes.size(); ++l){
        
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

    printGraph(network);
}

inline void LayeredNetwork::set_network_weights(std::vector<SimpleEdge> weights){
    for(auto& edge : weights){
       this->network.set_edge_weight(edge.from, edge.to, edge.properties.weight);
    }
}

Graph LayeredNetwork::get_graph() const {
    return network;
}




