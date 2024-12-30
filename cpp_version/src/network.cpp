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

    for (size_t l = 0; l < layerNodes.size(); ++l) {
        for (size_t idx = 0; idx < layerNodes[l].size(); ++idx) {
            int nodeId = layerNodes[l][idx];
            NodeProperties props;

            // configure node properties
            if (l < layerNodes.size() - 1 && idx == layerNodes[l].size() - 1) {
                // bias node
                props.activation = act_map["identity"];
                props.aggregation = agg_map["bias"];
            } else if (l > 0) {
                // regular node
                props.activation = act_map[act_funcs[l]];
                props.aggregation = agg_map[agg_funcs[l]];
            }

            network.set_node_attributes(nodeId, props);

            // add edges
            if (l < layerNodes.size() - 1) {
                for (size_t vIdx = 0; vIdx < layerNodes[l + 1].size(); ++vIdx) {
                    int v = layerNodes[l + 1][vIdx];
                    // exclude bias-to-bias edges
                    if (vIdx == layerNodes[l + 1].size() - 1 && l != layerNodes.size() - 2) {
                        continue;
                    }

                    network.add_edge(nodeId, v, w_vals.at({nodeId, v}));
                    network.set_edge_weight(nodeId, v, w_vals.at({nodeId, v}));
                }
            }
        }
    }

    // printa a rede
    printGraph(network);
}

inline void LayeredNetwork::set_netowrk_weights(std::vector<SimpleEdge> weights){
    for(auto& edge : weights){
       this->network.set_edge_weight(edge.from, edge.to, edge.properties.weight);
    }
}

Graph LayeredNetwork::get_graph() const {
    return network;
}




