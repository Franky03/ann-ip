#include "network.h"

LayeredNetwork::LayeredNetwork(
    const std::vector<int>& layerSizes, 
    const std::vector<std::string>& act_funcs, 
    const std::vector<std::string>& agg_funcs,
    const std::vector<SimpleEdge>& weights
){
    numNodes = 0;
    for (int size : layerSizes) {
        numNodes += size;
    }



}

inline void LayeredNetwork::set_netowrk_weights(std::vector<SimpleEdge> weights){
    for(auto& edge : weights){
       this->network.set_edge_weight(edge.from, edge.to, edge.properties.weight);
    }
}




