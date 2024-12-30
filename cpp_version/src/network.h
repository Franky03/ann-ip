#ifndef LAYERED_NETWORK_H
#define LAYERED_NETWORK_H

#include "utils.h"

class LayeredNetwork {
    Graph network;
    std::vector<std::vector<SimpleEdge>> adjacencyList;
    std::vector<NodeProperties> nodeProperties;
    int numNodes;

    public:
        LayeredNetwork(
            const std::vector<int>& layerSizes, 
            const std::vector<std::string>& act_funcs, 
            const std::vector<std::string>& agg_funcs,
            const std::unordered_map<std::pair<int, int>, double, pair_hash>& w_vals = {}
        );
        
        inline void set_netowrk_weights(std::vector<SimpleEdge> weights);
        Graph get_graph() const;

    
};

#endif