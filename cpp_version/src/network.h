#ifndef LAYERED_NETWORK_H
#define LAYERED_NETWORK_H

#include "graph.h"

// pair_hash
struct pair_hash {
    template <typename T1, typename T2>
    std::size_t operator()(const std::pair<T1, T2>& pair) const {
        std::size_t h1 = std::hash<T1>()(pair.first);
        std::size_t h2 = std::hash<T2>()(pair.second);
        return h1 ^ (h2 << 1);
    }
};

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
