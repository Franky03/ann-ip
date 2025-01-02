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
    int numNodes;

    public:
        LayeredNetwork(
            const std::vector<int>& layerSizes, 
            const std::vector<std::string>& act_funcs, 
            const std::vector<std::string>& agg_funcs,
            const std::unordered_map<std::pair<int, int>, double, pair_hash>& w_vals = {}
        );
        
        inline void set_network_weights(std::vector<SimpleEdge> weights);
        inline void initialize_node_bounds(int n);
        void set_node_bounds(int n, const std::vector<int>& node_order);
        void setup_network_inputs(torch::Tensor& X);
        Graph get_graph() const;

        int get_num_nodes() const;
    
};

void compute_node_bounds(
    const LayeredNetwork& layeredNetwork, 
    int k, const std::vector<int>& node_order,
    std::vector<double>& ub_in, std::vector<double>& lb_in,
    std::vector<double>& ub_out, std::vector<double>& lb_out
);

std::vector<double> compute_network_output(
    const LayeredNetwork& layeredNetwork, 
    int k, 
    const std::vector<int>& node_order, 
    int q
);


#endif
