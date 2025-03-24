#ifndef LAYERED_NETWORK_H
#define LAYERED_NETWORK_H

#include "graph.h"

class LayeredNetwork {
    Graph network;
    int numNodes;

    std::unordered_map<int, std::vector<int>> layersMap;

    public:
        LayeredNetwork(
            const std::vector<int>& layerSizes, 
            const std::vector<std::string>& act_funcs, 
            const std::vector<std::string>& agg_funcs,
            const std::unordered_map<std::pair<int, int>, double, pair_hash>& w_vals = {}
        );
        
        void set_network_weights(std::unordered_map<std::pair<int, int>, double, pair_hash>);
        inline void initialize_node_bounds(int n);
        void set_node_bounds(int n, const std::vector<int>& node_order);
        void setup_network_inputs(torch::Tensor& X);
        Graph get_graph() const;

        int get_num_nodes() const;
        const std::unordered_map<int, std::vector<int>>* get_layers_map() const;
    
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
