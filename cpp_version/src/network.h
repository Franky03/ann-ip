#ifndef LAYERED_NETWORK_H
#define LAYERED_NETWORK_H

#include "graph.h"

class LayeredNetwork {
    Graph network;
    int numNodes;

    std::unordered_map<int, std::vector<int>> layersMap;
    std::unordered_map<int, int> nodeToLayer;

    public:
        LayeredNetwork(
            const std::vector<int>& layerSizes, 
            const std::vector<std::string>& act_funcs, 
            const std::vector<std::string>& agg_funcs,
            const std::unordered_map<std::pair<int, int>, double, pair_hash>& w_vals = {},
            double delta = 0.25
        );
        
        void set_network_weights(const std::unordered_map<std::pair<int, int>, double, pair_hash>& weights);
        void set_all_weight_bounds(double delta);
        void set_fixed_weight_bounds();
        void set_bcd_weight_bounds(int active_layer, double delta);
        inline void initialize_node_bounds(int n);
        void set_node_bounds(int n, const std::vector<int>& node_order, bool include_zero_for_prunable = false);
        void setup_network_inputs(torch::Tensor& X);
        const Graph& get_graph() const;

        int get_num_nodes() const;
        int get_num_layers() const;
        int get_node_layer(int node_id) const;
        bool is_prunable_node(int node_id) const;
        const std::unordered_map<int, std::vector<int>>* get_layers_map() const;
    
};

void compute_node_bounds(
    const LayeredNetwork& layeredNetwork, 
    int k, const std::vector<int>& node_order,
    std::vector<double>& ub_in, std::vector<double>& lb_in,
    std::vector<double>& ub_out, std::vector<double>& lb_out,
    bool include_zero_for_prunable = false
);

std::vector<double> compute_all_node_outputs(
    const LayeredNetwork& layeredNetwork,
    int k,
    const std::vector<int>& node_order
);

std::vector<double> compute_network_output(
    const LayeredNetwork& layeredNetwork, 
    int k, 
    const std::vector<int>& node_order, 
    int q
);


#endif
