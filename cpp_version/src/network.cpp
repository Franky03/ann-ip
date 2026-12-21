#include "network.h"
#include "globals.h"

LayeredNetwork::LayeredNetwork(
    const std::vector<int>& layerSizes, 
    const std::vector<std::string>& act_funcs, 
    const std::vector<std::string>& agg_funcs,
    const std::unordered_map<std::pair<int, int>, double, pair_hash>& w_vals,
    double delta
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
            nodeToLayer[nodeId] = static_cast<int>(l);
        }

        layersMap[l] = nodesInLayer;

        layerNodes.push_back(nodesInLayer);
    }

    numNodes = totalNodes;

    // set the activation and aggregation functions all bias nodes
    for(size_t l = 0; l < layerNodes.size() - 1; ++l){
        NodeProperties props = NodeProperties();
        
        props.activation.func = get_activation_function("identity");
        props.activation.name = "identity";
        props.activation.a = 1.0;

        props.aggregation.func = get_aggregation_function("bias");

        props.aggregation.name = "bias";
        network.set_node_attributes(layerNodes[l].back(), props);
    }

    for(size_t l = 0; l < layerNodes.size(); ++l){
        if (l > 0){
            for(auto u: layerNodes[l]){
                // consider if the node is regular node or if the layer is the output layer 
                if (u < layerNodes[l].back() || l == layerNodes.size() - 1){
                    NodeProperties props = NodeProperties();
                    props.activation.func = get_activation_function(act_funcs[l]);
                    props.activation.name = act_funcs[l];

                    props.aggregation.func = get_aggregation_function(agg_funcs[l]);
                    props.aggregation.name = agg_funcs[l];
                    network.set_node_attributes(u, props);
                }
            }
        }
        

        if(l < layerNodes.size() - 1){
            auto bias_next = layerNodes[l + 1].back();

            for(int u : layerNodes[l]){
                auto add_edge_with_bounds = [&](int src, int dst) {
                    auto count = w_vals.count(std::make_pair(src, dst));
                    if(count == 0){
                        throw std::invalid_argument("Missing weight value for edge (" + std::to_string(src) + ", " + std::to_string(dst) + ")");
                    }
                    double w = w_vals.at(std::make_pair(src, dst));
                    double d = std::max(delta, delta * std::abs(w));
                    network.add_edge(src, dst, w, w + d, w - d);
                };

                if(l == layerNodes.size() - 2){
                    for(auto v: layerNodes[l + 1]){
                        add_edge_with_bounds(u, v);
                    }
                } else {
                    for(auto v: layerNodes[l + 1]){
                        if(v == bias_next) continue;
                        add_edge_with_bounds(u, v);
                    }
                }
            }
        }
    }
}

void LayeredNetwork::setup_network_inputs(torch::Tensor& X){
    int p = X.size(1);

    for(int i = 0; i < p; ++i){
        NodeProperties props = NodeProperties();
        props.activation.func = get_activation_function("identity");
        props.activation.name = "identity";
        props.activation.a = 1.0;

        torch::Tensor inputColumn = X.select(1, i);
        auto aggFunction = InputAggregation(inputColumn);
        props.aggregation.func = [aggFunction](const torch::Tensor& wx, int k) {
            return aggFunction(wx, k);
        };
        props.aggregation.name = "input";

        network.set_node_attributes(i, props);
    }
}

void LayeredNetwork::set_network_weights(const std::unordered_map<std::pair<int, int>, double, pair_hash>& weights){
    for(const auto& [edge, weight]: weights){
        this->network.set_edge_weight(edge.first, edge.second, weight);
    }
}

void LayeredNetwork::set_all_weight_bounds(double delta){
    for(auto& edge : network.get_edges()){
        double w = edge.properties.weight;
        double d = std::max(delta, delta * std::abs(w));
        edge.properties.wu = w + d;
        edge.properties.wl = w - d;
    }
}

void LayeredNetwork::set_fixed_weight_bounds(){
    for(auto& edge : network.get_edges()){
        double w = edge.properties.weight;
        edge.properties.wu = w;
        edge.properties.wl = w;
    }
}

void LayeredNetwork::set_bcd_weight_bounds(int active_layer, double delta){
    for(auto& edge : network.get_edges()){
        double w = edge.properties.weight;
        if(nodeToLayer.at(edge.from) == active_layer){
            double d = std::max(delta, delta * std::abs(w));
            edge.properties.wu = w + d;
            edge.properties.wl = w - d;
        } else {
            edge.properties.wu = w;
            edge.properties.wl = w;
        }
    }
}

const Graph& LayeredNetwork::get_graph() const {
    return network;
}

int LayeredNetwork::get_num_layers() const {
    return static_cast<int>(layersMap.size());
}

int LayeredNetwork::get_node_layer(int node_id) const {
    return nodeToLayer.at(node_id);
}

bool LayeredNetwork::is_prunable_node(int node_id) const {
    int layer = nodeToLayer.at(node_id);
    if(layer == 0 || layer == get_num_layers() - 1) return false;
    const auto& nodes = layersMap.at(layer);
    // Exclude bias node (last node of hidden layer)
    return node_id != nodes.back();
}

void compute_node_bounds(
    const LayeredNetwork& layeredNetwork,
    int k, const std::vector<int>& node_order,
    std::vector<double>& ub_in, std::vector<double>& lb_in,
    std::vector<double>& ub_out, std::vector<double>& lb_out,
    bool include_zero_for_prunable
){
    const Graph& graph = layeredNetwork.get_graph();
    const auto& nodes = graph.get_nodes();
    const auto& edges = graph.get_edges();

    ub_in.assign(nodes.size(), 0.0);
    lb_in.assign(nodes.size(), 0.0);
    ub_out.assign(nodes.size(), 0.0);
    lb_out.assign(nodes.size(), 0.0);

    for (int target : node_order) {
        std::vector<double> wxl, wxu;
        const auto& in_idx = graph.get_in_edge_indices(target);
        wxl.reserve(in_idx.size());
        wxu.reserve(in_idx.size());

        for (size_t idx : in_idx) {
            const auto& edge = edges[idx];
            int source = edge.from;
            double wu = edge.properties.wu;
            double wl = edge.properties.wl;

            double p1 = wl * lb_out[source];
            double p2 = wu * lb_out[source];
            double p3 = wl * ub_out[source];
            double p4 = wu * ub_out[source];

            wxl.push_back(std::min({p1, p2, p3, p4}));
            wxu.push_back(std::max({p1, p2, p3, p4}));
        }

        const auto& nodeProps = nodes.at(target);
        const auto& act = nodeProps.activation.func;
        const auto& agg = nodeProps.aggregation.func;

        double lb_in_val = 0.0;
        double ub_in_val = 0.0;
        if (nodeProps.aggregation.name == "sum") {
            for (double v : wxl) lb_in_val += v;
            for (double v : wxu) ub_in_val += v;
        } else {
            auto lb_in_tensor = torch::tensor(wxl);
            auto ub_in_tensor = torch::tensor(wxu);
            lb_in_val = agg(lb_in_tensor, k).item<double>();
            ub_in_val = agg(ub_in_tensor, k).item<double>();
        }

        lb_in[target] = lb_in_val;
        ub_in[target] = ub_in_val;

        double lb_o = act(torch::tensor(lb_in_val)).item<double>();
        double ub_o = act(torch::tensor(ub_in_val)).item<double>();
        if (lb_o > ub_o) std::swap(lb_o, ub_o);

        // In arch_mode (pruning), any prunable node may be turned off (h = 0),
        // so its output interval MUST contain 0.0 for valid downstream bounds and feasibility.
        if (include_zero_for_prunable && layeredNetwork.is_prunable_node(target)) {
            lb_o = std::min(0.0, lb_o);
            ub_o = std::max(0.0, ub_o);
        }

        lb_out[target] = lb_o;
        ub_out[target] = ub_o;
    }
}

std::vector<double> compute_all_node_outputs(
    const LayeredNetwork& layeredNetwork,
    int k,
    const std::vector<int>& node_order
){
    const Graph& graph = layeredNetwork.get_graph();
    const auto& nodes = graph.get_nodes();
    const auto& edges = graph.get_edges();
    std::vector<double> node_output(nodes.size(), 0.0);

    for (int target : node_order) {
        const auto& nodeProps = nodes.at(target);
        if (arch_mode == 1) {
            if (std::find(turned_off_nodes.begin(), turned_off_nodes.end(), target) != turned_off_nodes.end()) {
                node_output[target] = 0.0;
                continue;
            }
        }

        const auto& act = nodeProps.activation.func;
        const auto& agg = nodeProps.aggregation.func;

        if (nodeProps.aggregation.name == "sum") {
            double acc = 0.0;
            for (size_t idx : graph.get_in_edge_indices(target)) {
                const auto& e = edges[idx];
                acc += e.properties.weight * node_output[e.from];
            }
            node_output[target] = act(torch::tensor(acc)).item<double>();
        } else {
            node_output[target] = act(agg(torch::empty({0}), k)).item<double>();
        }
    }

    return node_output;
}

std::vector<double> compute_network_output(
    const LayeredNetwork& layeredNetwork, 
    int k, 
    const std::vector<int>& node_order, 
    int q
){
    auto node_output = compute_all_node_outputs(layeredNetwork, k, node_order);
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

void LayeredNetwork::set_node_bounds(int n, const std::vector<int>& node_order, bool include_zero_for_prunable){
    initialize_node_bounds(n);

    for(int k = 0; k < n; ++k){
        std::vector<double> ub_in, lb_in, ub_out, lb_out;
        compute_node_bounds(*this, k, node_order, ub_in, lb_in, ub_out, lb_out, include_zero_for_prunable);

        for (auto& [nodeId, nodeProps] : this->network.get_nodes()) {
            nodeProps.ub_in[k] = ub_in[nodeId];
            nodeProps.lb_in[k] = lb_in[nodeId];
            nodeProps.ub_out[k] = ub_out[nodeId];
            nodeProps.lb_out[k] = lb_out[nodeId];
        }
    }
}

int LayeredNetwork::get_num_nodes() const {
    return numNodes;
}

const std::unordered_map<int, std::vector<int>>* LayeredNetwork::get_layers_map() const {
    return &layersMap;
}
