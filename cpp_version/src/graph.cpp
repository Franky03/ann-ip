#include "graph.h"
#include <algorithm>
#include <iostream>

std::vector<Activation> activations = {
    {"sigmoid", torch::sigmoid, 1},
    {"identity", identity, 2},
    {"tanh", torch::tanh, 3},
    {"hard_tanh", hard_tanh, 4},
    {"hard_sigmoid", hard_sigmoid, 5},
    {"relu", relu, 6}
};

torch::Tensor eval_within_piece(const torch::Tensor& x, const torch::Tensor& x_vals, const torch::Tensor& y_vals, int pos) {
    return (x - x_vals[pos]) / (x_vals[pos + 1] - x_vals[pos]) * (y_vals[pos + 1] - y_vals[pos]) + y_vals[pos];
}

torch::Tensor piecewise_activation(const torch::Tensor& x, const std::vector<double>& x_vals_vec, const std::vector<double>& y_vals_vec) {
    auto x_vals = torch::tensor(x_vals_vec);
    auto y_vals = torch::tensor(y_vals_vec);

    auto pos = torch::searchsorted(x_vals, x, /*out_int32=*/true) - 1; // Encontrar a posição
    pos = torch::clamp(pos, 0, x_vals.size(0) - 2); // Garantir que estamos em índices válidos

    return eval_within_piece(x, x_vals, y_vals, pos.item<int>());
}

torch::Tensor identity(torch::Tensor x) {
    return x;
}

torch::Tensor hard_tanh(torch::Tensor x) {
    return piecewise_activation(x, {-2.0, -1.0, 1.0, 2.0}, {-1.0, -1.0, 1.0, 1.0});
}

torch::Tensor hard_sigmoid(torch::Tensor x) {
    return piecewise_activation(x, {-1.0, -0.5, 0.5, 1.0}, {0.0, 0.0, 1.0, 1.0});
}

torch::Tensor relu(torch::Tensor x) {
    return piecewise_activation(x, {-1.0, 0.0, 1.0}, {0.0, 0.0, 1.0});
}

std::vector<Aggregation> aggregations = {
    {"bias", bias_aggregation, 1},
    {"max", max_aggregation, 2},
    {"sum", sum_aggregation, 3}
};

// activation functions

std::function<torch::Tensor(torch::Tensor)> get_activation_function(const std::string& name) {
    for (const auto& activation : activations) {
        if (activation.name == name) {
            return activation.func;
        }
    }
    throw std::invalid_argument("Unknown activation function: " + name);
}

int get_activation_id(const std::string& name) {
    for (const auto& activation : activations) {
        if (activation.name == name) {
            return activation.id;
        }
    }
    throw std::invalid_argument("Unknown activation function: " + name);
}

std::string get_activation_name(int id) {
    for (const auto& activation : activations) {
        if (activation.id == id) {
            return activation.name;
        }
    }
    throw std::invalid_argument("Unknown activation function [ID]");
}

// aggregation functions
torch::Tensor bias_aggregation(const torch::Tensor& wx, int k) {
    return torch::tensor(1.0);
}

torch::Tensor max_aggregation(const torch::Tensor& wx, int k) {
    return torch::max(wx);
}

torch::Tensor sum_aggregation(const torch::Tensor& wx, int k) {
    return torch::sum(wx);
}

InputAggregation::InputAggregation(torch::Tensor input) : x(input) {}

torch::Tensor InputAggregation::operator()(const torch::Tensor& wx, int k) const {
    return x.index({k});
}

int get_aggregation_id(const std::string& name) {
    for (const auto& aggregation : aggregations) {
        if (aggregation.name == name) {
            return aggregation.id;
        }
    }
    throw std::invalid_argument("Unknown aggregation function: " + name);
}

std::function<torch::Tensor(const torch::Tensor&, int)> get_aggregation_function(const std::string& name) {
    for (const auto& aggregation : aggregations) {
        if (aggregation.name == name) {
            return aggregation.func;
        }
    }
    throw std::invalid_argument("Unknown aggregation function: " + name);
}

std::string get_aggregation_name(int id) {
    for (const auto& aggregation : aggregations) {
        if (aggregation.id == id) {
            return aggregation.name;
        }
    }
    throw std::invalid_argument("Unknown aggregation function");
}


// SimpleEdge implementation
SimpleEdge::SimpleEdge(int from, int to, double weight)
    : from(from), to(to), properties({weight}) {}

SimpleEdge::SimpleEdge(int from, int to, double weight, double wu, double wl)
    : from(from), to(to), properties({weight, wu, wl}) {}

bool SimpleEdge::operator==(const SimpleEdge& other) const {
    return from == other.from && to == other.to;
}

// Graph implementation
void Graph::add_node(int id, const NodeProperties& props) {
    nodes[id] = props;
}

void Graph::add_edge(int from, int to, double weight) {
    std::cout << "Adicionando aresta: " << from << " -> " << to << " com peso " << weight << std::endl;
    edges.emplace_back(from, to, weight);
}

void Graph::add_edge(int from, int to, double weight, double wu, double wl) {
    std::cout << "Adicionando aresta: " << from << " -> " << to << " com peso " << weight << std::endl;
    edges.emplace_back(from, to, weight, wu, wl);
}

void Graph::set_edge_weight(int from, int to, double weight) {
    auto it = find_edge(from, to);
    if (it == edges.end()) {
        throw std::invalid_argument("Edge does not exist");
    }
    it->properties.weight = weight;
}

void Graph::set_edge_weight_bounds(int from, int to, double wu, double wl) {
    auto it = find_edge(from, to);
    if (it == edges.end()) {
        throw std::invalid_argument("Edge does not exist");
    }
    it->properties.wu = wu;
    it->properties.wl = wl;
}

void Graph::set_node_attributes(int id, const NodeProperties& props) {
    nodes[id] = props;
}

const std::vector<SimpleEdge>& Graph::get_edges() const {
    return edges;
}

const std::unordered_map<int, NodeProperties>& Graph::get_nodes() const {
    return nodes;
}

std::vector<SimpleEdge>::iterator Graph::find_edge(int from, int to) {
    return std::find_if(edges.begin(), edges.end(), [from, to](const SimpleEdge& edge) {
        return edge.from == from && edge.to == to;
    });
}

std::vector<SimpleEdge>::const_iterator Graph::find_edge(int from, int to) const {
    return std::find_if(edges.cbegin(), edges.cend(), [from, to](const SimpleEdge& edge) {
        return edge.from == from && edge.to == to;
    });
}

void printGraph(const Graph& graph) {
    std::cout << "Nodes:\n";
    const auto& nodes = graph.get_nodes();
    for (const auto& nodePair : nodes) {
        std::cout << "Node ID: " << nodePair.first << "\n";
        const NodeProperties& props = nodePair.second;
        std::cout << "  Activation: " << get_activation_name(props.act_id) << "\n";
        std::cout << "  Agreggation: " << get_aggregation_name(props.agg_id) << "\n";
    }
    
    std::cout << "\nEdges:\n";
    const auto& edges = graph.get_edges();
    for (const auto& edge : edges) {
        std::cout << "Edge from " << edge.from << " to " << edge.to << "\n";
        std::cout << "  Weight: " << edge.properties.weight << "\n";
        std::cout << "  Upper bound: " << edge.properties.wu << "\n";
        std::cout << "  Lower bound: " << edge.properties.wl << "\n";
    }
}
