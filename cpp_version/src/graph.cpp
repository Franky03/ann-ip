#include "graph.h"
#include <algorithm>
#include <iostream>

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
    in_edge_indices[to].push_back(edges.size());
    edges.emplace_back(from, to, weight);
}

void Graph::add_edge(int from, int to, double weight, double wu, double wl) {
    in_edge_indices[to].push_back(edges.size());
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

std::vector<SimpleEdge>& Graph::get_edges() {
    return edges;
}

const SimpleEdge& Graph::get_edge(int from, int to) const{
    auto it = find_edge(from, to);
    if (it == edges.end()) {
        throw std::invalid_argument("Edge does not exist");
    }
    return *it;
}

const std::vector<SimpleEdge>& Graph::get_edges() const{
    return edges;
}

std::unordered_map<int, NodeProperties>& Graph::get_nodes() {
    return nodes;
}

const std::unordered_map<int, NodeProperties>& Graph::get_nodes() const {
    return nodes;
}

const NodeProperties& Graph::get_node(int id) const {
    return nodes.at(id);
}

std::vector<int> Graph::get_in_neighbors(int id) const {
    std::vector<int> in_neighbors;
    auto it = in_edge_indices.find(id);
    if (it != in_edge_indices.end()) {
        in_neighbors.reserve(it->second.size());
        for (size_t idx : it->second) {
            in_neighbors.push_back(edges[idx].from);
        }
    }
    return in_neighbors;
}

const std::vector<size_t>& Graph::get_in_edge_indices(int id) const {
    static const std::vector<size_t> empty;
    auto it = in_edge_indices.find(id);
    return it != in_edge_indices.end() ? it->second : empty;
}

double Graph::get_edge_weight(int from, int to) const {
    auto it = find_edge(from, to);
    if (it == edges.end()) {
        throw std::invalid_argument("Edge does not exist");
    }
    return it->properties.weight;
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
        std::cout << "  Activation: " << props.activation.name << "\n";
        std::cout << "  Agreggation: " << props.aggregation.name << "\n";
        std::cout << "  Upper bounds: ";
        for (double ub : props.ub_out) {
            std::cout << ub << " ";
        }
        std::cout << "\n";
        std::cout << "  Lower bounds: ";
        for (double lb : props.lb_out) {
            std::cout << lb << " ";
        }
        std::cout << "\n";
        std::cout << "  Upper inputs: ";
        for (double ub : props.ub_in) {
            std::cout << ub << " ";
        }
        std::cout << "\n";
        std::cout << "  Lower inputs: ";
        for (double lb : props.lb_in) {
            std::cout << lb << " ";
        }
        std::cout << "\n";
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
