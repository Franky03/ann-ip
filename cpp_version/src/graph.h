#ifndef GRAPH_H
#define GRAPH_H

#include <unordered_map>
#include <utility>
#include <limits>

#include "functions.h"

// pair_hash
struct pair_hash {
    template <typename T1, typename T2>
    std::size_t operator()(const std::pair<T1, T2>& pair) const {
        std::size_t h1 = std::hash<T1>()(pair.first);
        std::size_t h2 = std::hash<T2>()(pair.second);
        return h1 ^ (h2 << 1);
    }
};

struct NodeProperties {
    Activation activation;
    Aggregation aggregation;

    std::vector<double> ub_in;
    std::vector<double> lb_in;
    std::vector<double> ub_out;
    std::vector<double> lb_out;
};

struct EdgeProperties {
    double weight;
    double wu;
    double wl;
};

struct SimpleEdge {
    int from;
    int to;
    EdgeProperties properties;

    SimpleEdge(int from, int to, double weight);
    SimpleEdge(int from, int to, double weight, double wu, double wl);
    bool operator==(const SimpleEdge& other) const;
};

class Graph {
private:
    std::unordered_map<int, NodeProperties> nodes;
    std::vector<SimpleEdge> edges;
    std::unordered_map<int, std::vector<size_t>> in_edge_indices;

    std::vector<SimpleEdge>::iterator find_edge(int from, int to);
    std::vector<SimpleEdge>::const_iterator find_edge(int from, int to) const;

public:
    void add_node(int id, const NodeProperties& props);

    void add_edge(int from, int to, double weight);
    void add_edge(int from, int to, double weight, double wu, double wl);
    
    void set_edge_weight(int from, int to, double weight);
    void set_edge_weight_bounds(int from, int to, double wu, double wl);
    void set_node_attributes(int id, const NodeProperties& props);

    std::vector<SimpleEdge>& get_edges();
    std::unordered_map<int, NodeProperties>& get_nodes();

    const std::vector<SimpleEdge>& get_edges() const;
    const std::unordered_map<int, NodeProperties>& get_nodes() const;
    std::vector<int> get_in_neighbors(int id) const;
    const std::vector<size_t>& get_in_edge_indices(int id) const;
    double get_edge_weight(int from, int to) const;
    const SimpleEdge & get_edge(int from, int to) const;
    const NodeProperties& get_node(int id) const;
};

void printGraph(const Graph& graph);

#endif
