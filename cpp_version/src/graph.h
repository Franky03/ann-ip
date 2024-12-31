#ifndef GRAPH_H
#define GRAPH_H

#include <unordered_map>
#include <utility>
#include <limits>

#include "functions.h"

struct NodeProperties {
    std::function<torch::Tensor(torch::Tensor)> activation;
    std::function<torch::Tensor(const torch::Tensor&, int)> aggregation;

    std::vector<double> ub_in;
    std::vector<double> lb_in;
    std::vector<double> ub_out;
    std::vector<double> lb_out;
    
    int act_id = -1;
    int agg_id = -1;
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
};

void printGraph(const Graph& graph);

#endif
