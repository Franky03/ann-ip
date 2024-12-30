#ifndef GRAPH_H
#define GRAPH_H

#include <vector>
#include <unordered_map>
#include <functional>
#include <string>
#include <utility>
#include <limits>
#include <stdexcept>
#include <torch/torch.h>

struct Activation {
    std::string name;
    std::function<torch::Tensor(torch::Tensor)> func;
};

struct Aggregation {
    std::string name;
    std::function<torch::Tensor(const torch::Tensor&, int)> func;
};

std::function<torch::Tensor(torch::Tensor)> get_activation_function(const std::string& name);
std::string get_activation_name(const std::function<torch::Tensor(torch::Tensor)>& func);

torch::Tensor bias_aggregation(const torch::Tensor& wx, int k);
torch::Tensor max_aggregation(const torch::Tensor& wx, int k);
torch::Tensor sum_aggregation(const torch::Tensor& wx, int k);

class InputAggregation {
private:
    torch::Tensor x;

public:
    explicit InputAggregation(torch::Tensor input);
    torch::Tensor operator()(const torch::Tensor& wx, int k) const;
};

std::function<torch::Tensor(const torch::Tensor&, int)> get_aggregation_function(const std::string& name);
std::string get_aggregation_name(const std::function<torch::Tensor(const torch::Tensor&, int)>& func);

struct NodeProperties {
    std::function<torch::Tensor(torch::Tensor)> activation;
    std::function<torch::Tensor(const torch::Tensor&, int)> aggregation;
    std::vector<double> ub_in, lb_in, ub_out, lb_out;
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

    const std::vector<SimpleEdge>& get_edges() const;
    const std::unordered_map<int, NodeProperties>& get_nodes() const;
};

void printGraph(const Graph& graph);

#endif
