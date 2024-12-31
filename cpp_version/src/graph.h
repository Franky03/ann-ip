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
    int id;
};

struct Aggregation {
    std::string name;
    std::function<torch::Tensor(const torch::Tensor&, int)> func;
    int id;
};

torch::Tensor identity(torch::Tensor x);
torch::Tensor hard_tanh(torch::Tensor x);
torch::Tensor hard_sigmoid(torch::Tensor x);
torch::Tensor relu(torch::Tensor x);

torch::Tensor eval_within_piece(const torch::Tensor& x, const torch::Tensor& x_vals, const torch::Tensor& y_vals, int pos);
torch::Tensor piecewise_activation(const torch::Tensor& x, const std::vector<double>& x_vals_vec, const std::vector<double>& y_vals_vec);

std::function<torch::Tensor(torch::Tensor)> get_activation_function(const std::string& name);
std::string get_activation_name(int id);
int get_activation_id(const std::string& name);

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
std::string get_aggregation_name(int id);
int get_aggregation_id(const std::string& name);

struct NodeProperties {
    std::function<torch::Tensor(torch::Tensor)> activation;
    std::function<torch::Tensor(const torch::Tensor&, int)> aggregation;
    std::vector<double> ub_in, lb_in, ub_out, lb_out;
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

    const std::vector<SimpleEdge>& get_edges() const;
    const std::unordered_map<int, NodeProperties>& get_nodes() const;
};

void printGraph(const Graph& graph);

#endif
