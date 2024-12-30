#ifndef UTILS_H
#define UTILS_H

#include <vector>
#include <iostream>
#include <torch/torch.h>
#include <iostream>
#include <unordered_map>
#include <functional>
#include <string>
#include <utility> // std::pair
#include <limits>
#include <stdexcept>

std::unordered_map<std::string, std::function<torch::Tensor(torch::Tensor)>> act_map = {
    {"relu", torch::relu},
    {"sigmoid", torch::sigmoid},
    {"identity", [](torch::Tensor x) { return x; }},
    {"tanh", torch::tanh},
    {"hard_tanh", [](torch::Tensor x) { return torch::clamp(x, -1, 1); }}
};

std::unordered_map<std::function<torch::Tensor(torch::Tensor)>, std::string > reverse_act_map = {
    {torch::relu, "relu"},
    {torch::sigmoid, "sigmoid"},
    {[](torch::Tensor x) { return x; }, "identity"},
    {torch::tanh, "tanh"},
    {[](torch::Tensor x) { return torch::clamp(x, -1, 1); }, "hard_tanh"}
};

torch::Tensor bias_aggregation(const torch::Tensor& wx, int k) {
    return torch::tensor(1.0);
}

torch::Tensor max_aggregation(const torch::Tensor& wx, int k) {
    return torch::max(wx);
}

torch::Tensor sum_aggregation(const torch::Tensor& wx, int k) {
    return torch::sum(wx);
}

class InputAggregation {
private:
    torch::Tensor x;

public:
    explicit InputAggregation(torch::Tensor input) : x(input) {}

    torch::Tensor operator()(const torch::Tensor& wx, int k) const {
        return x.index({k});
    }
};

std::unordered_map<std::string, std::function<torch::Tensor(const torch::Tensor&, int)>> agg_map = {
    {"bias", bias_aggregation},
    {"max", max_aggregation},
    {"sum", sum_aggregation},
    {"input", [](const torch::Tensor& wx, int k) {
        // return the k-th element of the input
        return wx.index({k});
    }}
};

std::unordered_map<std::function<torch::Tensor(const torch::Tensor&, int)>, std::string > reverse_agg_map = {
    {bias_aggregation, "bias"},
    {max_aggregation, "max"},
    {sum_aggregation, "sum"},
    {[](const torch::Tensor& wx, int k) {
        // return the k-th element of the input
        return wx.index({k});
    }, "input"}
};


struct NodeProperties {
    std::function<torch::Tensor(torch::Tensor)> activation; // activation function
    std::function<torch::Tensor(const torch::Tensor&, int)> aggregation; // aggregation function
    std::vector<double> ub_in, lb_in, ub_out, lb_out; // upper and lower bounds for input and output
};

struct EdgeProperties {
    double weight;
    double wu; // weightu upper bound
    double wl; // weight lower bound
};

struct pair_hash {
    template <class T1, class T2>
    std::size_t operator()(const std::pair<T1, T2>& pair) const {
        auto hash1 = std::hash<T1>{}(pair.first);
        auto hash2 = std::hash<T2>{}(pair.second);
        return hash1 ^ hash2; 
    }
};

struct SimpleEdge {
  int from;
  int to;

  EdgeProperties properties;

  SimpleEdge(int from, int to, double weight) : 
    from(from), to(to), 
    properties({
      weight, 
      std::numeric_limits<double>::max(), 
      std::numeric_limits<double>::min()
    }) {}

  bool operator==(const SimpleEdge& other) const {
    return from == other.from && to == other.to;
  }

};

class Graph {
    std::unordered_map<int, NodeProperties> nodes;
    std::vector<SimpleEdge> edges;

  public:
      void add_node(int id, const NodeProperties& props) {
          nodes[id] = props;
      }

      void add_edge(int from, int to, double weight) {
          edges.emplace_back(from, to, weight);
      }

      void set_edge_weight(int from, int to, double weight) {
          auto it = find_edge(from, to);
          if (it == edges.end()) {
              throw std::invalid_argument("Edge does not exist");
          }
          it->properties.weight = weight;
      }

      void set_edge_weight_bounds(int from, int to, double wu, double wl) {
          auto it = find_edge(from, to);
          if (it == edges.end()) {
              throw std::invalid_argument("Edge does not exist");
          }
          it->properties.wu = wu;
          it->properties.wl = wl;
      }

      void set_node_attributes(int id, const NodeProperties& props) {
          nodes[id] = props;
      }

      const std::vector<SimpleEdge>& get_edges() const {
          return edges;
      }

      const std::unordered_map<int, NodeProperties>& get_nodes() const {
          return nodes;
      }

  private:
      // helper to find an edge
      std::vector<SimpleEdge>::iterator find_edge(int from, int to) {
        return std::find_if(edges.begin(), edges.end(), [from, to](const SimpleEdge& edge) {
            return edge.from == from && edge.to == to;
        });
    }

    // const version of the above
    std::vector<SimpleEdge>::const_iterator find_edge(int from, int to) const {
        return std::find_if(edges.cbegin(), edges.cend(), [from, to](const SimpleEdge& edge) {
            return edge.from == from && edge.to == to;
        });
    }
};

// hash function for SimpleEdge

namespace std {
  template <>
  struct hash<SimpleEdge> {
    std::size_t operator()(const SimpleEdge& edge) const {
      return std::hash<int>()(edge.from) ^ std::hash<int>()(edge.to);
    }
  };
}

void printGraph(const Graph& graph) {
    // Imprimir nós
    std::cout << "Nodes:\n";
    const auto& nodes = graph.get_nodes();
    for (const auto& nodePair : nodes) {
        std::cout << "Node ID: " << nodePair.first << "\n";
        const NodeProperties& props = nodePair.second;
        // Imprimir propriedades do nó
        std::cout << "  Activation: " << reverse_act_map[props.activation] << "\n";
        std::cout << "  Aggregation: " << reverse_agg_map[props.aggregation] << "\n";
    }
    
    // Imprimir arestas
    std::cout << "\nEdges:\n";
    const auto& edges = graph.get_edges();
    for (const auto& edge : edges) {
        std::cout << "Edge from " << edge.from << " to " << edge.to << "\n";
        // Imprimir propriedades da aresta
        std::cout << "  Weight: " << edge.properties.weight << "\n";
        std::cout << "  Upper bound: " << edge.properties.wu << "\n";
        std::cout << "  Lower bound: " << edge.properties.wl << "\n";
    }
}

#endif