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


struct NodeProperties {
    std::function<double(double)> activation; // activation function
    std::function<double(const std::vector<double>&)> aggregation; // aggregation function
    std::vector<double> ub_in, lb_in, ub_out, lb_out; // upper and lower bounds for input and output
};

struct EdgeProperties {
    double weight;
    double wu; // weightu upper bound
    double wl; // weight lower bound
};

struct hash_pair {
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

#endif