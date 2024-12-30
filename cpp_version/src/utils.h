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


struct SimpleEdge {
  int from;
  int to;
  double weight;

  SimpleEdge(int from, int to, double weight) : from(from), to(to), weight(weight) {}

  bool operator==(const SimpleEdge& other) const {
    return from == other.from && to == other.to;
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