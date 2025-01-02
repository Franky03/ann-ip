#include "functions.h"

std::vector<Activation> activations = {
    {"sigmoid", torch::sigmoid, 1},
    {"identity", identity, 2},
    {"tanh", torch::tanh, 3},
    {"hard_tanh", hard_tanh, 4, 1.0, torch::tensor({-2.0, -1.0, 1.0, 2.0}), torch::tensor({-1.0, -1.0, 1.0, 1.0})},
    {"hard_sigmoid", hard_sigmoid, 5, 1.0, torch::tensor({-1.0, -0.5, 0.5, 1.0}), torch::tensor({0.0, 0.0, 1.0, 1.0})},
    {"relu", relu, 6, 1.0, torch::tensor({-1.0, 0.0, 1.0}), torch::tensor({0.0, 0.0, 1.0})},
};

torch::Tensor eval_within_piece(const torch::Tensor& x, const torch::Tensor& x_vals, const torch::Tensor& y_vals, const torch::Tensor& pos) {
    auto x_low = x_vals.index({pos});
    auto x_high = x_vals.index({pos + 1});
    auto y_low = y_vals.index({pos});
    auto y_high = y_vals.index({pos + 1});

    return (x - x_low) / (x_high - x_low) * (y_high - y_low) + y_low;
}

torch::Tensor piecewise_activation(const torch::Tensor& x, const std::vector<double>& x_vals_vec, const std::vector<double>& y_vals_vec) {
    auto x_vals = torch::tensor(x_vals_vec);
    auto y_vals = torch::tensor(y_vals_vec);

    auto pos = torch::searchsorted(x_vals, x, /*out_int32=*/true) - 1; // Encontrar a posição
    pos = torch::clamp(pos, 0, x_vals.size(0) - 2); // Garantir que estamos em índices válidos
    
    return eval_within_piece(x, x_vals, y_vals, pos);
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
    {"input", [](const torch::Tensor& wx, int k) { return wx; }, 0},
    {"bias", bias_aggregation, 1},
    {"max", max_aggregation, 2},
    {"sum", sum_aggregation, 3},
};

// activation functions
torch::Tensor get_activation_x_val(const std::string& name) {
    for (const auto& activation : activations) {
        if (activation.name == name) {
            return activation.x_vals;
        }
    }
    return torch::tensor(1.0);
}

torch::Tensor get_activation_y_val(const std::string& name) {
    for (const auto& activation : activations) {
        if (activation.name == name) {
            return activation.y_vals;
        }
    }
    return torch::tensor(1.0);
}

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
    return x[k];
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

