#include "functions.h"

enum ActivationType { Sigmoid, Identity, Tanh, HardTanh, HardSigmoid, Relu };

std::unordered_map<std::string, ActivationType> activation_map = {
    {"sigmoid", Sigmoid},
    {"identity", Identity},
    {"tanh", Tanh},
    {"hard_tanh", HardTanh},
    {"hard_sigmoid", HardSigmoid},
    {"relu", Relu}
};

torch::Tensor eval_within_piece(const torch::Tensor& x, const torch::Tensor& x_vals, const torch::Tensor& y_vals, const torch::Tensor& pos) {
    auto x_low = x_vals.index({pos});
    auto x_high = x_vals.index({pos + 1});
    auto y_low = y_vals.index({pos});
    auto y_high = y_vals.index({pos + 1});

    return (x - x_low) / (x_high - x_low) * (y_high - y_low) + y_low;
}

torch::Tensor piecewise_activation(const torch::Tensor& x, const std::string& name) {
    auto [x_vals, y_vals] = get_activation_values(name);
    auto pos = torch::searchsorted(x_vals, x, /*out_int32=*/true) - 1;
    pos = torch::clamp(pos, 0, x_vals.size(0) - 2);
    return eval_within_piece(x, x_vals, y_vals, pos);
}

torch::Tensor identity(torch::Tensor x) {
    return x;
}

torch::Tensor hard_tanh(torch::Tensor x) {
    return piecewise_activation(x, "hard_tanh");
}

torch::Tensor hard_sigmoid(torch::Tensor x) {
    return piecewise_activation(x, "hard_sigmoid");
}

torch::Tensor relu(torch::Tensor x) {
    return piecewise_activation(x, "relu");
}

// activation functions
std::pair<torch::Tensor, torch::Tensor> get_activation_values(const std::string& name) {
    static const std::unordered_map<std::string, std::pair<std::vector<double>, std::vector<double>>> activation_map = {
        {"hard_tanh", {{-2.0, -1.0, 1.0, 2.0}, {-1.0, -1.0, 1.0, 1.0}}},
        {"hard_sigmoid", {{-1.0, -0.5, 0.5, 1.0}, {0.0, 0.0, 1.0, 1.0}}},
        {"relu", {{-1.0, 0.0, 1.0}, {0.0, 0.0, 1.0}}}
    };

    if (activation_map.count(name)) {
        auto [x_vals, y_vals] = activation_map.at(name);
        return {torch::tensor(x_vals), torch::tensor(y_vals)};
    }

    throw std::invalid_argument("Unknown activation function: " + name);
}

std::function<torch::Tensor(torch::Tensor)> get_activation_function(const std::string& name) {
    switch (activation_map.at(name)) {
        case Sigmoid: return torch::sigmoid;
        case Identity: return identity;
        case Tanh: return torch::tanh;
        case HardTanh: return hard_tanh;
        case HardSigmoid: return hard_sigmoid;
        case Relu: return relu;
    }
    throw std::invalid_argument("Unknown activation function: " + name);
}


std::unordered_map<std::string, std::function<torch::Tensor(const torch::Tensor&, int)>> aggregation_map = {
    {"input", [](const torch::Tensor& wx, int k) { return wx.index({k}); }},
    {"bias", bias_aggregation},
    {"max", max_aggregation},
    {"sum", sum_aggregation}
};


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

std::function<torch::Tensor(const torch::Tensor&, int)> get_aggregation_function(const std::string& name) {
    if (aggregation_map.count(name)) {
        return aggregation_map.at(name);
    }
    throw std::invalid_argument("Unknown aggregation function: " + name);
}
