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

double eval_within_piece(double x, int pos, std::vector<double> x_vals, std::vector<double> y_vals) {
    return (x - x_vals[pos]) / (x_vals[pos + 1] - x_vals[pos]) *
               (y_vals[pos + 1] - y_vals[pos]) + y_vals[pos];
}

torch::Tensor piecewise_activation(double x, const std::string& name) {
    auto [x_vals, y_vals] = get_activation_values(name);
    
    auto it = std::lower_bound(x_vals.begin(), x_vals.end(), x);
    int pos = std::distance(x_vals.begin(), it);

    pos = std::min(pos, static_cast<int>(x_vals.size() - 1));
    pos = std::max(pos - 1, 0);

    double result = eval_within_piece(x, pos, x_vals, y_vals);
    return torch::tensor(result);
}

torch::Tensor identity(torch::Tensor x) {
    return x;
}

torch::Tensor hard_tanh(torch::Tensor x) {
    double x_val = x.numel() == 1 ? x.item<double>() : throw std::invalid_argument("Input tensor must be scalar.");
    return piecewise_activation(x_val, "hard_tanh");
}

torch::Tensor hard_sigmoid(torch::Tensor x) {
    double x_val = x.numel() == 1 ? x.item<double>() : throw std::invalid_argument("Input tensor must be scalar.");
    return piecewise_activation(x_val, "hard_sigmoid");
}

torch::Tensor relu(torch::Tensor x) {
    double x_val = x.numel() == 1 ? x.item<double>() : throw std::invalid_argument("Input tensor must be scalar.");
    return piecewise_activation(x_val, "relu");
}

// activation functions
std::pair<std::vector<double>, std::vector<double>> get_activation_values(const std::string& name) {
    static const std::unordered_map<std::string, std::pair<std::vector<double>, std::vector<double>>> activation_map = {
        {"hard_tanh", {{-2.0, -1.0, 1.0, 2.0}, {-1.0, -1.0, 1.0, 1.0}}},
        {"hard_sigmoid", {{-1.0, -0.5, 0.5, 1.0}, {0.0, 0.0, 1.0, 1.0}}},
        {"relu", {{-1.0, 0.0, 1.0}, {0.0, 0.0, 1.0}}}
    };

    if (activation_map.count(name)) {
        auto [x_vals, y_vals] = activation_map.at(name);
        return {x_vals, y_vals};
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
    if (wx.numel() < 1) throw std::invalid_argument("Aggregation requires at least one value.");
    return torch::max(wx);
}

torch::Tensor sum_aggregation(const torch::Tensor& wx, int k) {
    if (wx.numel() < 1) throw std::invalid_argument("Aggregation requires at least one value.");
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
