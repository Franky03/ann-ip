#include "functions.h"

enum ActivationType { Sigmoid, Identity, Tanh, HardTanh, HardSigmoid, Relu, Leaky_Relu };

std::unordered_map<std::string, ActivationType> activation_map = {
    {"sigmoid", Sigmoid},
    {"identity", Identity},
    {"tanh", Tanh},
    {"hard_tanh", HardTanh},
    {"hard_sigmoid", HardSigmoid},
    {"relu", Relu},
    {"leaky_relu", Leaky_Relu}
};

double eval_within_piece(double x, int pos, std::vector<double> x_vals, std::vector<double> y_vals) {
    return (x - x_vals[pos]) / (x_vals[pos + 1] - x_vals[pos]) *
               (y_vals[pos + 1] - y_vals[pos]) + y_vals[pos];
}

torch::Tensor piecewise_activation(double x, const std::string& name) {
    auto [x_vals, y_vals] = get_activation_values(name, 20);

    // Clamp to domain instead of extrapolating linearly outside [x_min, x_max]
    if (x <= x_vals.front()) return torch::tensor(y_vals.front());
    if (x >= x_vals.back())  return torch::tensor(y_vals.back());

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
    return torch::tensor(std::clamp(x_val, -1.0, 1.0));
}

torch::Tensor hard_sigmoid(torch::Tensor x) {
    double x_val = x.numel() == 1 ? x.item<double>() : throw std::invalid_argument("Input tensor must be scalar.");
    return torch::tensor(std::clamp((x_val + 1.0) / 2.0, 0.0, 1.0));
}

torch::Tensor relu(torch::Tensor x) {
    double x_val = x.numel() == 1 ? x.item<double>() : throw std::invalid_argument("Input tensor must be scalar.");
    return torch::tensor(std::max(0.0, x_val));
}

torch::Tensor leaky_relu(torch::Tensor x) {
    double x_val = x.numel() == 1 ? x.item<double>() : throw std::invalid_argument("Input tensor must be scalar.");
    return torch::tensor(std::max(0.01 * x_val, x_val));
}

// activation functions
std::pair<std::vector<double>, std::vector<double>> get_activation_values(const std::string& name, int n) {
    std::vector<double> x_vals, y_vals;
    double x_min, x_max;

    // Define os intervalos para cada função
    if (name == "hard_tanh") {
        x_min = -3.0;
        x_max = 3.0;
    } else if (name == "hard_sigmoid") {
        x_min = -5.0;
        x_max = 5.0;
    } else if (name == "relu") {
        x_min = -5.0;
        x_max = 5.0;
    } else if (name == "leaky_relu") {
        x_min = -5.0;
        x_max = 5.0;
    } else {
        throw std::invalid_argument("Unknown activation function: " + name);
    }

    // Calcula os pontos x e y para a função correspondente
    double step = (x_max - x_min) / n;
    for (int i = 0; i <= n; ++i) {
        double x = x_min + i * step;
        double y;

        if (name == "hard_tanh") {
            y = std::clamp(x, -1.0, 1.0); // Consistent with std_nn.cpp
        } else if (name == "hard_sigmoid") {
            y = std::clamp((x + 1.0) / 2.0, 0.0, 1.0); // Consistent with std_nn.cpp
        } else if (name == "relu") {
            y = std::max(0.0, x); // Função ReLU
        } else if (name == "leaky_relu") {
            y = std::max(0.01 * x, x); // Função Leaky ReLU
        } else {
            throw std::invalid_argument("Unknown activation function: " + name);
        }

        x_vals.push_back(x);
        y_vals.push_back(y);
    }

    return {x_vals, y_vals};
}

std::function<torch::Tensor(torch::Tensor)> get_activation_function(const std::string& name) {
    switch (activation_map.at(name)) {
        case Sigmoid: return torch::sigmoid;
        case Identity: return identity;
        case Tanh: return torch::tanh;
        case HardTanh: return hard_tanh;
        case HardSigmoid: return hard_sigmoid;
        case Relu: return relu;
        case Leaky_Relu: return leaky_relu;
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
