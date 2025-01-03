#ifndef FUNCTIONS_H
#define FUNCTIONS_H

#include <torch/torch.h>
#include <functional>
#include <string>
#include <vector>
#include <stdexcept>
#include <iostream>

struct Activation {
    std::string name;
    std::function<torch::Tensor(torch::Tensor)> func;
    int id;
    double a;

    // torch::Tensor x_vals;
    // torch::Tensor y_vals;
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

torch::Tensor eval_within_piece(const torch::Tensor& x, const torch::Tensor& x_vals, const torch::Tensor& y_vals, const torch::Tensor& pos);
torch::Tensor piecewise_activation(const torch::Tensor& x, const std::vector<double>& x_vals_vec, const std::vector<double>& y_vals_vec);

torch::Tensor get_activation_x_val(const std::string& name);
torch::Tensor get_activation_y_val(const std::string& name);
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

#endif