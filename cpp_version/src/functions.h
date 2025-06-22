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
torch::Tensor leaky_relu(torch::Tensor x);

double eval_within_piece(double x, int pos, std::vector<double> x_vals, std::vector<double> y_vals);
torch::Tensor piecewise_activation(double x, const std::string& name);

std::pair<std::vector<double>, std::vector<double>> get_activation_values(const std::string& name, int n);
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