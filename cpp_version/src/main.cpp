#include "std_nn.h"
#include "formulation.h"
#include "network.h"
#include "globals.h"
#include <chrono>
#include <fstream>

void save_tensor_to_csv(const torch::Tensor& tensor, const std::string& filename) {
    std::ofstream file(filename);
    if (file.is_open()) {
        if (tensor.dim() == 2) { // Se o tensor for bidimensional
            auto tensor_a = tensor.accessor<float, 2>();
            for (int i = 0; i < tensor.size(0); ++i) {
                for (int j = 0; j < tensor.size(1); ++j) {
                    file << tensor_a[i][j];
                    if (j < tensor.size(1) - 1) {
                        file << ",";
                    }
                }
                file << "\n";
            }
        } else if (tensor.dim() == 1) { // Caso seja unidimensional
            auto tensor_a = tensor.accessor<float, 1>();
            for (int i = 0; i < tensor.size(0); ++i) {
                file << tensor_a[i] << "\n";
            }
        }
    }
    file.close();
}

std::pair<torch::Tensor, torch::Tensor> generate_mock_data(int n_samples, int input_dim, int output_dim) {
    torch::manual_seed(12);
      
    torch::Tensor X = torch::randn({n_samples, input_dim});

    // normalize X
    X = 2 * (X - X.min()) / (X.max() - X.min()) - 1;
    int n = X.size(0);

    //Y = X[:, 1] .* sin.(6 * X[:, 1]) .- 0.25 .+ 0.5 * rand(n,1)  

    std::cout << "X: " << X << std::endl;
    auto Y = X.slice(1, 0, 1) * torch::sin(6 * X.slice(1, 0, 1)) - 0.25 + 0.5 * torch::rand({n, 1});
    Y = 2 * (Y - Y.min()) / (Y.max() - Y.min()) - 1;
    std::cout << "Y: " << Y << std::endl;

    save_tensor_to_csv(X, "X.csv");
    save_tensor_to_csv(Y, "Y.csv");

    return {X, Y};
}

std::vector<int> get_node_order(const std::vector<int>& layerSizes){
    std::vector<int> node_order;
    int acc = 0;
    for(size_t layer = 0; layer < layerSizes.size(); ++layer){
        if(layer==0){
            node_order.push_back(layerSizes[layer]);
            acc += layerSizes[layer];
        }
        else if(layer > 0 && layer < layerSizes.size() - 1){
            node_order.push_back(layerSizes[layer] + acc + 1);
            acc += layerSizes[layer] + 1;
        }
    }

    acc = 0;

    for(size_t layer = 0; layer < layerSizes.size(); ++layer){
        if(layer==0){
            for(int i = layerSizes[layer] - 1; i >= 0; --i){
                node_order.push_back(i + acc);
            }
        }
        else {
            for(int i = 0; i < layerSizes[layer]; ++i){
                node_order.push_back(i + acc);
            }
        }
        acc += layerSizes[layer] + 1;
    }

    return node_order;
}

// function to transform the output of the network into a vector (SimpleEdge to std::unordered_map<std::pair<int, int>, double>)
std::unordered_map<std::pair<int, int>, double, pair_hash> transform_output(const std::vector<SimpleEdge>& weights) {
    std::unordered_map<std::pair<int, int>, double, pair_hash> w_vals;
    for (const auto& edge : weights) {
        w_vals[std::make_pair(edge.from, edge.to)] = edge.properties.weight;
    }
    return w_vals;
}

torch::Tensor vector_to_tensor(const std::vector<std::vector<double>>& vec) {
    std::vector<torch::Tensor> rows;
    for (const auto& row : vec) {
        rows.push_back(torch::tensor(row, torch::TensorOptions().dtype(torch::kFloat64)));
    }
    return torch::stack(rows);
}

void trim(std::string& str) {
    str.erase(str.begin(), std::find_if(str.begin(), str.end(), [](unsigned char ch) { return !std::isspace(ch); }));

    str.erase(std::find_if(str.rbegin(), str.rend(), [](unsigned char ch) { return !std::isspace(ch); }).base(), str.end());
}

void read_config(const std::string& filename, std::vector<std::string>& act_funcs, std::vector<std::string>& aggg_funcs, std::vector<int>& layer_sizes) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error opening file!" << std::endl;
        return;
    }

    std::string line;

    // read activations
    std::getline(file, line);
    std::stringstream ss_activations(line.substr(line.find(":") + 1)); // remove "activations:"
    std::string activation;
    while (std::getline(ss_activations, activation, ',')) {
        trim(activation);  // strip spaces before adding
        act_funcs.push_back(activation);
    }

    // read aggregations
    std::getline(file, line);
    std::stringstream ss_aggregations(line.substr(line.find(":") + 1)); // remove "aggregations:"
    std::string aggregation;
    while (std::getline(ss_aggregations, aggregation, ',')) {
        trim(aggregation);  // strip spaces before adding
        aggg_funcs.push_back(aggregation);
    }

    // read layer sizes
    std::getline(file, line);
    std::stringstream ss_layer_sizes(line.substr(line.find(":") + 1)); // remove "layer_sizes:"
    int size;
    while (ss_layer_sizes >> size) {
        layer_sizes.push_back(size);
        if (ss_layer_sizes.peek() == ',') ss_layer_sizes.ignore();
    }

    file.close();
}

std::pair<torch::Tensor, torch::Tensor> read_csv_data(const std::string& filename, int input_dim, int output_dim){
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Não foi possível abrir o arquivo: " + filename);
    }

    std::vector<std::vector<double>> X_data;
    std::vector<std::vector<double>> Y_data;
    std::string line;

    std::getline(file, line);

    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string cell;
        std::vector<double> row;

        while (std::getline(ss, cell, ',')) {
            row.push_back(std::stod(cell));
        }

        std::vector<double> x_row(row.begin(), row.end() - output_dim);
        std::vector<double> y_row(row.end() - output_dim, row.end());

        X_data.push_back(x_row);
        Y_data.push_back(y_row);
    }

    torch::Tensor X = vector_to_tensor(X_data).to(torch::kFloat32);
    torch::Tensor Y = vector_to_tensor(Y_data).to(torch::kFloat32);

    X = X.view({-1, input_dim});
    Y = Y.view({-1, output_dim});

    //torch::Tensor mean = X.mean(/*dim=*/0);
    //torch::Tensor std = X.std(/*dim=*/0, /*unbiased=*/false);

    //double eps = 1e-6;
    //torch::Tensor std_adj = std + eps;

    //torch::Tensor X_norm = (X - mean) / std_adj;

    return {X, Y};
}

int arch_mode;

int main(int argc, char* argv[]) {

    int n_samples = atoi(argv[1]);
    int input_dim;
    int output_dim;

    if(argc < 3){
        std::cout << "Usage: ./main <n_samples> <arch_mode>" << std::endl;
        return 1;
    }
    
    arch_mode = atoi(argv[2]);

    std::vector<std::string> act_funcs;
    std::vector<std::string> aggg_funcs;
    std::vector<int> layer_sizes;
      
    read_config("../config.txt", act_funcs, aggg_funcs, layer_sizes);

    input_dim = layer_sizes[0];
    output_dim = layer_sizes[layer_sizes.size() - 1];
    
    std::cout << "Act funcs:";
    for(const auto& act : act_funcs){
        std::cout << act << " ";
    }
    std::cout << std::endl;
    
    std::cout << "Agg funcs:";
    for(const auto& agg : aggg_funcs){
        std::cout << agg << " ";
    }
    std::cout << std::endl;

    std::cout << "Layer sizes:";
    for(const auto& size : layer_sizes){
        std::cout << size << " ";
    }
    std::cout << std::endl;

    auto [X, Y] = read_csv_data("../../data/processed_data.csv", input_dim, output_dim);
    std::cout << "X size: " << X.sizes() << std::endl;
    std::cout << "Y size: " << Y.sizes() << std::endl;
    
    std::cout << "X[:5]: " << X.slice(0, 0, 5) << std::endl;

    double train_ratio = 0.8;
    int n_train = static_cast<int>(X.size(0) * train_ratio);
    int n_test = X.size(0) - n_train;
    
    auto X_train = X.slice(0, 0, n_train);
    auto Y_train = Y.slice(0, 0, n_train);
    auto X_test = X.slice(0, n_train, X.size(0));
    auto Y_test = Y.slice(0, n_train, Y.size(0));

    n_samples = X_train.size(0);

    // TORCH MODEL
    auto start_torch = std::chrono::high_resolution_clock::now();
    StdNeuralNetwork model(layer_sizes, {act_funcs.begin() + 1, act_funcs.end()});
    
    model.train_model(X_train, Y_train, 10000, 0.001, false);
    auto end_torch = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed_torch = end_torch - start_torch;

    std::cout << "Torch model trained in (s): " << elapsed_torch.count() << std::endl;

    auto Y_pred_torch = model.forward(X_test);
    
    std::ofstream outCSV("../../data/results_torch.csv");
    if (outCSV.is_open()){
        int n_cols = Y_test.size(1);
        outCSV << "y_test";
        for(int j = 0; j < n_cols; j++){
            outCSV << ",y_pred_" << j;
        }
        outCSV << "\n";
        
        int n_rows = Y_test.size(0);
        for (int i = 0; i < n_rows; i++){
            auto y_test_row = Y_test[i];
            for (int j = 0; j < n_cols; j++){
                // Se for o primeiro valor da linha, não coloca vírgula antes
                if(j == 0)
                    outCSV << y_test_row[j].item<double>();
                else
                    outCSV << "," << y_test_row[j].item<double>();
            }
            
            // Agora escreve os valores previstos para a linha i
            auto y_pred_row = Y_pred_torch[i];
            for (int j = 0; j < n_cols; j++){
                outCSV << "," << y_pred_row[j].item<double>();
            }
            outCSV << "\n";
        }
        outCSV.close();
    } else {
        std::cerr << "Não foi possível abrir o arquivo results.csv para escrita." << std::endl;
    }

    std::unordered_map<std::pair<int, int>, double, pair_hash> weights = model.extract_weights(layer_sizes);

    // GRAPH MODEL

    auto start = std::chrono::high_resolution_clock::now();

    LayeredNetwork network = LayeredNetwork(layer_sizes, act_funcs, aggg_funcs, weights);

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;

    std::cout << "Network created in " << elapsed.count() * 1000 << " ms" << std::endl;

    network.setup_network_inputs(X_train);
    std::vector<int> node_order = get_node_order(layer_sizes);
    network.set_node_bounds(n_samples, node_order);
    //printGraph(network.get_graph());

    std::vector<std::vector<double>> outputs;
    for(int k = 0; k < n_samples; ++k){
        outputs.push_back(compute_network_output(network, k, node_order, output_dim));
    }

    auto outputs_tensor = vector_to_tensor(outputs);
    auto mae = torch::mean(torch::abs(outputs_tensor - Y_train));

    std::cout << "MAE BEFORE GUROBI: " << mae.item<double>() << std::endl;

    // GUROBI FORMULATION

    Formulation formulation(network, X_train, Y_train, node_order);
    weights = formulation.optimize_();

    if(arch_mode) formulation.printActiveNodes();

    network.set_network_weights(weights);

    network.setup_network_inputs(X_test);
    n_samples = n_test;
    network.set_node_bounds(n_test, node_order);
    
    outputs.clear();
    for(int k = 0; k < n_samples; ++k){
       outputs.push_back(compute_network_output(network, k, node_order, output_dim));
    }

    outputs_tensor = vector_to_tensor(outputs);
    mae = torch::mean(torch::abs(outputs_tensor - Y_test));

    std::ofstream outGurobi("../../data/results_gurobi.csv");

    if (outGurobi.is_open()){
        // Opcional: Escrever um cabeçalho
        int n_cols = Y_test.size(1);
        outGurobi << "y_test";
        for(int j = 0; j < n_cols; j++){
            outGurobi << ",y_pred_" << j;
        }
        outGurobi << "\n";
        
        // Itera sobre cada linha
        int n_rows = Y_test.size(0);
        for (int i = 0; i < n_rows; i++){
            // Obter os valores de y_test para a linha i
            auto y_test_row = Y_test[i];
            // Escreve o valor ou os valores reais (supondo que seja um único valor ou múltiplos)
            for (int j = 0; j < n_cols; j++){
                // Se for o primeiro valor da linha, não coloca vírgula antes
                if(j == 0)
                    outGurobi << y_test_row[j].item<double>();
                else
                    outGurobi << "," << y_test_row[j].item<double>();
            }
            
            // Agora escreve os valores previstos para a linha i
            auto y_pred_row = outputs_tensor[i];
            for (int j = 0; j < n_cols; j++){
                outGurobi << "," << y_pred_row[j].item<double>();
            }
            outGurobi << "\n";
        }
        outGurobi.close();
    } else {
        std::cerr << "Não foi possível abrir o arquivo results.csv para escrita." << std::endl;
    }

    std::cout << "MAE AFTER GUROBI: " << mae.item<double>() << std::endl;

    return 0;
}
