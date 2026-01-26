#pragma once

#include "tensor.h"

class LayerNorm {
public:
  std::shared_ptr<Tensor> gamma;
  std::shared_ptr<Tensor> beta;

  LayerNorm(int hidden_dim) {
    gamma = std::make_shared<Tensor>();
    gamma->data = Eigen::MatrixXf::Ones(1, hidden_dim);
    gamma->grad = Eigen::MatrixXf::Zero(1, hidden_dim);

    beta = std::make_shared<Tensor>();
    beta->data = Eigen::MatrixXf::Zero(1, hidden_dim);
    beta->grad = Eigen::MatrixXf::Zero(1, hidden_dim);
  }

  std::shared_ptr<Tensor> forward(std::shared_ptr<Tensor> input) {
    return layer_norm(input, gamma, beta);
  }

  std::vector<std::shared_ptr<Tensor>> parameters() {
    return {gamma, beta};
  }
};