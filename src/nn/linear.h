#pragma once
#include "tensor.h"

class Linear {
public:
  std::shared_ptr<Tensor> W, b;

  Linear(int in_features, int out_features) {
    W = std::make_shared<Tensor>();
    float limit = std::sqrt(6.0f / (in_features + out_features));
    W->data =
        (Eigen::MatrixXf::Random(in_features, out_features).array() * limit)
            .matrix();
    W->grad = Eigen::MatrixXf::Zero(in_features, out_features);

    b = std::make_shared<Tensor>();
    b->data = Eigen::MatrixXf::Zero(1, out_features);
    b->grad = Eigen::MatrixXf::Zero(1, out_features);
  }

  std::shared_ptr<Tensor> forward(std::shared_ptr<Tensor> input) {
    return (input * W) + b;
  }

  std::vector<std::shared_ptr<Tensor>> parameters() { return {W, b}; }
};
