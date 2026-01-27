#pragma once
#include "linear.h"
#include "tensor.h"
class TransformerMLP {
public:
  Linear w_up;
  Linear w_down;

  TransformerMLP(int hidden_dim)
      : w_up(hidden_dim, hidden_dim * 4), w_down(hidden_dim * 4, hidden_dim) {}

  std::shared_ptr<Tensor> forward(std::shared_ptr<Tensor> x) {
    auto h = w_up.forward(x);
    auto a = gelu(h);
    return w_down.forward(a);
  }
  std::vector<std::shared_ptr<Tensor>> parameters() {
    return {w_up.W, w_up.b, w_down.W, w_down.b};
  }
};
