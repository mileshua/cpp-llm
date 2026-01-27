#pragma once
#include "linear.h"

class MultiHeadAttention {
public:
  int n_heads;
  int head_dim;
  Linear w_q, w_k, w_v, w_out;

  MultiHeadAttention(int hidden_dim, int n_heads)
      : n_heads(n_heads), head_dim(hidden_dim / n_heads),
        w_q(hidden_dim, hidden_dim), w_k(hidden_dim, hidden_dim),
        w_v(hidden_dim, hidden_dim), w_out(hidden_dim, hidden_dim) {}

  std::shared_ptr<Tensor> forward(std::shared_ptr<Tensor> x,
                                  int seq_len_per_sample) {
    int total_rows = x->data.rows(); // B * T
    int hidden_dim = x->data.cols();

    auto Q = w_q.forward(x);
    auto K = w_k.forward(x);
    auto V = w_v.forward(x);

    auto Q_split = split_heads(Q, n_heads);
    auto K_split = split_heads(K, n_heads);
    auto V_split = split_heads(V, n_heads);

    auto context_split =
        efficient_attention(Q_split, K_split, V_split, seq_len_per_sample);

    auto context = merge_heads(context_split, n_heads);
    return w_out.forward(context);
  }

  std::vector<std::shared_ptr<Tensor>> parameters() {
    return {w_q.W, w_q.b, w_k.W, w_k.b, w_v.W, w_v.b, w_out.W, w_out.b};
  }
};
