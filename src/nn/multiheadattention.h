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

    float scale = 1.0f / std::sqrt((float)head_dim);
    auto scores = Q_split * transpose(K_split);

    auto scaled_scores = scores * scale;

    auto mask = std::make_shared<Tensor>();
    int rows = scaled_scores->data.rows();
    int cols = scaled_scores->data.cols();
    mask->data = Eigen::MatrixXf::Zero(rows, cols);
    mask->grad = Eigen::MatrixXf::Zero(rows, cols);

    float neg_inf = -1e9f;

    for (int i = 0; i < rows; ++i) {
      for (int j = 0; j < cols; ++j) {
        int total_seq_len = total_rows;
        int head_i = i / total_seq_len;
        int head_j = j / total_seq_len;
        int linear_i = i % total_seq_len;
        int linear_j = j % total_seq_len;

        int batch_i = linear_i / seq_len_per_sample;
        int batch_j = linear_j / seq_len_per_sample;

        int time_i = linear_i % seq_len_per_sample;
        int time_j = linear_j % seq_len_per_sample;

        if (head_i != head_j) {
          mask->data(i, j) = neg_inf;
        } else if (batch_i != batch_j) {
          mask->data(i, j) = neg_inf;
        } else if (time_j > time_i) {
          mask->data(i, j) = neg_inf;
        }
      }
    }

    // Add mask. logic: scores + mask
    auto masked_scores = scaled_scores + mask;

    auto weights = softmax(masked_scores);

    auto context_split = weights * V_split;

    auto context = merge_heads(context_split, n_heads);
    return w_out.forward(context);
  }

  std::vector<std::shared_ptr<Tensor>> parameters() {
    return {w_q.W, w_q.b, w_k.W, w_k.b, w_v.W, w_v.b, w_out.W, w_out.b};
  }
};
