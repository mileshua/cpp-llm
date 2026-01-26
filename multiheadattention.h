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

  std::shared_ptr<Tensor> forward(std::shared_ptr<Tensor> x) {
    int seq_len = x->data.rows();
    int hidden_dim = x->data.cols();

    // 1. Projections (Forward through Linear layers)
    auto Q = w_q.forward(x); // (seq_len, hidden_dim)
    auto K = w_k.forward(x);
    auto V = w_v.forward(x);

    // 2. The Split (Mental Model: sequence of heads)
    // Since we are using 2D matrices, we reshape to (seq_len * n_heads,
    // head_dim) This allows us to process all heads as one giant matrix
    // multiplication
    auto Q_split = reshape(Q, seq_len * n_heads, head_dim);
    auto K_split = reshape(K, seq_len * n_heads, head_dim);
    auto V_split = reshape(V, seq_len * n_heads, head_dim);

    // 3. Scaled Dot-Product Attention
    // scores = (Q * K^T) / sqrt(head_dim)
    float scale = 1.0f / std::sqrt((float)head_dim);
    auto scores = Q_split * transpose(K_split);

    // Multiply by scale (you'll need an operator* for Tensor and float)
    auto scaled_scores = scores * scale;

    // Causal Masking
    // Rows correspond to (Time, Head_Slice) tuples. Time varies fastest
    // (conceptually in blocks of S). Row r corresponds to time step (r %
    // seq_len). We want to prevent attending to future tokens: mask if
    // time(query) < time(key). i.e., (row % seq_len) < (col % seq_len).

    auto mask = std::make_shared<Tensor>();
    int rows = scaled_scores->data.rows();
    int cols = scaled_scores->data.cols(); // Should be same as rows
    mask->data = Eigen::MatrixXf::Zero(rows, cols);
    mask->grad =
        Eigen::MatrixXf::Zero(rows, cols); // No grad needed for mask really

    float neg_inf = -1e9f;
    for (int i = 0; i < rows; ++i) {
      for (int j = 0; j < cols; ++j) {
        if ((i % seq_len) < (j % seq_len)) {
          mask->data(i, j) = neg_inf;
        }
      }
    }

    // Add mask. logic: scores + mask
    auto masked_scores = scaled_scores + mask;

    auto weights = softmax(masked_scores); // Row-wise softmax

    auto context_split = weights * V_split;

    // 4. Merge and Project
    auto context = reshape(context_split, seq_len, hidden_dim);
    return w_out.forward(context);
  }

  std::vector<std::shared_ptr<Tensor>> parameters() {
    return {w_q.W, w_q.b, w_k.W, w_k.b, w_v.W, w_v.b, w_out.W, w_out.b};
  }
};