#include "tensor.h"
#include <cmath>
#include <iostream>
#include <stack>

void Tensor::backwards() {
  if (this->grad.norm() == 0) {
    this->grad.fill(1.0);
  }
  auto topo = topological_sort(this->shared_from_this());
  for (auto t : topo) {
    if (t->backward_op) {
      t->backward_op();
    }
  }
}

void clear_graph(std::shared_ptr<Tensor> loss) {
  if (!loss)
    return;
  for (auto &input : loss->inputs) {
    clear_graph(input);
  }
  loss->inputs.clear();
  loss->backward_op = nullptr;
}

std::vector<std::shared_ptr<Tensor>>
topological_sort(const std::shared_ptr<Tensor> &tensor) {
  std::vector<std::shared_ptr<Tensor>> result;
  std::stack<std::shared_ptr<Tensor>> stack;
  stack.push(tensor);
  while (!stack.empty()) {
    auto t = stack.top();

    if (t->visited == 2) {
      stack.pop();
      continue;
    }

    if (t->visited == 1) {
      t->visited = 2;
      result.push_back(t);
      stack.pop();
      continue;
    }

    t->visited = 1; // Mark as visiting children
    for (auto input : t->inputs) {
      if (input->visited == 1) {
        throw std::runtime_error("Cycle detected");
      }
      if (input->visited == 0) {
        stack.push(input);
      }
    }
  }

  std::reverse(result.begin(), result.end());

  // Also clean up visited flags so we can run again
  for (auto &r : result)
    r->visited = 0;

  return result;
}

std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  auto result = std::make_shared<Tensor>();

  if (a->data.rows() != b->data.rows() && b->data.rows() == 1) {
    result->data = a->data.rowwise() + b->data.row(0);
  } else {
    result->data = a->data + b->data;
  }

  result->grad =
      Eigen::MatrixXf::Zero(result->data.rows(), result->data.cols());
  result->inputs = {a, b};

  std::weak_ptr<Tensor> weak_result = result;
  result->backward_op = [a, b, weak_result]() {
    if (auto res = weak_result.lock()) {
      a->grad += res->grad;

      if (a->data.rows() != b->data.rows() && b->data.rows() == 1) {
        b->grad += res->grad.colwise().sum();
      } else {
        b->grad += res->grad;
      }
    }
  };
  return result;
}

std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  auto result = std::make_shared<Tensor>();
  result->data = a->data - b->data;
  result->grad =
      Eigen::MatrixXf::Zero(result->data.rows(), result->data.cols());
  result->inputs = {a, b};

  Tensor *r_ptr = result.get();
  result->backward_op = [a, b, r_ptr]() {
    a->grad += r_ptr->grad;
    b->grad -= r_ptr->grad;
  };
  return result;
}

std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  auto result = std::make_shared<Tensor>();
  result->data = a->data * b->data;
  result->grad =
      Eigen::MatrixXf::Zero(result->data.rows(), result->data.cols());
  result->inputs = {a, b};

  Tensor *r_ptr = result.get();
  result->backward_op = [a, b, r_ptr]() {
    a->grad += r_ptr->grad * b->data.transpose();
    b->grad += a->data.transpose() * r_ptr->grad;
  };
  return result;
}

std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &a, float b) {
  auto result = std::make_shared<Tensor>();
  result->data = a->data * b;
  result->grad =
      Eigen::MatrixXf::Zero(result->data.rows(), result->data.cols());
  result->inputs = {a};

  Tensor *r_ptr = result.get();
  result->backward_op = [a, b, r_ptr]() { a->grad += r_ptr->grad * b; };
  return result;
}

std::shared_ptr<Tensor> relu(const std::shared_ptr<Tensor> &a) {
  auto result = std::make_shared<Tensor>();
  result->data = a->data.cwiseMax(0.0f);
  result->grad =
      Eigen::MatrixXf::Zero(result->data.rows(), result->data.cols());
  result->inputs = {a};

  Tensor *r_ptr = result.get();
  result->backward_op = [a, r_ptr]() {
    a->grad +=
        r_ptr->grad.cwiseProduct((a->data.array() > 0).cast<float>().matrix());
  };
  return result;
}

std::shared_ptr<Tensor> sigmoid(const std::shared_ptr<Tensor> &a) {
  auto result = std::make_shared<Tensor>();
  result->data = 1.0f / (1.0f + (-a->data.array()).exp());
  result->grad =
      Eigen::MatrixXf::Zero(result->data.rows(), result->data.cols());
  result->inputs = {a};

  Tensor *r_ptr = result.get();
  result->backward_op = [a, r_ptr]() {
    // grad = result->grad * result->data * (1 - result->data)
    a->grad += (r_ptr->grad.array() * r_ptr->data.array() *
                (1.0f - r_ptr->data.array()))
                   .matrix();
  };
  return result;
}

std::shared_ptr<Tensor> softmax(const std::shared_ptr<Tensor> &a) {
  auto result = std::make_shared<Tensor>();

  Eigen::MatrixXf exps =
      (a->data.colwise() - a->data.rowwise().maxCoeff()).array().exp();
  Eigen::MatrixXf sums = exps.rowwise().sum();
  Eigen::MatrixXf probs = exps.array() / sums.replicate(1, exps.cols()).array();

  result->data = probs;
  result->grad =
      Eigen::MatrixXf::Zero(result->data.rows(), result->data.cols());
  result->inputs = {a};

  Tensor *r_ptr = result.get();
  result->backward_op = [a, r_ptr]() {
    Eigen::MatrixXf S = r_ptr->data;
    Eigen::MatrixXf dout = r_ptr->grad;

    Eigen::VectorXf sum_dout_S = (dout.array() * S.array()).rowwise().sum();

    Eigen::MatrixXf dx =
        (dout.array().colwise() - sum_dout_S.array()) * S.array();

    a->grad += dx;
  };

  return result;
}

std::shared_ptr<Tensor> softmax_crossentropy(const std::shared_ptr<Tensor> &a,
                                             const std::shared_ptr<Tensor> &b) {
  auto result = std::make_shared<Tensor>();
  Eigen::MatrixXf max_coeffs = a->data.rowwise().maxCoeff();
  Eigen::MatrixXf shifted_logits = a->data.colwise() - max_coeffs.col(0);
  Eigen::MatrixXf exps = shifted_logits.array().exp();
  Eigen::MatrixXf probs =
      exps.array() / exps.rowwise().sum().replicate(1, exps.cols()).array();

  float eps = 1e-8f;
  Eigen::MatrixXf log_probs = (probs.array() + eps).log();
  float loss_val =
      -(b->data.array() * log_probs.array()).sum() / a->data.rows();

  result->data = Eigen::MatrixXf::Constant(1, 1, loss_val);
  result->grad = Eigen::MatrixXf::Zero(1, 1);
  result->inputs = {a, b};

  std::weak_ptr<Tensor> weak_result = result;
  result->backward_op = [a, b, probs, weak_result]() {
    if (auto res = weak_result.lock()) {
      float n = static_cast<float>(a->data.rows());
      a->grad += ((probs - b->data) / n) * res->grad(0, 0);
    }
  };

  return result;
}

std::shared_ptr<Tensor>
sparse_softmax_crossentropy(const std::shared_ptr<Tensor> &logits,
                            const std::vector<int> &targets) {
  auto result = std::make_shared<Tensor>();
  int rows = logits->data.rows();
  int cols = logits->data.cols();

  float total_loss = 0.0f;

  for (int i = 0; i < rows; ++i) {
    float max_coeff = logits->data.row(i).maxCoeff();
    float sum_exp = (logits->data.row(i).array() - max_coeff).exp().sum();
    float log_sum_exp = std::log(sum_exp) + max_coeff;
    float term = logits->data(i, targets[i]) - log_sum_exp;
    total_loss -= term;
  }

  float mean_loss = total_loss / rows;

  result->data = Eigen::MatrixXf::Constant(1, 1, mean_loss);
  result->grad = Eigen::MatrixXf::Zero(1, 1);
  result->inputs = {logits};

  std::weak_ptr<Tensor> weak_result = result;
  result->backward_op = [logits, targets, weak_result, rows, cols]() {
    if (auto res = weak_result.lock()) {
      float upstream_grad = res->grad(0, 0);
      float scale = upstream_grad / rows;

#pragma omp parallel for
      for (int i = 0; i < rows; ++i) {
        float max_coeff = logits->data.row(i).maxCoeff();
        Eigen::ArrayXf exp_shifted =
            (logits->data.row(i).array() - max_coeff).exp();
        float sum_exp = exp_shifted.sum();

        Eigen::VectorXf grad_row = (exp_shifted / sum_exp) * scale;
        grad_row(targets[i]) -= scale;

        logits->grad.row(i) += grad_row.transpose();
      }
    }
  };

  return result;
}

std::shared_ptr<Tensor> transpose(const std::shared_ptr<Tensor> &a) {
  auto result = std::make_shared<Tensor>();

  result->data = a->data.transpose();
  result->grad =
      Eigen::MatrixXf::Zero(result->data.rows(), result->data.cols());
  result->inputs = {a};

  std::weak_ptr<Tensor> weak_result = result;
  result->backward_op = [a, weak_result]() {
    if (auto res = weak_result.lock()) {
      a->grad += res->grad.transpose();
    }
  };

  return result;
}

std::shared_ptr<Tensor> reshape(const std::shared_ptr<Tensor> &a, int rows,
                                int cols) {
  auto result = std::make_shared<Tensor>();

  int old_rows = a->data.rows();
  int old_cols = a->data.cols();

  result->data = a->data.reshaped(rows, cols);
  result->grad = Eigen::MatrixXf::Zero(rows, cols);
  result->inputs = {a};

  std::weak_ptr<Tensor> weak_result = result;
  result->backward_op = [a, weak_result, old_rows, old_cols]() {
    if (auto res = weak_result.lock()) {
      a->grad += res->grad.reshaped(old_rows, old_cols);
    }
  };

  return result;
}

std::shared_ptr<Tensor> embedding_lookup(std::shared_ptr<Tensor> weight,
                                         const std::vector<int> &indices) {
  auto result = std::make_shared<Tensor>();

  int num_indices = indices.size();
  int hidden_dim = weight->data.cols();

  result->data.resize(num_indices, hidden_dim);
  for (int i = 0; i < num_indices; ++i) {
    result->data.row(i) = weight->data.row(indices[i]);
  }

  result->grad = Eigen::MatrixXf::Zero(num_indices, hidden_dim);
  result->inputs = {weight};

  std::weak_ptr<Tensor> weak_result = result;
  result->backward_op = [weight, indices, weak_result]() {
    if (auto res = weak_result.lock()) {
      for (int i = 0; i < indices.size(); ++i) {
        weight->grad.row(indices[i]) += res->grad.row(i);
      }
    }
  };

  return result;
}

std::shared_ptr<Tensor> layer_norm(std::shared_ptr<Tensor> x,
                                   std::shared_ptr<Tensor> gamma,
                                   std::shared_ptr<Tensor> beta) {
  auto result = std::make_shared<Tensor>();
  float eps = 1e-5f;
  int M = x->data.rows();
  int N = x->data.cols();

  Eigen::VectorXf mean = x->data.rowwise().mean();

  Eigen::MatrixXf centered = x->data.colwise() - mean;
  Eigen::VectorXf var = centered.array().square().rowwise().mean();

  Eigen::VectorXf std_inv = (var.array() + eps).sqrt().inverse();
  Eigen::MatrixXf x_hat = centered.array().colwise() * std_inv.array();

  result->data =
      (x_hat.array().rowwise() * gamma->data.row(0).array()).rowwise() +
      beta->data.row(0).array();

  result->grad =
      Eigen::MatrixXf::Zero(result->data.rows(), result->data.cols());
  result->inputs = {x, gamma, beta};
  std::weak_ptr<Tensor> weak_result = result;

  result->backward_op = [x, gamma, beta, x_hat, std_inv, weak_result, N]() {
    if (auto res = weak_result.lock()) {
      Eigen::MatrixXf dy = res->grad;

      gamma->grad.row(0) +=
          (dy.array() * x_hat.array()).colwise().sum().matrix();
      beta->grad.row(0) += dy.colwise().sum();

      Eigen::MatrixXf dx_hat =
          dy.array().rowwise() * gamma->data.row(0).array();

      Eigen::VectorXf sum_dx_hat = dx_hat.rowwise().sum();
      Eigen::VectorXf sum_dx_hat_x_hat =
          (dx_hat.array() * x_hat.array()).rowwise().sum();

      Eigen::MatrixXf dx = N * dx_hat;
      dx.colwise() -= sum_dx_hat;
      dx.array() -= x_hat.array().colwise() * sum_dx_hat_x_hat.array();

      dx.array().colwise() *= (std_inv.array() / N);

      x->grad += dx;
    }
  };

  return result;
}

std::shared_ptr<Tensor> gelu(const std::shared_ptr<Tensor> &a) {
  auto result = std::make_shared<Tensor>();

  auto x = a->data.array();
  auto x_cubed = x * x * x;
  auto inner = std::sqrt(2.0f / M_PI) * (x + 0.044715f * x_cubed);
  auto tanh_inner = inner.tanh();

  result->data = 0.5f * x * (1.0f + tanh_inner);
  result->grad =
      Eigen::MatrixXf::Zero(result->data.rows(), result->data.cols());
  result->inputs = {a};

  std::weak_ptr<Tensor> weak_result = result;
  result->backward_op = [a, weak_result]() {
    if (auto res = weak_result.lock()) {
      auto x = a->data.array();
      auto x_sq = x * x;
      auto x_cu = x_sq * x;
      auto inner = 0.797885f * (x + 0.044715f * x_cu);
      auto sech_sq = 1.0f / (inner.cosh() * inner.cosh());

      auto deriv =
          0.5f * (1.0f + inner.tanh()) +
          (0.5f * x * sech_sq * 0.797885f * (1.0f + 3.0f * 0.044715f * x_sq));

      a->grad.array() += res->grad.array() * deriv;
    }
  };
  return result;
}

std::shared_ptr<Tensor> add_positional_encoding(std::shared_ptr<Tensor> x,
                                                int seq_len) {
  int total_rows = x->data.rows();
  int d_model = x->data.cols();

  Eigen::MatrixXf pe = Eigen::MatrixXf::Zero(total_rows, d_model);

  for (int row = 0; row < total_rows; ++row) {
    int pos = row % seq_len;
    for (int i = 0; i < d_model; i += 2) {
      float div_term = std::pow(10000.0f, (float)i / (float)d_model);
      pe(row, i) = std::sin(pos / div_term);
      if (i + 1 < d_model) {
        pe(row, i + 1) = std::cos(pos / div_term);
      }
    }
  }

  auto pe_tensor = std::make_shared<Tensor>();
  pe_tensor->data = pe;
  pe_tensor->grad = Eigen::MatrixXf::Zero(total_rows, d_model);

  return x + pe_tensor;
}

std::shared_ptr<Tensor> split_heads(const std::shared_ptr<Tensor> &a,
                                    int n_heads) {
  auto result = std::make_shared<Tensor>();
  int seq_len = a->data.rows();
  int hidden_dim = a->data.cols();
  int head_dim = hidden_dim / n_heads;

  result->data.resize(seq_len * n_heads, head_dim);
  result->grad = Eigen::MatrixXf::Zero(seq_len * n_heads, head_dim);

  for (int h = 0; h < n_heads; ++h) {
    result->data.block(h * seq_len, 0, seq_len, head_dim) =
        a->data.block(0, h * head_dim, seq_len, head_dim);
  }

  result->inputs = {a};
  std::weak_ptr<Tensor> weak_result = result;

  result->backward_op = [a, weak_result, n_heads, seq_len, head_dim]() {
    if (auto res = weak_result.lock()) {
      for (int h = 0; h < n_heads; ++h) {
        a->grad.block(0, h * head_dim, seq_len, head_dim) +=
            res->grad.block(h * seq_len, 0, seq_len, head_dim);
      }
    }
  };
  return result;
}

std::shared_ptr<Tensor> merge_heads(const std::shared_ptr<Tensor> &a,
                                    int n_heads) {
  auto result = std::make_shared<Tensor>();
  int total_rows = a->data.rows();
  int head_dim = a->data.cols();
  int seq_len = total_rows / n_heads;
  int hidden_dim = n_heads * head_dim;

  result->data.resize(seq_len, hidden_dim);
  result->grad = Eigen::MatrixXf::Zero(seq_len, hidden_dim);

  for (int h = 0; h < n_heads; ++h) {
    result->data.block(0, h * head_dim, seq_len, head_dim) =
        a->data.block(h * seq_len, 0, seq_len, head_dim);
  }

  result->inputs = {a};
  std::weak_ptr<Tensor> weak_result = result;

  result->backward_op = [a, weak_result, n_heads, seq_len, head_dim]() {
    if (auto res = weak_result.lock()) {
      for (int h = 0; h < n_heads; ++h) {
        a->grad.block(h * seq_len, 0, seq_len, head_dim) +=
            res->grad.block(0, h * head_dim, seq_len, head_dim);
      }
    }
  };
  return result;
}

std::shared_ptr<Tensor> efficient_attention(const std::shared_ptr<Tensor> &q,
                                            const std::shared_ptr<Tensor> &k,
                                            const std::shared_ptr<Tensor> &v,
                                            int seq_len_per_sample) {
  auto result = std::make_shared<Tensor>();
  int total_rows = q->data.rows();
  int head_dim = q->data.cols();
  int T = seq_len_per_sample;
  int N = total_rows / T;

  result->data.resize(total_rows, head_dim);
  result->grad = Eigen::MatrixXf::Zero(total_rows, head_dim);
  result->inputs = {q, k, v};

  float scale = 1.0f / std::sqrt((float)head_dim);
  float neg_inf = -1e9f;

  Eigen::MatrixXf all_weights(total_rows, T);

#pragma omp parallel for
  for (int i = 0; i < N; ++i) {
    int start_row = i * T;

    auto Q_block = q->data.block(start_row, 0, T, head_dim);
    auto K_block = k->data.block(start_row, 0, T, head_dim);
    auto V_block = v->data.block(start_row, 0, T, head_dim);

    Eigen::MatrixXf scores = Q_block * K_block.transpose();
    scores *= scale;

    for (int r = 0; r < T; ++r) {
      for (int c = r + 1; c < T; ++c) {
        scores(r, c) = neg_inf;
      }
    }

    // Softmax
    Eigen::MatrixXf exps =
        (scores.colwise() - scores.rowwise().maxCoeff()).array().exp();
    Eigen::MatrixXf weights =
        exps.array().colwise() / exps.rowwise().sum().array();

    all_weights.block(start_row, 0, T, T) = weights;

    result->data.block(start_row, 0, T, head_dim) = weights * V_block;
  }

  std::weak_ptr<Tensor> weak_result = result;

  result->backward_op = [q, k, v, weak_result, all_weights, T, N, head_dim,
                         scale]() {
    if (auto res = weak_result.lock()) {

#pragma omp parallel for
      for (int i = 0; i < N; ++i) {
        int start_row = i * T;

        auto weights = all_weights.block(start_row, 0, T, T);
        auto grad_out = res->grad.block(start_row, 0, T, head_dim);
        auto V_block = v->data.block(start_row, 0, T, head_dim);
        auto Q_block = q->data.block(start_row, 0, T, head_dim);
        auto K_block = k->data.block(start_row, 0, T, head_dim);

        v->grad.block(start_row, 0, T, head_dim) +=
            weights.transpose() * grad_out;

        Eigen::MatrixXf dWeights = grad_out * V_block.transpose();

        Eigen::VectorXf sum_dWeights_weights =
            (dWeights.array() * weights.array()).rowwise().sum();
        Eigen::MatrixXf dScores =
            (dWeights.array().colwise() - sum_dWeights_weights.array()) *
            weights.array();
        dScores *= scale;

        q->grad.block(start_row, 0, T, head_dim) += dScores * K_block;

        k->grad.block(start_row, 0, T, head_dim) +=
            dScores.transpose() * Q_block;
      }
    }
  };

  return result;
}
