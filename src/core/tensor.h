#pragma once

#include "Eigen/Core"
#include <functional>
#include <memory>
#include <vector>

struct Tensor : std::enable_shared_from_this<Tensor> {
  Eigen::MatrixXf data;
  Eigen::MatrixXf grad;

  std::vector<std::shared_ptr<Tensor>> inputs;

  std::function<void()> backward_op = nullptr;

  int visited = 0; // for topological sort

  void backwards();
};

void clear_graph(std::shared_ptr<Tensor> loss);

std::vector<std::shared_ptr<Tensor>>
topological_sort(const std::shared_ptr<Tensor> &tensor);

std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b);

std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b);

std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b);
std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &a, float b);
std::shared_ptr<Tensor> transpose(const std::shared_ptr<Tensor> &a);
std::shared_ptr<Tensor> reshape(const std::shared_ptr<Tensor> &a, int rows,
                                int cols);
std::shared_ptr<Tensor> split_heads(const std::shared_ptr<Tensor> &a,
                                    int n_heads);
std::shared_ptr<Tensor> merge_heads(const std::shared_ptr<Tensor> &a,
                                    int n_heads);

std::shared_ptr<Tensor> relu(const std::shared_ptr<Tensor> &a);
std::shared_ptr<Tensor> gelu(const std::shared_ptr<Tensor> &a);
std::shared_ptr<Tensor> sigmoid(const std::shared_ptr<Tensor> &a);
std::shared_ptr<Tensor> softmax(const std::shared_ptr<Tensor> &a);
std::shared_ptr<Tensor> softmax_crossentropy(const std::shared_ptr<Tensor> &a,
                                             const std::shared_ptr<Tensor> &b);

std::shared_ptr<Tensor>
sparse_softmax_crossentropy(const std::shared_ptr<Tensor> &logits,
                            const std::vector<int> &targets);
std::shared_ptr<Tensor> embedding_lookup(std::shared_ptr<Tensor> weight,
                                         const std::vector<int> &indices);

std::shared_ptr<Tensor> layer_norm(std::shared_ptr<Tensor> x,
                                   std::shared_ptr<Tensor> gamma,
                                   std::shared_ptr<Tensor> beta);
std::shared_ptr<Tensor> add_positional_encoding(std::shared_ptr<Tensor> x,
                                                int seq_len);
std::shared_ptr<Tensor> efficient_attention(const std::shared_ptr<Tensor> &q,
                                            const std::shared_ptr<Tensor> &k,
                                            const std::shared_ptr<Tensor> &v,
                                            int seq_len_per_sample);
