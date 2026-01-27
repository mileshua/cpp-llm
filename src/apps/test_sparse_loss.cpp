#include "tensor.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

bool is_close(float a, float b, float tol = 1e-4) {
  return std::abs(a - b) < tol;
}

int main() {
  std::cout << "Testing sparse_softmax_crossentropy..." << std::endl;

  // Setup dimensions
  int batch_size = 2;
  int vocab_size = 4;

  // Create random logits
  auto logits = std::make_shared<Tensor>();
  logits->data = Eigen::MatrixXf::Random(batch_size, vocab_size);
  logits->grad = Eigen::MatrixXf::Zero(batch_size, vocab_size);

  // Create targets
  std::vector<int> targets = {1, 3}; // Correct classes for the 2 samples

  // --- compute via sparse_softmax_crossentropy ---
  auto sparse_loss = sparse_softmax_crossentropy(logits, targets);
  sparse_loss->backwards();

  float val_sparse = sparse_loss->data(0, 0);
  Eigen::MatrixXf grad_sparse = logits->grad;

  // Reset gradients
  logits->grad.setZero();

  // --- compute via standard softmax_crossentropy ---
  // Create one-hot targets tensor
  auto targets_tensor = std::make_shared<Tensor>();
  targets_tensor->data = Eigen::MatrixXf::Zero(batch_size, vocab_size);
  for (int i = 0; i < batch_size; ++i) {
    targets_tensor->data(i, targets[i]) = 1.0f;
  }
  targets_tensor->grad = Eigen::MatrixXf::Zero(batch_size, vocab_size);

  auto dense_loss = softmax_crossentropy(logits, targets_tensor);
  dense_loss->backwards();

  float val_dense = dense_loss->data(0, 0);
  Eigen::MatrixXf grad_dense = logits->grad;

  // --- Compare ---
  std::cout << "Sparse Loss: " << val_sparse << std::endl;
  std::cout << "Dense Loss:  " << val_dense << std::endl;

  if (!is_close(val_sparse, val_dense)) {
    std::cerr << "Loss mismatch!" << std::endl;
    return 1;
  }

  std::cout << "Gradients (Sparse):\n" << grad_sparse << std::endl;
  std::cout << "Gradients (Dense):\n" << grad_dense << std::endl;

  if (!grad_sparse.isApprox(grad_dense, 1e-4)) {
    std::cerr << "Gradient mismatch!" << std::endl;
    return 1;
  }

  std::cout << "Test PASSED: Sparse and Dense implementations match."
            << std::endl;
  return 0;
}
