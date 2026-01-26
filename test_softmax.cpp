#include "tensor.h"
#include <cassert>
#include <cmath>
#include <iostream>

bool is_close(float a, float b, float tol = 1e-5) {
  return std::abs(a - b) < tol;
}

int main() {
  // 1. Verify Forward Pass
  auto t = std::make_shared<Tensor>();
  t->data = Eigen::MatrixXf(2, 3);
  t->data << 1.0, 2.0, 3.0, 1.0, 0.0, 0.0;
  t->grad = Eigen::MatrixXf::Zero(2, 3);

  // Expected output for [1, 2, 3]:
  // exp(1-3), exp(2-3), exp(3-3) => e^-2, e^-1, 1
  // sum = 0.1353 + 0.3678 + 1 = 1.5032
  // probs = [0.0900, 0.2447, 0.6652]

  auto out = softmax(t);

  std::cout << "Input:\n" << t->data << "\n\n";
  std::cout << "Softmax Output:\n" << out->data << "\n\n";

  // Check if rows sum to 1
  Eigen::VectorXf row_sums = out->data.rowwise().sum();
  for (int i = 0; i < row_sums.size(); ++i) {
    if (!is_close(row_sums[i], 1.0f)) {
      std::cerr << "Row " << i << " does not sum to 1. Sum: " << row_sums[i]
                << std::endl;
      return 1;
    }
  }

  // 2. Verify Backward Pass
  out->grad = Eigen::MatrixXf::Ones(2, 3); // dL/dy = 1
  out->backwards();

  std::cout << "Input Gradients:\n" << t->grad << "\n\n";

  // Manual check for gradient if dL/dy = 1
  // dL/dx_i = Sum_j(dL/dy_j * dy_j/dx_i)
  // dy_j/dx_i = y_i(delta_ij - y_j)
  // If dL/dy_j = 1 for all j:
  // dL/dx_i = Sum_j (1 * y_i(delta_ij - y_j))
  //         = y_i (1 - Sum_j y_j)
  //         = y_i (1 - 1) = 0
  // So if grad output is all 1s, input grad should be all 0s!

  if (t->grad.norm() > 1e-5) {
    std::cerr << "Gradient check failed! Expected close to 0, got norm: "
              << t->grad.norm() << std::endl;
    return 1;
  }

  std::cout << "All tests passed!" << std::endl;
  return 0;
}
