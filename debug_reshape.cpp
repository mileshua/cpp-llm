#include <Eigen/Core>
#include <iostream>

int main() {
  // S=2, H=2, D=1.  Original Matrix (S, H*D) = (2, 2).
  Eigen::MatrixXf M(2, 2);
  // Fill with indices to track
  // (0,0) t0_h0
  // (0,1) t0_h1
  // (1,0) t1_h0
  // (1,1) t1_h1

  // In Eigen (Column Major):
  // Memory: (0,0), (1,0), (0,1), (1,1)
  // Values: 11,    21,    12,    22

  M(0, 0) = 0.0; // t0
  M(1, 0) = 1.0; // t1
  M(0, 1) = 0.1; // t0
  M(1, 1) = 1.1; // t1

  std::cout << "Original (2x2):\n" << M << std::endl;

  // Reshape to (S*H, D) = (4, 1)
  Eigen::MatrixXf R = M.reshaped(4, 1);

  std::cout << "Reshaped (4x1):\n" << R << std::endl;

  // Trace elements
  for (int i = 0; i < 4; ++i) {
    std::cout << "Row " << i << ": " << R(i, 0) << std::endl;
  }

  return 0;
}
