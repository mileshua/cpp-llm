#include "tensor.h"
#include <iostream>
#include <vector>

int main() {
  srand(time(0));

  Eigen::MatrixXf input_data(4, 2);
  input_data << 0, 0, 0, 1, 1, 0, 1, 1;

  Eigen::MatrixXf target_data(4, 1);
  target_data << 0, 1, 1, 0;

  auto inputs = std::make_shared<Tensor>();
  inputs->data = input_data;
  inputs->grad = Eigen::MatrixXf::Zero(4, 2);

  auto targets = std::make_shared<Tensor>();
  targets->data = target_data;
  targets->grad = Eigen::MatrixXf::Zero(4, 1);

  auto W1 = std::make_shared<Tensor>();
  W1->data = Eigen::MatrixXf::Random(2, 4) * 0.5f;
  W1->grad = Eigen::MatrixXf::Zero(2, 4);

  auto B1 = std::make_shared<Tensor>();
  B1->data = Eigen::MatrixXf::Random(4, 4) * 0.5f;
  B1->grad = Eigen::MatrixXf::Zero(4, 4);

  auto W2 = std::make_shared<Tensor>();
  W2->data = Eigen::MatrixXf::Random(4, 1) * 0.5f;
  W2->grad = Eigen::MatrixXf::Zero(4, 1);

  auto B2 = std::make_shared<Tensor>();
  B2->data = Eigen::MatrixXf::Random(4, 1) * 0.5f;
  B2->grad = Eigen::MatrixXf::Zero(4, 1);

  float learning_rate = 0.1;
  int epochs = 10000;

  for (int i = 0; i < epochs; ++i) {
    auto h1_linear = inputs * W1 + B1;

    auto h1 = relu(h1_linear);

    auto logits = h1 * W2 + B2;

    auto preds = sigmoid(logits);

    auto diff = preds - targets;


    diff->grad = diff->data;
    diff->backwards();

    // Update
    W1->data -= learning_rate * W1->grad;
    B1->data -= learning_rate * B1->grad;
    W2->data -= learning_rate * W2->grad;
    B2->data -= learning_rate * B2->grad;

    W1->grad.setZero();
    B1->grad.setZero();
    W2->grad.setZero();
    B2->grad.setZero();

    if (i % 1000 == 0) {
      float loss_val = 0.5f * (diff->data.array().square()).sum();
      std::cout << "Epoch " << i << " Loss: " << loss_val << std::endl;
    }
  }

  // Test
  auto h1_test = relu(inputs * W1 + B1);
  auto preds_test = sigmoid(h1_test * W2 + B2);
  std::cout << "\nPredictions:\n" << preds_test->data << std::endl;
  std::cout << "Targets:\n" << target_data << std::endl;

  return 0;
}