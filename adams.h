#pragma once
#include "tensor.h"
#include <map>

class Adam {
public:
  float lr, beta1, beta2, eps;
  int t = 0;

  std::map<Tensor *, Eigen::MatrixXf> m;
  std::map<Tensor *, Eigen::MatrixXf> v;

  Adam(float learning_rate = 0.001f, float b1 = 0.9f, float b2 = 0.999f,
       float e = 1e-8f)
      : lr(learning_rate), beta1(b1), beta2(b2), eps(e) {}

  void step(std::vector<std::shared_ptr<Tensor>> &params) {
    t++; 

    for (auto &p : params) {
      Tensor *ptr = p.get();

      if (m.find(ptr) == m.end()) {
        m[ptr] = Eigen::MatrixXf::Zero(p->data.rows(), p->data.cols());
        v[ptr] = Eigen::MatrixXf::Zero(p->data.rows(), p->data.cols());
      }

      m[ptr] = beta1 * m[ptr] + (1.0f - beta1) * p->grad;

      v[ptr] =
          beta2 * v[ptr] + (1.0f - beta2) * p->grad.array().square().matrix();

      float m_corr = 1.0f - std::pow(beta1, t);
      float v_corr = 1.0f - std::pow(beta2, t);

      p->data.array() -= lr * (m[ptr].array() / m_corr) /
                         ((v[ptr].array() / v_corr).sqrt() + eps);
      p->grad.setZero();
    }
  }
};