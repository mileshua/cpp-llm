#pragma once
#include "layernorm.h"
#include "linear.h"
#include "mlp.h"
#include "multiheadattention.h"
class TransformerBlock {
public:
  LayerNorm ln1, ln2;
  MultiHeadAttention attn;
  TransformerMLP mlp;

  TransformerBlock(int hidden_dim, int n_heads)
      : ln1(hidden_dim), ln2(hidden_dim), attn(hidden_dim, n_heads),
        mlp(hidden_dim) {}

  std::shared_ptr<Tensor> forward(std::shared_ptr<Tensor> x, int seq_len) {
    auto norm1 = ln1.forward(x);
    auto attn_out = attn.forward(norm1, seq_len);
    auto x1 = x + attn_out;

    auto norm2 = ln2.forward(x1);
    auto mlp_out = mlp.forward(norm2);
    auto x2 = x1 + mlp_out;

    return x2;
  }

  std::vector<std::shared_ptr<Tensor>> parameters() {
    std::vector<std::shared_ptr<Tensor>> p;
    auto p1 = ln1.parameters();
    p.insert(p.end(), p1.begin(), p1.end());
    auto p2 = attn.parameters();
    p.insert(p.end(), p2.begin(), p2.end());
    auto p3 = ln2.parameters();
    p.insert(p.end(), p3.begin(), p3.end());
    auto p4 = mlp.parameters();
    p.insert(p.end(), p4.begin(), p4.end());
    return p;
  }
};
