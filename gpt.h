#pragma once
#include "embedding.h"
#include "layernorm.h"
#include "linear.h"
#include "mlp.h"
#include "multiheadattention.h"
#include "tensor.h"
#include "transformerblock.h"

class SimpleGPT {
public:
  Embedding token_emb;
  std::vector<std::unique_ptr<TransformerBlock>> blocks;
  LayerNorm final_ln;
  Linear lm_head;

  SimpleGPT(int vocab_size, int hidden_dim, int n_heads, int n_layers)
      : token_emb(vocab_size, hidden_dim), final_ln(hidden_dim),
        lm_head(hidden_dim, vocab_size) {

    for (int i = 0; i < n_layers; ++i) {
      blocks.push_back(std::make_unique<TransformerBlock>(hidden_dim, n_heads));
    }
  }

  std::shared_ptr<Tensor> forward(const std::vector<int> &input_ids) {
    auto x = token_emb.forward(input_ids);

    x = add_positional_encoding(x);

    for (auto &block : blocks) {
      x = block->forward(x);
    }

    x = final_ln.forward(x);
    return lm_head.forward(x);
  }

  std::vector<std::shared_ptr<Tensor>> parameters() {
    std::vector<std::shared_ptr<Tensor>> p = token_emb.parameters();
    for (auto &block : blocks) {
      auto bp = block->parameters();
      p.insert(p.end(), bp.begin(), bp.end());
    }
    auto ln_p = final_ln.parameters();
    p.insert(p.end(), ln_p.begin(), ln_p.end());
    auto h_p = lm_head.parameters();
    p.insert(p.end(), h_p.begin(), h_p.end());
    return p;
  }
};