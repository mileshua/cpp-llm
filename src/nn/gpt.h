#pragma once
#include "embedding.h"
#include "layernorm.h"
#include "linear.h"
#include "mlp.h"
#include "multiheadattention.h"
#include "tensor.h"
#include "transformerblock.h"
#include <fstream>
#include <iostream>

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

  std::shared_ptr<Tensor> forward(const std::vector<int> &input_ids,
                                  int seq_len) {
    auto x = token_emb.forward(input_ids);

    // Scale embeddings by sqrt(d_model)
    float scale = std::sqrt((float)x->data.cols());
    x = x * scale;

    x = add_positional_encoding(x, seq_len);

    for (auto &block : blocks) {
      x = block->forward(x, seq_len);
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

  void save(const std::string &path) {
    std::ofstream file(path, std::ios::binary);
    if (!file.is_open()) {
      std::cerr << "Could not open file for saving: " << path << std::endl;
      return;
    }

    auto params = parameters();
    for (auto &p : params) {
      int rows = p->data.rows();
      int cols = p->data.cols();
      file.write(reinterpret_cast<const char *>(&rows), sizeof(int));
      file.write(reinterpret_cast<const char *>(&cols), sizeof(int));
      file.write(reinterpret_cast<const char *>(p->data.data()),
                 rows * cols * sizeof(float));
    }
    file.close();
    std::cout << "Model saved to " << path << std::endl;
  }

  void load(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
      std::cerr << "Could not open file for loading: " << path << std::endl;
      exit(1);
    }

    auto params = parameters();
    for (auto &p : params) {
      int rows, cols;
      file.read(reinterpret_cast<char *>(&rows), sizeof(int));
      file.read(reinterpret_cast<char *>(&cols), sizeof(int));

      if (rows != p->data.rows() || cols != p->data.cols()) {
        std::cerr << "Shape mismatch loading model. Expected " << p->data.rows()
                  << "x" << p->data.cols() << ", got " << rows << "x" << cols
                  << std::endl;
        exit(1);
      }

      file.read(reinterpret_cast<char *>(p->data.data()),
                rows * cols * sizeof(float));
    }
    file.close();
    std::cout << "Model loaded from " << path << std::endl;
  }
};
