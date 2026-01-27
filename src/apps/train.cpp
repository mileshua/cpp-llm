#include "adams.h"
#include "bpe.h"
#include "gpt.h"
#include "tensor.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <cctype>
#include <fstream>
#include <getopt.h>
#include <sstream>

int sample(Eigen::VectorXf logits, float temperature, int top_k) {
  logits /= temperature;

  std::vector<std::pair<float, int>> probs;
  probs.reserve(logits.size());
  for (int i = 0; i < logits.size(); ++i) {
    probs.push_back({logits(i), i});
  }

  std::sort(probs.begin(), probs.end(),
            [](const std::pair<float, int> &a, const std::pair<float, int> &b) {
              return a.first > b.first;
            });

  if (top_k > 0 && top_k < (int)probs.size()) {
    probs.resize(top_k);
  }
  float max_logit = probs[0].first;
  std::vector<float> p_vals;
  float sum_exp = 0.0f;

  for (auto &p : probs) {
    float ex = std::exp(p.first - max_logit);
    p_vals.push_back(ex);
    sum_exp += ex;
  }

  static std::mt19937 gen(std::random_device{}());
  std::uniform_real_distribution<float> dis(0.0f, sum_exp);
  float r = dis(gen);

  float cum_sum = 0.0f;
  for (size_t i = 0; i < p_vals.size(); ++i) {
    cum_sum += p_vals[i];
    if (r <= cum_sum) {
      return probs[i].second;
    }
  }
  return probs.back().second;
}

void clip_gradients(std::vector<std::shared_ptr<Tensor>> &params,
                    float max_norm) {
  float total_norm = 0.0f;
  for (auto &p : params) {
    total_norm += p->grad.squaredNorm();
  }
  total_norm = std::sqrt(total_norm);

  if (total_norm > max_norm) {
    float scale = max_norm / (total_norm + 1e-6f);
    for (auto &p : params) {
      p->grad *= scale;
    }
  }
}

std::string preprocess(const std::string &text) {
  std::string processed;
  for (char c : text) {
    if (ispunct(c)) {
      processed += " ";
      processed += c;
      processed += " ";
    } else {
      processed += c;
    }
  }
  return processed;
}

std::string load_text(const std::string &path) {
  std::ifstream file(path);
  if (!file.is_open()) {
    std::cerr << "Could not open file: " << path << std::endl;
    exit(1);
  }
  std::stringstream buffer;
  buffer << file.rdbuf();
  return preprocess(buffer.str());
}

// Word tokenizer
std::map<std::string, int> word_to_id;
std::map<int, std::string> id_to_word;
int vocab_size = 2000;
BPEModel bpe_model;

void build_vocab(const std::string &text, const std::string &bpe_path) {
  std::ifstream f(bpe_path);
  if (f.good()) {
    std::cout << "Loading BPE model from " << bpe_path << "..." << std::endl;
    bpe_model = load_bpe(bpe_path);
  } else {
    std::cout << "Training BPE model..." << std::endl;
    bpe_model = train_bpe(text, vocab_size);
    std::cout << "Saving BPE model to bpe_model.bin..." << std::endl;
    save_bpe(bpe_path, bpe_model);
  }

  std::vector<std::string> words = apply_bpe(text, bpe_model);

  int current_id = 0;
  word_to_id.clear();
  id_to_word.clear();

  for (const auto &word : words) {
    if (word_to_id.find(word) == word_to_id.end()) {
      word_to_id[word] = current_id;
      id_to_word[current_id] = word;
      current_id++;
    }
  }
  vocab_size = current_id;
}

std::vector<int> tokenize(const std::string &text) {
  std::vector<int> tokens;
  std::vector<std::string> words = apply_bpe(text, bpe_model);
  for (const auto &word : words) {
    if (word_to_id.count(word)) {
      tokens.push_back(word_to_id[word]);
    } else {
      continue;
    }
  }
  return tokens;
}

std::string detokenize(const std::vector<int> &tokens) {
  std::string text = "";
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (id_to_word.count(tokens[i])) {
      text += id_to_word[tokens[i]];
    }
    // if (i < tokens.size() - 1) {
    //   text += " ";
    // }
  }
  return text;
}

int main(int argc, char *argv[]) {
  Eigen::setNbThreads(std::thread::hardware_concurrency());
  int opt;
  std::string input_path, bpe_path, output_path;
  while ((opt = getopt(argc, argv, "i:b:o:")) != -1) {
    switch (opt) {
    case 'i':
      input_path = optarg;
      break;
    case 'b':
      bpe_path = optarg;
      break;
    case 'o':
      output_path = optarg;
      break;
    }
  }
  if (input_path.empty() || bpe_path.empty() || output_path.empty()) {
    std::cerr << "Usage: " << argv[0] << " -i <input_path> -b <bpe_path>"
              << " -o <output_path>" << std::endl;
    return 1;
  }
  std::string text = load_text(input_path);
  std::cout << "Data loaded, length: " << text.size() << std::endl; //

  build_vocab(text, bpe_path);
  std::vector<int> data = tokenize(text);
  std::cout << "Vocab size: " << vocab_size << std::endl;
  std::cout << "Total tokens: " << data.size() << std::endl;

  int n_steps = 75000;
  int batch_size = 32;
  int accumulation_steps = 4;
  int context_length = 256;
  int hidden_dim = 512;
  int n_heads = 8;
  int n_layers = 12;

  SimpleGPT model(vocab_size, hidden_dim, n_heads, n_layers);

  Adam optimizer(0.001f);

  std::cout << "Starting training..." << std::endl;

  float last_50_loss = 0;

  for (int step = 0; step < n_steps; ++step) {
    std::vector<std::vector<int>> inputs_batch;
    std::vector<std::vector<int>> targets_batch;

    for (int b = 0; b < batch_size; ++b) {
      int start_idx = rand() % (data.size() - context_length - 1);
      std::vector<int> x_seq(data.begin() + start_idx,
                             data.begin() + start_idx + context_length);
      std::vector<int> y_seq(data.begin() + start_idx + 1,
                             data.begin() + start_idx + context_length + 1);
      inputs_batch.push_back(x_seq);
      targets_batch.push_back(y_seq);
    }

    std::vector<int> flat_inputs;
    std::vector<int> flat_targets;
    for (int b = 0; b < batch_size; ++b) {
      flat_inputs.insert(flat_inputs.end(), inputs_batch[b].begin(),
                         inputs_batch[b].end());
      flat_targets.insert(flat_targets.end(), targets_batch[b].begin(),
                          targets_batch[b].end());
    }

    // Forward Pass
    auto logits = model.forward(flat_inputs, context_length);

/*    auto targets_tensor = std::make_shared<Tensor>();
    targets_tensor->data =
        Eigen::MatrixXf::Zero(flat_targets.size(), vocab_size);
    for (size_t i = 0; i < flat_targets.size(); ++i) {
      targets_tensor->data(i, flat_targets[i]) = 1.0f;
    }

    auto loss = softmax_crossentropy(logits, targets_tensor);
    */
    auto loss = sparse_softmax_crossentropy(logits, flat_targets);

    loss->backwards();

    last_50_loss += loss->data(0, 0);

    if ((step + 1) % accumulation_steps == 0) {
      int warmup_steps = 2000;
      float max_lr = 6e-4f;
      float min_lr = max_lr * 0.1f;

      if (step < warmup_steps) {
        optimizer.lr = max_lr * ((float)(step + 1) / warmup_steps);
      } else {
        float decay_ratio =
            (float)(step - warmup_steps) / (n_steps - warmup_steps);
        if (decay_ratio > 1.0f)
          decay_ratio = 1.0f;
        float coeff = 0.5f * (1.0f + std::cos(M_PI * decay_ratio));
        optimizer.lr = min_lr + coeff * (max_lr - min_lr);
      }

      auto params = model.parameters();

      for (auto &p : params) {
        p->grad /= (float)accumulation_steps;
      }

      clip_gradients(params, 1.0f);
      optimizer.step(params);
      clear_graph(loss);
    }

    if (step % 50 == 0) {
      // std::cout << "Step " << step << ", Loss: " << loss->data(0, 0)
      //           << ", LR: " << optimizer.lr << std::endl;
      std::cout << "Step " << step << ", Loss: " << last_50_loss / 50.0f
                << ", LR: " << optimizer.lr << std::endl;
      last_50_loss = 0;
    }
    if (step % 1000 == 0) {
      model.save("models/" + std::to_string(step) + "_" + output_path);
    }
  }

  std::cout << "Training finished." << std::endl;

  model.save("models/" + output_path);

  return 0;
}
