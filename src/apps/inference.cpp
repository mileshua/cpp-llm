#include "bpe.h"
#include "gpt.h"
#include "tensor.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <getopt.h>
#include <iostream>
#include <random>
#include <sstream>
#include <thread>
#include <vector>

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

std::map<std::string, int> word_to_id;
std::map<int, std::string> id_to_word;
int vocab_size = 2000;
BPEModel bpe_model;

void build_vocab(const std::string &text, const std::string &model_path) {
  std::ifstream f(model_path);
  if (f.good()) {
    std::cout << "Loading BPE model from " << model_path << "..." << std::endl;
    bpe_model = load_bpe(model_path);
  } else {
    std::cerr << "BPE model not found! Run training first." << std::endl;
    exit(1);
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
  }
  return text;
}

int main(int argc, char *argv[]) {
  Eigen::setNbThreads(std::thread::hardware_concurrency());

  int opt;
  std::string bpe_path, model_path, prompt, input_path;
  while ((opt = getopt(argc, argv, "b:m:p:i:")) != -1) {
    switch (opt) {
    case 'b':
      bpe_path = optarg;
      break;
    case 'm':
      model_path = optarg;
      break;
    case 'p':
      prompt = optarg;
      break;
    case 'i':
      input_path = optarg;
      break;
    }
  }
  std::cout << "Loading" << std::endl;
  std::string text = load_text(input_path);
  build_vocab(text, bpe_path);
  std::cout << "Vocab built. Size: " << vocab_size << std::endl;

  int hidden_dim = 512;
  int n_heads = 8;
  int n_layers = 12;

  SimpleGPT model(vocab_size, hidden_dim, n_heads, n_layers);
  model.load(model_path);

  std::cout << "\nGenerating text..." << std::endl;
  std::string processed_prompt = preprocess(prompt);
  std::vector<int> current_tokens = tokenize(processed_prompt);

  std::cout << prompt << std::flush;
  for (int i = 0; i < 50; ++i) {
    auto logits = model.forward(current_tokens, current_tokens.size());
    Eigen::VectorXf last_token_logits =
        logits->data.row(logits->data.rows() - 1);

    float temperature = 0.7f;
    int top_k = 20;
    int predicted_token = sample(last_token_logits, temperature, top_k);

    current_tokens.push_back(predicted_token);
    std::cout << detokenize({predicted_token}) << std::flush;
  }
  std::cout << std::endl;

  return 0;
}
