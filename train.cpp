#include "adams.h"
#include "gpt.h"
#include "tensor.h"
#include <cstdlib> // For rand
#include <iostream>
#include <string>
#include <vector>

#include <cctype>  // Added for ispunct
#include <fstream> // Added
#include <sstream>

// Helper to separate punctuation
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
int vocab_size = 0;

void build_vocab(const std::string &text) {
  std::stringstream ss(text);
  std::string word;
  vocab_size = 0;
  word_to_id.clear();
  id_to_word.clear();

  while (ss >> word) {
    if (word_to_id.find(word) == word_to_id.end()) {
      word_to_id[word] = vocab_size;
      id_to_word[vocab_size] = word;
      vocab_size++;
    }
  }
}

std::vector<int> tokenize(const std::string &text) {
  std::vector<int> tokens;
  std::stringstream ss(text);
  std::string word;
  while (ss >> word) {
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
    if (i < tokens.size() - 1) {
      text += " ";
    }
  }
  return text;
}

int main() {
  std::string text = load_text("shakespeare.txt");
  std::cout << "Data loaded, length: " << text.size() << std::endl; //

  build_vocab(text);
  std::vector<int> data = tokenize(text);
  std::cout << "Vocab size: " << vocab_size << std::endl;
  std::cout << "Total tokens: " << data.size() << std::endl;

  int n_steps = 2000; 
  int batch_size = 4; 
  int context_length = 32; 
  int hidden_dim = 64; 
  int n_heads = 4;
  int n_layers = 4;

  SimpleGPT model(vocab_size, hidden_dim, n_heads, n_layers);

  Adam optimizer(0.01f); 

  std::cout << "Starting training..." << std::endl;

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

    // 5. Forward Pass
    auto logits = model.forward(flat_inputs); // (batch*context, vocab_size)

    // 6. Loss Calculation
    auto targets_tensor = std::make_shared<Tensor>();
    targets_tensor->data =
        Eigen::MatrixXf::Zero(flat_targets.size(), vocab_size);
    for (size_t i = 0; i < flat_targets.size(); ++i) {
      targets_tensor->data(i, flat_targets[i]) = 1.0f;
    }

    auto loss = softmax_crossentropy(logits, targets_tensor);

    // 7. Backward Pass
    loss->backwards();

    // 8. Update Weights
    auto params = model.parameters();
    optimizer.step(params);

    if (step % 100 == 0) {
      std::cout << "Step " << step << ", Loss: " << loss->data(0, 0)
                << std::endl;
    }
  }

  std::cout << "Training finished." << std::endl;

  // 9. Inference / Generation
  std::cout << "\nGenerating text..." << std::endl;
  std::string prompt = "The"; // Changed to something common in Shakespeare
  std::string processed_prompt = preprocess(prompt);
  std::vector<int> current_tokens = tokenize(processed_prompt);

  for (int i = 0; i < 20; ++i) { // Generate 20 tokens
    auto logits = model.forward(current_tokens);
    // Get logits for the last token
    Eigen::VectorXf last_token_logits =
        logits->data.row(logits->data.rows() - 1);

    // Greedy sampling: find index of max logit
    int predicted_token = 0;
    float max_val = last_token_logits(0);
    for (int j = 1; j < vocab_size; ++j) {
      if (last_token_logits(j) > max_val) {
        max_val = last_token_logits(j);
        predicted_token = j;
      }
    }

    current_tokens.push_back(predicted_token);
    // std::cout << detokenize({predicted_token}) << std::flush;
  }
  std::cout << std::endl;
  std::cout << "Full generated text: " << detokenize(current_tokens)
            << std::endl;
  return 0;
}
