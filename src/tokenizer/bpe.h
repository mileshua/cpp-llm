#pragma once
#include <map>
#include <string>
#include <vector>

struct BPEModel {
  std::vector<std::pair<std::string, std::string>> merges;
};

BPEModel train_bpe(const std::string &text, int vocab_size);
std::vector<std::string> apply_bpe(const std::string &text,
                                   const BPEModel &model);
void save_bpe(const std::string &filename, const BPEModel &model);
BPEModel load_bpe(const std::string &filename);
