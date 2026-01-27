#include "bpe.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <vector>

std::pair<std::string, std::string>
find_best_pair(const std::vector<std::string> &words) {
  std::map<std::pair<std::string, std::string>, int> counts;
  for (size_t i = 0; i < words.size() - 1; ++i) {
    counts[{words[i], words[i + 1]}]++;
  }

  std::pair<std::string, std::string> best_pair;
  int max_count = -1;

  for (const auto &entry : counts) {
    if (entry.second > max_count) {
      max_count = entry.second;
      best_pair = entry.first;
    }
  }

  return best_pair;
}

std::vector<std::string>
merge_vocab(const std::vector<std::string> &words,
            const std::pair<std::string, std::string> &pair) {
  std::vector<std::string> new_words;
  new_words.reserve(words.size());

  for (size_t i = 0; i < words.size(); ++i) {
    if (i < words.size() - 1 && words[i] == pair.first &&
        words[i + 1] == pair.second) {
      new_words.push_back(pair.first + pair.second);
      i++; // Skip next word
    } else {
      new_words.push_back(words[i]);
    }
  }
  return new_words;
}

BPEModel train_bpe(const std::string &text, int vocab_size) {
  BPEModel model;
  std::vector<std::string> words;
  for (char c : text) {
    words.push_back(std::string(1, c));
  }

  std::set<std::string> vocab(words.begin(), words.end());

  std::cout << "Initial vocab size: " << vocab.size() << std::endl;

  while (vocab.size() < vocab_size) {
    if (words.size() <= 1)
      break;

    auto best_pair = find_best_pair(words);
    if (best_pair.first.empty())
      break;

    model.merges.push_back(best_pair);
    words = merge_vocab(words, best_pair);

    vocab.clear();
    for (const auto &w : words)
      vocab.insert(w);

    if (vocab.size() % 50 == 0) {
      std::cout << "Current vocab size: " << vocab.size() << std::endl;
    }
  }

  return model;
}

std::vector<std::string> apply_bpe(const std::string &text,
                                   const BPEModel &model) {
  std::vector<std::string> words;
  for (char c : text) {
    words.push_back(std::string(1, c));
  }

  for (const auto &pair : model.merges) {
    words = merge_vocab(words, pair);
  }

  return words;
}

void save_bpe(const std::string &filename, const BPEModel &model) {
  std::ofstream out(filename);
  if (!out) {
    std::cerr << "Failed to save BPE model to " << filename << std::endl;
    return;
  }
  out << model.merges.size() << "\n";
  for (const auto &p : model.merges) {
    out << p.first.size() << " " << p.first << " " << p.second.size() << " "
        << p.second << "\n";
  }
}

BPEModel load_bpe(const std::string &filename) {
  BPEModel model;
  std::ifstream in(filename);
  if (!in) {
    std::cerr << "Failed to load BPE model from " << filename << std::endl;
    return model;
  }
  size_t count;
  in >> count;
  std::string dummy;
  std::getline(in, dummy); // skip newline after count

  model.merges.resize(count);
  for (size_t i = 0; i < count; ++i) {
    size_t len1, len2;
    in >> len1;
    in.get(); // skip space
    std::string s1(len1, ' ');
    in.read(&s1[0], len1);
    in.get(); // skip space
    in >> len2;
    in.get(); // skip space
    std::string s2(len2, ' ');
    in.read(&s2[0], len2);
    in.get(); // skip newline/trailing space

    model.merges[i] = {s1, s2};
  }
  return model;
}
