#pragma once
#include "bpe.h"

#include <map>
#include <set>

std::vector<std::string> bpe_step(const std::vector<std::string> &words) {
    std::map<std::pair<std::string, std::string>, int> counts;
    for (int i = 0; i < words.size() - 1; ++i) {
        if (counts.find(std::make_pair(words[i], words[i + 1])) == counts.end()) {
            counts[std::make_pair(words[i], words[i + 1])] = 1;
        } else {
            counts[std::make_pair(words[i], words[i + 1])] += 1;
        }
    }
    auto max_it = std::max_element(counts.begin(), counts.end(),
        [](const auto& p1, const auto& p2) {
            return p1.second < p2.second;
        });
    std::vector<std::string> new_words;
    for (int i = 0; i < words.size() - 1; ++i) {
        if (words[i] == max_it->first.first && words[i + 1] == max_it->first.second) {
            new_words.push_back(max_it->first.first + max_it->first.second);
            ++i;
        } else {
            new_words.push_back(words[i]);
        }
    }
    new_words.push_back(words.back());
    return new_words;
}

std::vector<std::string> bpe(const std::string &text, int vocab_size) {
    std::vector<std::string> words;
    for (char c : text) {
        words.push_back(std::string(1, c));
    }
    while (std::set<std::string>(words.begin(), words.end()).size() > vocab_size) {
        words = bpe_step(words);
    }
    return words;
}