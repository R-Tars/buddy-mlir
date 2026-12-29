//===- Qwen4ReplayDrafter.h - Recorded Qwen4 draft tokens ---------------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//===----------------------------------------------------------------------===//

#ifndef BUDDY_QWEN4_REPLAY_DRAFTER_H
#define BUDDY_QWEN4_REPLAY_DRAFTER_H

#include "buddy/runtime/llm/SpeculativeSession.h"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>

namespace buddy::runtime {

/// Replays recorded output token IDs for testing the verification runtime.
class ReplayDrafter final : public Drafter {
public:
  explicit ReplayDrafter(int vocabSize) {
    const char *path = std::getenv("BUDDY_QWEN4_DRAFT_IDS");
    if (!path || !*path)
      throw std::runtime_error("Qwen4 has no draft model yet. Set "
                               "BUDDY_QWEN4_DRAFT_IDS to a replay file.");
    std::ifstream file(path);
    if (!file)
      throw std::runtime_error(std::string("Cannot read draft IDs: ") + path);
    for (std::string field; file >> field;) {
      const char *end = field.data() + field.size();
      int id;
      const auto parsed = std::from_chars(field.data(), end, id);
      if (parsed.ec != std::errc{} || parsed.ptr != end || id < 0 ||
          id >= vocabSize)
        throw std::runtime_error(std::string("Invalid draft ID in ") + path);
      ids_.push_back(id);
    }
    if (!file.eof() || ids_.empty())
      throw std::runtime_error(std::string("Cannot load draft IDs: ") + path);
  }

  void reset() override { position_ = 0; }
  void prefill(Text<size_t, 2> &) override { reset(); }
  void accept(int rows) override { position_ += rows; }

  std::vector<int> draft(int, int n) override {
    if (position_ >= ids_.size() || ids_.size() - position_ <= 1)
      return {};
    const size_t first = position_ + 1;
    const size_t count = std::min(static_cast<size_t>(n), ids_.size() - first);
    return {ids_.begin() + first, ids_.begin() + first + count};
  }

private:
  std::vector<int> ids_;
  size_t position_ = 0;
};

} // namespace buddy::runtime

#endif
