//===- qwen4-speculative.cpp - Replay generation with a toy Qwen4 model ---===//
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
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//

#include "buddy/runtime/llm/TextGeneration.h"
#include "buddy/runtime/models/ModelSession.h"

#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>

using namespace buddy::runtime;

namespace {

constexpr int kPromptTokens = 19;
constexpr int kDecodeSteps = 64;

class RecordedDrafter final : public Drafter {
public:
  explicit RecordedDrafter(const std::vector<int> &tokens) : tokens_(tokens) {}

  void reset() override { position_ = 0; }
  void prefill(buddy::Text<size_t, 2> &) override { reset(); }
  void accept(int rows) override { position_ += rows; }

  std::vector<int> draft(int, int n) override {
    const size_t first = std::min(position_ + 1, tokens_.size());
    const size_t end = std::min(first + n, tokens_.size());
    return {tokens_.begin() + first, tokens_.begin() + end};
  }

private:
  const std::vector<int> &tokens_;
  size_t position_ = 0;
};

std::vector<int> generate(LLMSession &session, const TextCodec &codec,
                          const std::string &vocab) {
  buddy::SamplerConfig config;
  config.temperature = 0.0f;
  buddy::Sampler sampler(config);
  std::vector<int> tokens;
  const auto result = runGeneration(
      "toy prompt", session, vocab, kPromptTokens + kDecodeSteps, {}, sampler,
      codec, true, [&](const GenerationChunk &chunk) {
        if (chunk.tokenId >= 0)
          tokens.push_back(chunk.tokenId);
        return true;
      });
  if (!result.hitTokenLimit || tokens.size() != kDecodeSteps + 1)
    throw std::runtime_error(
        "generation did not reach the requested token count");
  return tokens;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 6)
    throw std::invalid_argument(
        "usage: qwen4-speculative MODEL F32 INT4 NGRAM VOCAB");

  auto session = ModelSession::create({argv[1], {}});
  session->loadWeights({argv[2], argv[3], argv[4]});
  TextCodec codec;
  codec.maxTokenLen = session->contextLength();
  codec.tokenize = [&](buddy::Text<size_t, 2> &text, const std::string &) {
    static_cast<MemRef<size_t, 2> &>(text) = MemRef<size_t, 2>(
        std::vector<size_t>{1, static_cast<size_t>(codec.maxTokenLen)},
        size_t{0});
    for (int i = 0; i < kPromptTokens; ++i)
      text.getData()[i] = (41 + 61 * i) % session->vocabSize();
    text.setTokenCnt(kPromptTokens);
  };
  codec.detokenize = [](buddy::Text<size_t, 2> &text) {
    std::string result;
    for (size_t i = 0; i < text.getTokenCnt(); ++i)
      result.push_back('a' + text.getData()[i] % 26);
    return result;
  };

  const auto plain = generate(*session, codec, argv[5]);
  for (std::string_view mode : {"correct", "partly wrong", "wrong"}) {
    auto drafts = plain;
    std::mt19937 random(13);
    std::bernoulli_distribution corrupt(0.15);
    for (size_t i = 1; i < drafts.size(); ++i)
      if (mode == "wrong" || (mode == "partly wrong" && corrupt(random)))
        drafts[i] = (drafts[i] + 1) % session->vocabSize();
    RecordedDrafter drafter(drafts);
    SpeculativeSession spec(*session, drafter, 1.9);
    if (generate(spec, codec, argv[5]) != plain)
      throw std::runtime_error("different output with " + std::string(mode) +
                               " drafts");
    const auto &stats = spec.stats();
    if (stats.rounds == 0 ||
        stats.rounds + stats.accepted + stats.plain != kDecodeSteps)
      throw std::runtime_error(
          "verification did not account for each decode step");
    if (mode == "correct" && (stats.accepted == 0 || stats.plain != 0))
      throw std::runtime_error("correct drafts did not stay enabled");
    if (mode == "wrong" && (stats.rounds != 32 || stats.accepted != 0))
      throw std::runtime_error(
          "wrong drafts did not switch off after 32 rounds");
    std::cout << mode << " drafts identical (rounds=" << stats.rounds
              << ", accepted=" << stats.accepted << ", plain=" << stats.plain
              << ")\n";
  }
}
