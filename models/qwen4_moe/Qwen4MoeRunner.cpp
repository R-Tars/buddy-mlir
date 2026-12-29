//===- Qwen4MoeRunner.cpp - Qwen4-MoE text inference loop -----------------===//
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
//
//===----------------------------------------------------------------------===//
//
// Implements Qwen4MoeRunner::run() for the text decoder of a Qwen4-MoE model
// (Qwen/Qwen4-35B-A3B, text-only prompts): weight loading, the Qwen4
// tokenizer and chat scaffold, perplexity and single-shot generation.
//
// The reasoning effort of the chat scaffold (Text::tokenizeQwen4) is that of
// the environment variable BUDDY_QWEN4_REASONING: off (the default: the
// answer without a reasoning block), low, high or xhigh.
//
//===----------------------------------------------------------------------===//

#include "buddy/runtime/models/Qwen4MoeRunner.h"
#include "buddy/LLM/TextContainer.h"
#include "buddy/runtime/core/ModelManifest.h"
#include "buddy/runtime/llm/Perplexity.h"
#include "buddy/runtime/llm/TextGeneration.h"
#include "buddy/runtime/models/ModelSession.h"

#ifdef BUDDY_QWEN4_MOE_VERIFY_ROWS
#include "Qwen4ReplayDrafter.h"
#endif

#include "buddy/Core/Container.h"

using buddy::Text;

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

namespace buddy {
namespace runtime {

namespace {
static constexpr int kEndOfText = 248044; // <|endoftext|>
static constexpr int kImEnd = 248046;     // <|im_end|>

std::string reasoningEffort() {
  const char *env = std::getenv("BUDDY_QWEN4_REASONING");
  return env && *env ? std::string(env) : std::string("off");
}

#ifdef BUDDY_QWEN4_MOE_MTP
constexpr int kMtpAcceptanceWindow = 64;

std::vector<std::string> mtpManifestPaths(ModelManifest &manifest) {
  std::vector<std::string> paths(2);
  for (const auto &constant : manifest.constants) {
    int index = constant.name == "mtp_f32"  ? 0
                : constant.name == "mtp_q4" ? 1
                                            : -1;
    if (index < 0)
      continue;
    if (constant.storage != rhal::rax::ConstantStorage_External ||
        constant.path.empty() || !paths[index].empty())
      throw std::runtime_error("Invalid Qwen4 MTP constant: " + constant.name);
    paths[index] = constant.path;
    auto &weights = manifest.weightPaths;
    auto found = std::find(weights.begin(), weights.end(), constant.path);
    if (found == weights.end())
      throw std::runtime_error(
          "Qwen4 MTP constant has no external weight path");
    weights.erase(found);
  }
  return paths;
}

std::vector<std::string> mtpWeightPaths(std::vector<std::string> paths) {
  if (!paths[0].empty() && !paths[1].empty())
    return paths;
  if (!paths[0].empty() || !paths[1].empty())
    throw std::runtime_error("Qwen4 manifest must specify both MTP constants");
  const char *directory = std::getenv("BUDDY_QWEN4_MTP_DIR");
  if (!directory || !*directory)
    throw std::runtime_error("Qwen4 MTP weights are absent from the manifest. "
                             "Set BUDDY_QWEN4_MTP_DIR.");
  const std::filesystem::path dir(directory);
  return {(dir / "mtp-w4g32-f32.data").string(),
          (dir / "mtp-w4g32-q4.data").string()};
}

double mtpMinTokensPerRound() {
  const char *value = std::getenv("BUDDY_QWEN4_MIN_TOKENS_PER_ROUND");
  if (!value)
    return 1.6;
  char *end = nullptr;
  const double threshold = std::strtod(value, &end);
  if (end == value || *end || !std::isfinite(threshold) || threshold < 0)
    throw std::invalid_argument(
        "BUDDY_QWEN4_MIN_TOKENS_PER_ROUND must be a finite nonnegative number");
  return threshold;
}
#endif
} // namespace

void Qwen4MoeRunner::run(const RunConfig &cfgIn) {
  RunConfig cfg = cfgIn;
  const bool suppress = cfg.suppressStats || cfg.streamJsonl;
  if (!suppress)
    std::cerr << "\033[33;1mQwen4-MoE Inference (buddy-cli / "
                 "BuddyRuntime)\033[0m\n";

  // tokenizeQwen4 wraps the prompt in the Qwen4 chat scaffold itself (and
  // encodes no special tokens in the text): a chat template's output would
  // be wrapped twice.
  if (cfg.interactive || !cfg.chatTemplatePath.empty())
    throw std::runtime_error("Qwen4 accepts a single prompt with its built-in "
                             "chat scaffold (no --chat-template or "
                             "--interactive)");
  const std::vector<long long> stopTokenIds = {kImEnd, kEndOfText};

  if (cfg.raxPath.empty())
    throw std::runtime_error("Qwen4-MoE needs a .rax model (--model).");
#ifndef BUDDY_QWEN4_MOE_VERIFY_ROWS
  if (cfg.draftTokens != 0)
    throw std::runtime_error(
        "Qwen4-MoE --draft-tokens needs a runner built with verify_rows.");
#endif
  printLog("Manifest: " + cfg.raxPath, suppress);
  ModelManifest manifest;
  std::unique_ptr<ModelSession> session;
  if (cfg.modelSoPath.empty()) {
    session = ModelSession::createFromRax(cfg.raxPath, manifest);
  } else {
    manifest = ModelManifest::loadFromRax(cfg.raxPath);
    std::filesystem::path modelPath(cfg.modelSoPath);
    if (modelPath.is_relative())
      modelPath =
          std::filesystem::absolute(cfg.raxPath).parent_path() / modelPath;
    session =
        ModelSession::create({modelPath.string(), manifest.dependentSoPaths});
  }
  const std::string vocabPath =
      manifest.vocabPath.empty()
          ? (std::filesystem::path(manifest.soPath).parent_path() / "vocab.txt")
                .string()
          : manifest.vocabPath;
  printLog("  .so     = " + session->loadedSoPath(), suppress);
  for (const auto &wp : manifest.weightPaths)
    printLog("  weights = " + wp, suppress);
  printLog("  vocab   = " + vocabPath, suppress);

  LLMSession *generationSession = session.get();
#ifdef BUDDY_QWEN4_MOE_VERIFY_ROWS
  std::unique_ptr<Drafter> drafter;
  std::optional<SpeculativeSession> speculative;
#ifdef BUDDY_QWEN4_MOE_MTP
  auto mtpPaths = mtpManifestPaths(manifest);
  const char *draftLog = nullptr;
  MtpDrafter *mtpDrafter = nullptr;
#endif
  if (cfg.draftTokens != 0) {
    if (cfg.draftTokens != session->maxDrafts())
      throw std::runtime_error("Qwen4-MoE --draft-tokens must be 0 or " +
                               std::to_string(session->maxDrafts()) + ".");
#ifdef BUDDY_QWEN4_MOE_MTP
    if (const char *replay = std::getenv("BUDDY_QWEN4_DRAFT_IDS");
        replay && *replay) {
      drafter = std::make_unique<ReplayDrafter>(session->vocabSize());
    } else {
      session->loadDraftWeights(mtpWeightPaths(std::move(mtpPaths)));
      draftLog = std::getenv("BUDDY_QWEN4_DRAFT_LOG");
      auto mtp = std::make_unique<MtpDrafter>(*session, draftLog && *draftLog);
      mtpDrafter = mtp.get();
      drafter = std::move(mtp);
    }
    // K3 measured 176.1 ms per round and 97.6 ms per plain decode step,
    // breaking even at about 1.80 tokens per round. The 1.6 threshold over
    // 64 rounds keeps short low-acceptance stretches from disabling MTP.
    generationSession = &speculative.emplace(
        *session, *drafter, mtpMinTokensPerRound(), kMtpAcceptanceWindow);
#else
    drafter = std::make_unique<ReplayDrafter>(session->vocabSize());
    // On K3 a verification round costs about 183 ms and a plain decode step
    // costs 95.9 ms. Disable speculation below 1.9 tokens per round.
    generationSession = &speculative.emplace(*session, *drafter, 1.9);
#endif
  }
#endif

  generationSession->loadWeights(manifest.weightPaths);
  printLog("Weights loaded.", suppress);

  if (!cfg.perplexityIdsPath.empty()) {
    if (cfg.perplexityContext > BUDDY_QWEN4_MOE_MAX_TOKEN_LEN)
      throw std::runtime_error(
          "--ppl-context " + std::to_string(cfg.perplexityContext) +
          " exceeds the context (" +
          std::to_string(BUDDY_QWEN4_MOE_MAX_TOKEN_LEN) + " tokens)");
    PerplexityOptions opts;
    opts.context = cfg.perplexityContext;
    opts.maxChunks = cfg.perplexityChunks;
    opts.quiet = suppress;
    runPerplexity(*generationSession, readTokenIds(cfg.perplexityIdsPath),
                  opts);
    return;
  }

  const std::string effort = reasoningEffort();
  printLog("Context: " + std::to_string(BUDDY_QWEN4_MOE_MAX_TOKEN_LEN) +
               " tokens, reasoning effort " + effort,
           suppress);

  // Qwen4 byte-level BPE with the chat scaffold.
  TextCodec codec;
  codec.tokenize = [effort](Text<size_t, 2> &t, const std::string &vocab) {
    t.tokenizeQwen4(vocab, BUDDY_QWEN4_MOE_MAX_TOKEN_LEN, effort);
  };
  codec.detokenize = [](Text<size_t, 2> &t) { return t.revertQwen4(); };
  codec.maxTokenLen = BUDDY_QWEN4_MOE_MAX_TOKEN_LEN;

  buddy::Sampler sampler(cfg.samplerConfig);

  GenerationResult result =
      runGeneration(cfg.prompt, *generationSession, vocabPath, cfg.maxNewTokens,
                    stopTokenIds, sampler, codec, suppress, cfg.streamJsonl);
#ifdef BUDDY_QWEN4_MOE_MTP
  if (std::getenv("BUDDY_QWEN4_TIMING"))
    std::fprintf(stderr, "[Qwen4] generation prefill_ms=%.3f decode_ms=%.3f\n",
                 result.prefillSecs * 1000.0, result.decodeSecs * 1000.0);
  if (mtpDrafter && draftLog && *draftLog)
    mtpDrafter->writeDraftLog(draftLog, speculative->stats().accepted);
#endif
  if (!suppress)
    printStats(result, /*verbose=*/true);
#ifdef BUDDY_QWEN4_MOE_VERIFY_ROWS
  if (speculative && (!suppress || std::getenv("BUDDY_QWEN4_TIMING"))) {
    const auto &stats = speculative->stats();
    const double tokensPerRound =
        stats.rounds ? 1.0 + static_cast<double>(stats.accepted) / stats.rounds
                     : 0;
    const double decodeRate =
        result.decodeSecs > 0 ? result.generatedTokens / result.decodeSecs : 0;
    std::fprintf(stderr,
                 "[Qwen4] speculation rounds=%ld drafts=%ld accepted=%ld "
                 "tokens_per_round=%.3f plain=%ld decode_tok_s=%.3f\n",
                 stats.rounds, stats.drafts, stats.accepted, tokensPerRound,
                 stats.plain, decodeRate);
#ifdef BUDDY_QWEN4_MOE_MTP
    if (mtpDrafter && stats.disableRound)
      std::fprintf(
          stderr, "[Qwen4] MTP disabled round=%ld window=%d window_tokens=%d\n",
          stats.disableRound, kMtpAcceptanceWindow, stats.disableWindowTokens);
#endif
  }
#endif
}

} // namespace runtime
} // namespace buddy
