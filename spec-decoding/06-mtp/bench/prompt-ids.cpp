//===- prompt-ids.cpp - Print a Qwen4 prompt's K3 token IDs
//----------------===//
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

#include "buddy/LLM/TextContainer.h"

#include <iostream>
#include <iterator>
#include <string>

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "Usage: prompt-ids VOCAB < PROMPT\n";
    return 2;
  }
  const std::string prompt((std::istreambuf_iterator<char>(std::cin)),
                           std::istreambuf_iterator<char>());
  buddy::Text<size_t, 2> text(prompt);
  text.tokenizeQwen4(argv[1], 2048, "off");
  for (size_t i = 0; i < text.getTokenCnt(); ++i)
    std::cout << text.getData()[i] << '\n';
}
