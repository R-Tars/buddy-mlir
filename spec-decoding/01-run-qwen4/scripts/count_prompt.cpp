#include "buddy/LLM/TextContainer.h"
#include <cstdint>
#include <iostream>
#include <iterator>
#include <string>

int main(int argc, char *argv[]) {
  if (argc != 2) {
    std::cerr << "Usage: count_prompt vocab.txt < prompt.txt\n";
    return 2;
  }
  const std::string prompt{std::istreambuf_iterator<char>(std::cin),
                           std::istreambuf_iterator<char>()};
  buddy::Text<std::int64_t, 2> tokens(prompt);
  tokens.tokenizeQwen4(argv[1], 2048, "off");
  std::cout << tokens.getTokenCnt() << '\n';
}
