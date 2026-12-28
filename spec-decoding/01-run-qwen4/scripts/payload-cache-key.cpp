#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <string>

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  const auto path = std::filesystem::absolute(argv[1]);
  const auto size = std::filesystem::file_size(path);
  const uint64_t mtime =
      std::filesystem::last_write_time(path).time_since_epoch().count();
  const std::string key =
      path.string() + ":" + std::to_string(size) + ":" + std::to_string(mtime);
  std::cout << std::hash<std::string>{}(key) << '\n';
}
