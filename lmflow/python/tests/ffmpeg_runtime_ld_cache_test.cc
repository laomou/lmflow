#include "lmflow/cpp/plugins/ffmpeg_runtime_ld_cache.h"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: ffmpeg_runtime_ld_cache_test "
                 "<find|missing> <name> <cache>\n";
    return 64;
  }
  const std::string mode = argv[1];
  if (mode != "find" && mode != "missing") {
    std::cerr << "unknown mode: " << mode << '\n';
    return 64;
  }

  std::string path;
  const bool found = lmflow::ffmpeg_runtime::detail::FindLibraryInLoaderCache(
      argv[2], argv[3], &path);
  if (mode == "missing") {
    if (found) {
      std::cerr << "unexpected cache entry for " << argv[2] << ": " << path
                << '\n';
      return 1;
    }
    return 0;
  }

  if (!found) {
    std::cerr << "cache entry not found: " << argv[2] << " in " << argv[3]
              << '\n';
    return 2;
  }
  std::cout << path << '\n';
  return 0;
}
