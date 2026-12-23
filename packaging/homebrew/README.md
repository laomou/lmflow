# LMFlow Homebrew Tap Packaging

This directory documents how `lmflow-ai/homebrew-tap` formulas are generated from official LMFlow GitHub Releases.

## End-User Installation

```bash
# Core CLI + C/C++ SDK (macOS arm64, Linux x86_64, Linux aarch64)
brew install lmflow-ai/tap/lmflow

# Variant with FFmpeg 7.x media kernel plugins
brew install lmflow-ai/tap/lmflow-ffmpeg
```

CMake consumers can point directly at the Homebrew-installed SDK:

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH="$(brew --prefix lmflow)/libexec"
```

## Maintainer Formula Generation

From a release's `SHA256SUMS.txt`:

```bash
python3 scripts/generate_homebrew_formula.py \
  --version v0.9.0 \
  --checksums SHA256SUMS.txt \
  --out /path/to/homebrew-tap/Formula/lmflow.rb

python3 scripts/generate_homebrew_formula.py \
  --version v0.9.0 \
  --checksums SHA256SUMS.txt \
  --ffmpeg \
  --out /path/to/homebrew-tap/Formula/lmflow-ffmpeg.rb
```
