# LMFlow Homebrew Tap Packaging

This directory documents how Homebrew formulas are generated from official LMFlow GitHub Releases.

Official tap repository: [`lmflow-ai/homebrew-tap`](https://github.com/lmflow-ai/homebrew-tap).

## Installation

```bash
brew tap lmflow-ai/tap
brew install lmflow
# Or with FFmpeg media kernel plugins (mutually exclusive with lmflow):
brew install lmflow-ffmpeg
```

CMake consumers can point directly at the Homebrew-installed SDK:

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH="$(brew --prefix lmflow)/libexec"
```

## Maintainer Formula Generation

From a release's `SHA256SUMS.txt`:

```bash
python3 scripts/generate_homebrew_formula.py \
  --version v0.10.0 \
  --checksums SHA256SUMS.txt \
  --out /path/to/homebrew-tap/Formula/lmflow.rb

python3 scripts/generate_homebrew_formula.py \
  --version v0.10.0 \
  --checksums SHA256SUMS.txt \
  --ffmpeg \
  --out /path/to/homebrew-tap/Formula/lmflow-ffmpeg.rb
```
