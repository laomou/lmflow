# LMFlow Homebrew Tap Packaging

This directory documents how Homebrew formulas are generated from official LMFlow GitHub Releases.

> **Status:** The hosted `lmflow-ai/homebrew-tap` repository is not yet published. Until it goes live, generate a local formula with `scripts/generate_homebrew_formula.py` below (or install via `curl -fsSL https://lmflow-ai.github.io/lmflow/install.sh | sh`).

## Local Formula Installation

```bash
# Generate from a release's SHA256SUMS.txt, then install locally:
brew install --formula ./Formula/lmflow.rb
# Or with FFmpeg 7.x media kernel plugins:
brew install --formula ./Formula/lmflow-ffmpeg.rb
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
