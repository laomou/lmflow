# Release artifacts staging directory

Before building the Docker image, place the executable and its adjacent kernel plugin directory here:

- `dist/lmflow` — executable copied from a compatible Linux release archive.
- `dist/kernels/` — contents of the release archive's executable-adjacent `kernels/` directory (including the bundled C++ plugin).

Keep the exact source archive and checksum in deployment records. Do not commit release binaries or unreviewed plugins.
