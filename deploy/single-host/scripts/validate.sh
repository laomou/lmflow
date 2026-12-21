#!/bin/sh
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

require_text() {
    file=$1
    text=$2
    if ! grep -Fq "$text" "$file"; then
        echo "missing expected text in $file: $text" >&2
        exit 1
    fi
}

require_text "$HERE/Dockerfile" "FROM ubuntu:24.04"
require_text "$HERE/Dockerfile" "COPY --chown=0:0 dist/lmflow /usr/local/bin/lmflow"
require_text "$HERE/Dockerfile" "COPY --chown=0:0 dist/kernels/ /usr/local/bin/kernels/"
require_text "$HERE/Dockerfile" "STOPSIGNAL SIGINT"
require_text "$HERE/Dockerfile" "USER 10001:10001"
require_text "$HERE/Dockerfile" 'ENTRYPOINT ["/usr/local/bin/lmflow"]'
require_text "$HERE/systemd/lmflow.service" "KillSignal=SIGINT"
require_text "$HERE/systemd/lmflow.service" "TimeoutStopSec=30s"
require_text "$HERE/systemd/lmflow.service" "Restart=on-failure"
require_text "$HERE/systemd/lmflow.service" "RestartPreventExitStatus=2 130"
require_text "$HERE/systemd/lmflow.service" "ProtectSystem=strict"
require_text "$HERE/systemd/lmflow.service" "ReadOnlyPaths=/etc/lmflow"
require_text "$HERE/systemd/lmflow.service" "ReadWritePaths=/var/lib/lmflow"
require_text "$HERE/examples/graph.yaml" "kernel: FileSource"
require_text "$HERE/examples/graph.yaml" "kernel: FileSink"
test -d "$HERE/dist/kernels"
test -f "$HERE/.dockerignore"

sh -n "$HERE/scripts/validate.sh"

if [ -n "${LMFLOW_BIN:-}" ]; then
    "$LMFLOW_BIN" check-config "$HERE/examples/graph.yaml" --json >/dev/null
    SMOKE_DIR=$(mktemp -d "${TMPDIR:-/tmp}/lmflow-deploy-smoke.XXXXXX")
    trap 'rm -rf "$SMOKE_DIR"' EXIT
    cp "$HERE/examples/input.txt" "$SMOKE_DIR/input.txt"
    sed "s|/var/lib/lmflow|$SMOKE_DIR|g" "$HERE/examples/graph.yaml" > "$SMOKE_DIR/graph.yaml"
    "$LMFLOW_BIN" run "$SMOKE_DIR/graph.yaml" --json >/dev/null
    cmp -s "$HERE/examples/input.txt" "$SMOKE_DIR/output.txt"
    echo "single-host deployment reference: static + CLI smoke checks passed"
else
    echo "single-host deployment reference: static checks passed"
fi
