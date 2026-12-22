# Single-host deployment reference

This directory contains reference packaging for running an LMFlow CLI graph on one Linux host. It is an operations example, not a new LMFlow daemon or a Core feature.

## Scope and assumptions

- Use a released Linux CLI archive built for a compatible glibc baseline. Official Linux release archives are built on Ubuntu 24.04 (`glibc >= 2.38`, required by `liblmflow_cpp_plugin.so`), so the reference Dockerfile uses `ubuntu:24.04`; switch the base image only if you build the CLI and plugins against an older glibc.
- The CLI executable and its adjacent `kernels/` directory are a unit. The CLI loads bundled C++ kernels from that directory and optional native plugins from `LMFLOW_KERNEL_PATH`.
- Keep graph configuration and plugin directories read-only to the service. Give the process write access only to its state/output directory.
- Native plugins execute with the host process's privileges. Apply the trust and provenance guidance in [docs/kernel-plugins.md](../../docs/kernel-plugins.md) before mounting plugins.
- The sample graph is intentionally finite: it copies line-oriented I64 records. A long-running service must use a graph whose source remains active (typically a trusted streaming plugin) or an embedding host that owns graph input/lifecycle. A finite graph exits with status 0 and is not restarted by `Restart=on-failure`.

## 1. Prepare a released CLI distribution

Download the Linux release archive from [LMFlow Releases](https://github.com/lmflow-ai/lmflow/releases). Extract it and copy the executable and its adjacent kernel directory into `dist/`:

```sh
mkdir -p dist/kernels
# Adjust these source paths to the layout in the release archive.
install -m 0755 /path/to/release/bin/lmflow dist/lmflow
cp -a /path/to/release/bin/kernels/. dist/kernels/
```

Do not copy plugins from untrusted or user-writable locations. Keep the exact release archive, checksum, source tag, and plugin provenance with your deployment records.

## 2. Validate the reference files

From this directory:

```sh
sh scripts/validate.sh
```

If a compatible CLI is installed locally, set `LMFLOW_BIN=/absolute/path/to/lmflow` to additionally run `check-config` and an isolated temporary `lmflow run` smoke test against the sample graph. The script performs deterministic static checks by default; it does not claim to execute Docker or systemd.

## 3. Docker

Build the runtime image after preparing `dist/`:

```sh
docker build -t lmflow-single-host:local .
```

Prepare host directories and sample data:

```sh
sudo install -d -m 0755 /etc/lmflow
sudo install -d -m 0750 /var/lib/lmflow
sudo install -d -m 0755 /opt/lmflow/plugins
sudo install -m 0644 examples/graph.yaml /etc/lmflow/graph.yaml
sudo install -m 0644 examples/input.txt /var/lib/lmflow/input.txt
sudo chown -R 10001:10001 /var/lib/lmflow
```

Run the finite smoke-test graph:

```sh
docker run --name lmflow-smoke \
  --init --restart=no --stop-timeout 30 \
  --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  --cap-drop=ALL --security-opt=no-new-privileges:true \
  --user 10001:10001 \
  --mount type=bind,src=/etc/lmflow,dst=/etc/lmflow,readonly \
  --mount type=bind,src=/var/lib/lmflow,dst=/var/lib/lmflow \
  lmflow-single-host:local
```

For a persistent deployment, replace the sample graph with a long-running graph. With external plugins, use a command like this (omit the plugin mount and environment variable when they are not required):

```sh
docker run -d --name lmflow-service \
  --init --restart unless-stopped --stop-timeout 30 \
  --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  --cap-drop=ALL --security-opt=no-new-privileges:true \
  --user 10001:10001 \
  --mount type=bind,src=/etc/lmflow,dst=/etc/lmflow,readonly \
  --mount type=bind,src=/var/lib/lmflow,dst=/var/lib/lmflow \
  --mount type=bind,src=/opt/lmflow/plugins,dst=/opt/lmflow/plugins,readonly \
  --env LMFLOW_KERNEL_PATH=/opt/lmflow/plugins \
  lmflow-single-host:local
```

Ensure mounted state/output directories are writable by UID/GID 10001, and keep the plugin directory administrator-owned and non-writable by the workload. Docker's stop timeout is a hard upper bound: if the graph does not finish cleanup in time, the container runtime may force-kill it.

The image sets `STOPSIGNAL SIGINT` to match the CLI's installed Ctrl-C handler. The handler requests graph cancellation; the CLI waits for graph completion and runs shutdown cleanup before returning. Note that the current CLI handles `SIGINT` (not `SIGTERM`), so orchestrators or scripts that send `SIGTERM` directly will terminate the process immediately without invoking `cancel()` / `shutdown()`. Do not assume cancellation can interrupt a kernel callback that never returns.

## 4. systemd

Install the executable and its adjacent `kernels/` directory under `/usr/local/bin`, create a dedicated account and state/config directories, and install the unit:

```sh
sudo useradd --system --home-dir /var/lib/lmflow --shell /usr/sbin/nologin lmflow
sudo install -d -o root -g lmflow -m 0750 /etc/lmflow
sudo install -d -o lmflow -g lmflow -m 0750 /var/lib/lmflow
sudo install -d -o root -g root -m 0755 /opt/lmflow/plugins
sudo install -m 0755 dist/lmflow /usr/local/bin/lmflow
sudo install -d -o root -g root -m 0755 /usr/local/bin/kernels
sudo cp -a dist/kernels/. /usr/local/bin/kernels/
sudo rm -f /usr/local/bin/kernels/.gitkeep
sudo chown -R root:root /usr/local/bin/kernels
sudo install -m 0640 -o root -g lmflow examples/graph.yaml /etc/lmflow/graph.yaml
sudo install -m 0640 -o root -g lmflow examples/input.txt /var/lib/lmflow/input.txt
sudo install -m 0644 systemd/lmflow.service /etc/systemd/system/lmflow.service
```

If external plugins are required, install reviewed plugin files under `/opt/lmflow/plugins`, keep that directory administrator-owned and non-writable by the service account, then create `/etc/lmflow/lmflow.env`:

```sh
LMFLOW_KERNEL_PATH=/opt/lmflow/plugins
```

Enable and inspect the service:

```sh
sudo systemctl daemon-reload
sudo systemctl enable --now lmflow.service
sudo systemctl status lmflow.service
sudo journalctl -u lmflow.service -f
```

Stop and restart it:

```sh
sudo systemctl stop lmflow.service
sudo systemctl start lmflow.service
sudo systemctl restart lmflow.service
```

For a container running a persistent graph, use `docker stop lmflow-service`, `docker start lmflow-service`, and `docker restart lmflow-service` to exercise the same lifecycle operations. Use `docker logs -f lmflow-service` to follow stdout/stderr.

The unit uses `KillSignal=SIGINT` and a bounded `TimeoutStopSec=30s`. A normal stop requests cancellation and lets the CLI run its graph shutdown path. If that grace period expires, systemd may send SIGKILL; no cleanup guarantee is possible after forced termination. Increase the timeout only after measuring the graph's real shutdown behavior.

## 5. Exit status, logs, diagnostics, and health

The CLI documents these exit codes:

| Code | Meaning | Operational interpretation |
|---:|---|---|
| 0 | Success | The graph completed normally; a finite graph may exit immediately. |
| 1 | Configuration or runtime failure | Inspect stderr/journal and graph/plugin configuration. |
| 2 | Usage error | Fix the command or service configuration. |
| 130 | Interrupted | The CLI observed cancellation / Ctrl-C. |

The CLI writes engine and kernel logs to stderr. With `--json`, the result summary is written to stdout; systemd captures both streams in journald. Docker captures both streams through its logging driver. Avoid sending secrets in task parameters because command lines and service definitions may be visible to operators.

For a canary or diagnostic run, add `--trace /var/lib/lmflow/trace.json --diag-dot /var/lib/lmflow/diag.dot`. Trace storage is bounded by the CLI default when `trace_capacity` is unset; diagnostic DOT enables full timing statistics when no stats level is configured. These are diagnostic aids, not recommended defaults for every steady-state workload.

**Liveness is not readiness.** A running systemd unit or container process indicates only that the process exists. `lmflow check-config graph.yaml --json` is a static preflight: it checks graph configuration but does not prove that a live source, external service, device, or graph is ready. The current CLI does not expose a live HTTP health/readiness endpoint. Do not configure `lmflow run` as a health check: it starts another graph execution rather than probing the existing one.

For an embedding host, expose health/readiness at the host layer using its own lifecycle and diagnostics. Keep that contract aligned with [issue #559](https://github.com/lmflow-ai/lmflow/issues/559); metrics export remains tracked separately by [issue #553](https://github.com/lmflow-ai/lmflow/issues/553).

## 6. Operational checklist

- Pin the release archive and runtime base image (prefer an image digest for production).
- Verify plugin provenance and keep plugin/config directories non-writable by the workload.
- Mount only required state paths as writable; keep the root filesystem read-only where possible.
- Test graceful stop with the actual graph and plugin set before selecting a timeout.
- Confirm restart behavior for success, runtime failure, usage error, and interruption.
- Collect stdout/stderr centrally; export trace/DOT during canaries or incident investigation.
- Treat process liveness and graph readiness as separate signals.
