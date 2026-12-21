FROM ubuntu:24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 lmflow \
    && useradd --system --uid 10001 --gid 10001 --home-dir /var/lib/lmflow --no-create-home --shell /usr/sbin/nologin lmflow \
    && install -d -o 10001 -g 10001 -m 0750 /var/lib/lmflow

COPY --chown=0:0 dist/lmflow /usr/local/bin/lmflow
COPY --chown=0:0 dist/kernels/ /usr/local/bin/kernels/

RUN chmod 0755 /usr/local/bin/lmflow /usr/local/bin/kernels \
    && rm -f /usr/local/bin/kernels/.gitkeep \
    && find /usr/local/bin/kernels -type f -exec chmod 0644 {} +

USER 10001:10001
WORKDIR /var/lib/lmflow

# Align container stop with the CLI's installed Ctrl-C cancellation handler.
STOPSIGNAL SIGINT

ENTRYPOINT ["/usr/local/bin/lmflow"]
CMD ["run", "/etc/lmflow/graph.yaml", "--json"]
