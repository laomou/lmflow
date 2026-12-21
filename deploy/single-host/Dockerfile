FROM debian:bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 lmflow \
    && useradd --system --uid 10001 --gid 10001 --home-dir /var/lib/lmflow --no-create-home --shell /usr/sbin/nologin lmflow \
    && install -d -o 10001 -g 10001 /var/lib/lmflow /tmp

COPY --chown=10001:10001 dist/lmflow /usr/local/bin/lmflow
COPY --chown=10001:10001 dist/kernels/ /usr/local/bin/kernels/

RUN chmod 0755 /usr/local/bin/lmflow

USER 10001:10001
WORKDIR /var/lib/lmflow

# Align container stop with the CLI's installed Ctrl-C cancellation handler.
STOPSIGNAL SIGINT

ENTRYPOINT ["/usr/local/bin/lmflow"]
CMD ["run", "/etc/lmflow/graph.yaml", "--json"]
