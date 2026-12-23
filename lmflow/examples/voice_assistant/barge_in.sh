#!/usr/bin/env bash
# Trigger zero-downtime live barge-in against a running `lmflow run --ui-control` graph.
#
# Atomically bumps `cancel_generation` on both `tts` (cancelling mid-clause synthesis
# via continue_streaming live options delivery) and `speaker` (flushing hardware audio
# buffers immediately).
#
# Usage:
#   ./lmflow/examples/voice_assistant/barge_in.sh [http://127.0.0.1:8080] [gen]
set -euo pipefail

UI_URL="${1:-http://127.0.0.1:8080}"
GEN="${2:-}"
TOKEN="${LMFLOW_UI_CONTROL_TOKEN:-}"

AUTH_ARGS=()
if [[ -n "$TOKEN" ]]; then
  AUTH_ARGS+=(-H "Authorization: Bearer $TOKEN")
fi

if [[ -z "$GEN" ]]; then
  CURRENT=$(curl -fsS "${AUTH_ARGS[@]}" "$UI_URL/api/nodes/tts/options" \
    | python3 -c "import json,sys; d=json.load(sys.stdin); opts=json.loads(d.get('json','{}')); print(int(opts.get('cancel_generation',0)))" 2>/dev/null || echo 0)
  GEN=$((CURRENT + 1))
fi

echo "[barge-in] bumping cancel_generation -> $GEN on tts and speaker ($UI_URL)"
curl -fsS -X POST "${AUTH_ARGS[@]}" \
  -H "Content-Type: application/json" \
  -d "{\"options\":{\"cancel_generation\":$GEN},\"mode\":\"merge\"}" \
  "$UI_URL/api/nodes/tts/options" >/dev/null

curl -fsS -X POST "${AUTH_ARGS[@]}" \
  -H "Content-Type: application/json" \
  -d "{\"options\":{\"cancel_generation\":$GEN},\"mode\":\"merge\"}" \
  "$UI_URL/api/nodes/speaker/options" >/dev/null

echo "[barge-in] dispatched (cancel_generation=$GEN)."
