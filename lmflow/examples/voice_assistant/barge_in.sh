#!/usr/bin/env bash
# Trigger zero-downtime live barge-in against a running `lmflow run --ui-control` graph.
#
# Auto-discovers active nodes via GET /api/snapshot and bumps `cancel_generation`
# on `tts` (when present) and `speaker` (flushing hardware audio buffers immediately).
# Works across all 3 Voice Assistant tiers: quickstart, offline-tts, and full.
#
# Usage:
#   ./lmflow/examples/voice_assistant/barge_in.sh [http://127.0.0.1:8080] [gen]
set -euo pipefail

UI_URL="${1:-http://127.0.0.1:8080}"
UI_URL="${UI_URL%/}"
GEN="${2:-}"
TOKEN="${LMFLOW_UI_CONTROL_TOKEN:-}"

AUTH_ARGS=()
if [[ -n "$TOKEN" ]]; then
  AUTH_ARGS+=(-H "Authorization: Bearer $TOKEN")
fi

NODES_CSV=$(curl -fsS "${AUTH_ARGS[@]}" "$UI_URL/api/snapshot" \
  | python3 -c "import json,sys; s=json.load(sys.stdin); names=[n.get('name','') for n in s.get('nodes',[])]; targets=[x for x in ('tts','speaker') if x in names]; print(','.join(targets))")

if [[ -z "$NODES_CSV" ]]; then
  echo "[barge-in] error: neither tts nor speaker node found in $UI_URL/api/snapshot" >&2
  exit 1
fi

IFS=',' read -r -a TARGET_NODES <<< "$NODES_CSV"

if [[ -z "$GEN" ]]; then
  FIRST_NODE="${TARGET_NODES[0]}"
  CURRENT=$(curl -fsS "${AUTH_ARGS[@]}" "$UI_URL/api/nodes/${FIRST_NODE}/options" \
    | python3 -c "import json,sys; d=json.load(sys.stdin); opts=d.get('options') or {}; print(int(opts.get('cancel_generation',0)))" 2>/dev/null || echo 0)
  GEN=$((CURRENT + 1))
fi

echo "[barge-in] bumping cancel_generation -> $GEN on [${NODES_CSV}] ($UI_URL)"
for NODE in "${TARGET_NODES[@]}"; do
  curl -fsS -X POST "${AUTH_ARGS[@]}" \
    -H "Content-Type: application/json" \
    -d "{\"options\":{\"cancel_generation\":$GEN},\"mode\":\"merge\",\"wait_ms\":500}" \
    "$UI_URL/api/nodes/${NODE}/options" >/dev/null
done

echo "[barge-in] dispatched (cancel_generation=$GEN)."
