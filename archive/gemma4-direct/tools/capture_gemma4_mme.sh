#!/usr/bin/env bash
# Capture Gemma 4 Direct MME descriptors with the GaudiInfer author's tool.
# Run while no other process owns the Gaudi device.
set -euo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd "$SRC/.." && pwd)"
OUT="${1:-$SRC/tools/mme_descs_gemma4}"
LOGS="${HABANA_LOGS:-/tmp/habana-gemma-capture}"
mkdir -p "$OUT" "$LOGS/mme_debug"
LOG_LEVEL_MME_STACK=0 HABANA_LOGS="$LOGS" "$ROOT/build/ink_direct_tool" capture "$OUT" gemma_d_
