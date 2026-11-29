#!/usr/bin/env bash
set -euo pipefail

mkdir -p artifacts/modal
echo "Streaming Modal logs for vietnamese-receipt-qwen3-vl-2b-trt-l4 -> artifacts/modal/latest.log"
modal app logs vietnamese-receipt-qwen3-vl-2b-trt-l4 | tee artifacts/modal/latest.log

