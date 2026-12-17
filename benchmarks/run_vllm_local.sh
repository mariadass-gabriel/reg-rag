#!/bin/sh
# Start one local server, run one benchmark command against it, stop that server.
# Usage: run_vllm_local.sh mlx_lm|vllm latency|agent [label]
set -eu
cd "$(dirname "$0")/.."
server=$1
command=$2
label=${3:-$server}
model=mlx-community/Qwen2.5-1.5B-Instruct-4bit
cache_bytes=1073741824
log=${TMPDIR:-/tmp}/regrag_${server}.log
export HF_HUB_OFFLINE=1
case $server in
    mlx_lm)
        port=8083
        version="mlx-lm 0.32.2, mlx 0.32.4"
        .venv/bin/python -m mlx_lm.server --model "$model" --port $port \
            --prompt-cache-bytes $cache_bytes > "$log" 2>&1 &
        ;;
    vllm)
        port=8082
        version="vllm 0.35.0+cpu, vllm-metal 0.35.0, mlx 0.32.5"
        .venv-vllm/bin/vllm serve "$model" --host 127.0.0.1 --port $port --max-model-len 8192 \
            --seed 42 --kv-cache-memory-bytes $cache_bytes > "$log" 2>&1 &
        ;;
    *)
        echo "unknown server: $server" >&2
        exit 1
        ;;
esac
pid=$!
trap 'kill $pid 2>/dev/null || true; wait $pid 2>/dev/null || true' EXIT
curl -sf -o /dev/null --retry 100 --retry-delay 3 --retry-all-errors \
    "http://127.0.0.1:$port/v1/models"
.venv/bin/python benchmarks/vllm_local.py "$command" --label "$label" \
    --base-url "http://127.0.0.1:$port/v1" --model "$model" --server-version "$version"
