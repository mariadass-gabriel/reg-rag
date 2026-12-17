#!/bin/sh
# Measure one local server directly and through LiteLLM, alternating, with the same processes.
# Usage: run_gateway.sh mlx_lm|vllm
set -eu
cd "$(dirname "$0")/.."
server=$1
model=mlx-community/Qwen2.5-1.5B-Instruct-4bit
cache_bytes=1073741824
logs=${TMPDIR:-/tmp}
case $server in
    mlx_lm) port=8083 alias=local-mlx ;;
    vllm) port=8082 alias=local-vllm ;;
    *)
        echo "unknown server: $server" >&2
        exit 1
        ;;
esac

bench() {
    command=$1
    shift
    HF_HUB_OFFLINE=1 .venv/bin/python benchmarks/vllm_local.py "$command" "$@"
}

# Second stage, started by deploy/with_litellm.py with the single-use key in the environment.
if [ "${2:-}" = rounds ]; then
    for round in 1 2; do
        echo "== $server round $round direct"
        (unset REGRAG_LLM_API_KEY LITELLM_MASTER_KEY
            bench latency --label "${server}_direct" --base-url "http://127.0.0.1:$port/v1" \
                --model "$model")
        echo "== $server round $round gateway"
        bench latency --label "${server}_gateway" --base-url http://127.0.0.1:4000/v1 \
            --model $alias --server-version "litellm 1.106.2"
    done
    echo "== $server agent through the gateway"
    bench agent --label "${server}_gateway" --base-url http://127.0.0.1:4000/v1 --model $alias
    exit 0
fi

export HF_HUB_OFFLINE=1
if [ "$server" = mlx_lm ]; then
    .venv/bin/python -m mlx_lm.server --model "$model" --port $port \
        --prompt-cache-bytes $cache_bytes > "$logs/regrag_$server.log" 2>&1 &
else
    .venv-vllm/bin/vllm serve "$model" --host 127.0.0.1 --port $port --max-model-len 8192 \
        --seed 42 --kv-cache-memory-bytes $cache_bytes > "$logs/regrag_$server.log" 2>&1 &
fi
server_pid=$!
trap 'kill $server_pid 2>/dev/null || true; wait $server_pid 2>/dev/null || true' EXIT
curl -sf -o /dev/null --retry 100 --retry-delay 3 --retry-all-errors \
    "http://127.0.0.1:$port/v1/models"
.venv/bin/python deploy/with_litellm.py \
    --checks "results/vllm_local_gateway_checks_$server.json" \
    --scan "$logs/regrag_$server.log" "results/vllm_local_${server}_gateway.json" \
    "results/vllm_local_${server}_direct.json" -- sh benchmarks/run_gateway.sh "$server" rounds
