#!/usr/bin/env bash
# Foreground OpenAI-compatible server for local coding clients.
set -euo pipefail

root=$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")
engine="$root/build/strix-qwen4"
weights="$HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL"
port=${QWEN4_PORT:-8080}
model=qwen4-35b-a3b

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: qwen4  (optional environment variable QWEN4_PORT, default 8080)"
    echo "Starts a local HIGGS server in the foreground. Press Ctrl+C to stop."
    exit 0
fi
if (( $# )) || [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
    echo "Use qwen4 with no arguments and a QWEN4_PORT between 1 and 65535." >&2
    exit 2
fi
if [[ ! -x $engine ]]; then
    printf 'Missing executable: %s\nBuild the project in %s first.\n' "$engine" "$root" >&2
    exit 1
fi
for shard in "$weights"-0000{1,2}-of-00002.gguf; do
    if [[ ! -r $shard || ! -s $shard ]]; then
        printf 'Cannot read model shard: %s\n' "$shard" >&2
        exit 1
    fi
done
if command -v ss >/dev/null && [[ -n $(ss -H -ltn "sport = :$port") ]]; then
    printf 'Port %s is busy. Stop the other server or set QWEN4_PORT and update the client URL.\n' "$port" >&2
    exit 1
fi

printf 'Loading %s with HIGGS. Wait for "Listening" before connecting.\n' "$model"
printf 'Local API: http://127.0.0.1:%s/v1   •   Ctrl+C to stop\n' "$port"
exec "$engine" -m "$weights-00001-of-00002.gguf" \
    --ctx 262144 --batch 2048 --cache-ram-gb 12 \
    --mtp auto --draft-vocab 32768 --warm-embeddings --higgs-w4 \
    --host 127.0.0.1 --model-id "$model" --serve "$port"
