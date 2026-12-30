#!/bin/sh
# Everything about very long conversations, one after another, with its own server and its own folder for conversations: far.sh TEXTS TALKS MODEL. Leaves the card empty.
# Needs the card for itself, about 15 minutes, and 1.6 MB of markdown in TEXTS. Writes the most memory that the card had in use to TALKS/most.
set -eu
cd "$(dirname "$0")/.."
texts=$1 talks=$2 model=$3 url=http://127.0.0.1:8117
! curl -s -m 5 "$url/slots" > /dev/null || { echo "port 8117 is taken: another test is not done yet"; exit 1; }
mkdir -p "$talks"
[ -n "${SKIP_BLOCKS:-}" ] || check/blocks.sh
build/qwen4-marrow --serve models.toml build/kernels.fatbin 8117 1800 "$talks" 2> "$talks/server.log" & server=$!
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > "$talks/memory" & watch=$!
trap 'curl -s -m 80 "$url/models/unload?wait=1" -d {} > /dev/null || true; kill $server $watch; sort -n "$talks/memory" | tail -1 > "$talks/most"; echo "most memory: $(cat "$talks/most") MiB"' EXIT
sleep 3
# Facts at 3, 50 and 93% of the text, then 300 words.
for tokens in ${LENGTHS:-300000 400000}; do echo "== $tokens"; python3 -P check/long.py "$texts" $tokens $url "$model" || echo "MISSED at $tokens"; done
