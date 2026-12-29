#!/bin/sh
# Whether the same text gives the same words and scores each time, with guesses. usage: check/repeat.sh MODEL TOKENS [TIMES]
# TOKENS is a file with numbers of tokens, with commas between them; best a text whose answer repeats parts of it. The card must be free.
cd "$(dirname "$0")/.." || exit 1; first=
for i in $(seq "${3:-4}"); do
    now=$("${QWEN:-build/qwen4-marrow}" "$1" build/kernels.fatbin "$(cat "$2")" 300+ 2>/dev/null | sha256sum | cut -c1-16)
    [ -n "$first" ] || first=$now
    if [ "$now" = e3b0c44298fc1c14 ]; then echo "BAD $i: no answer"; exit 1; elif [ "$now" = "$first" ]; then echo "ok  $i $now"; else echo "BAD $i $now"; exit 1; fi
done
