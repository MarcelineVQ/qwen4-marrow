#!/bin/sh
# Whether texts of all small sizes give the same words with and without guesses: each size takes other programs. usage: check/sizes.sh MODEL TOKENS
# TOKENS is a file with numbers of tokens, with commas between them. The card must be free.
cd "$(dirname "$0")/.."; bad=0
for n in 1 2 5 8 9 12 17 26 32 33 40 130; do
    ids=$(tr ',' '\n' < "$2" | head -$n | paste -sd,)
    with=$(build/qwen4-marrow "$1" build/kernels.fatbin "$ids" 24 2>&1 | grep -v ' ms'); without=$(build/qwen4-marrow "$1" build/kernels.fatbin "$ids" 24- 2>&1 | grep -v ' ms')
    if [ -n "$with" ] && [ "$with" = "$without" ]; then echo "ok  $n"; else echo "BAD $n: $(echo "$with" | tail -1 | cut -c1-80)"; bad=1; fi
done
exit $bad
