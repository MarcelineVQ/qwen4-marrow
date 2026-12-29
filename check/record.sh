#!/bin/sh
# Records what the card does while a build writes in a saved conversation (see `check/replay.py`), after a run to warm up: record.sh BUILD_DIR OUT MODEL REPLAY_FOLDER [FIRST LAST]
# Makes OUT.sqlite, ~400 MB, for `check/programs.py`. Needs `nsys`, takes ~2 minutes, and leaves the card empty.
set -eu
b=$1 out=$2 model=$3 folder=$4 first=${5:-11} last=${6:-13}
set -- "$b/qwen4-marrow" "$model" "$b/kernels.fatbin" --replay "$folder" speed "$first" "$last"
"$@" 2>&1 > /dev/null | grep -a '^all:'
nsys profile -t cuda --export sqlite -f true -o "$out" "$@" > "$out.out" 2> "$out.err"
rm -f "$out.nsys-rep"
grep -a '^all:' "$out.err"
