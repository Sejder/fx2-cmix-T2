#!/usr/bin/env bash
set -euo pipefail
out="${1:-dev/cmix_dev}"
defs="-DSEED=923 -DUPDATE_LIMIT=3000 -DCMIX_DEV ${EXTRA_DEFS:-}"
rm -rf pgo_data && mkdir -p pgo_data
make CFLAGS_DEFINES="$defs" prof_gen -j > /dev/null
./cmix -c ./prof_input/input ./prof_comp > /dev/null 2>&1
rm -f ./prof_comp
llvm-profdata-17 merge -output=pgo_data/default.profdata ./pgo_data/*.profraw
make CFLAGS_DEFINES="$defs" prof_use -j > /dev/null
mkdir -p "$(dirname "$out")"
mv cmix "$out"
echo "built $out"
