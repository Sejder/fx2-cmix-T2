#!/usr/bin/env bash
# Build comp9 from this source tree.
#
#   ./build_comp9.sh [outdir]          (default: ./out)
#
# Steps: portable PGO release build -> CM packer (tools/cm_v11) -> tail values ->
# header -> comp9 = packed binary + dictionary code + article order + weights + header.
# The toolchain is pinned by devenv (devenv.nix / devenv.lock): clang 17.0.6,
# binutils 2.46, gcc 16.2 for the packer stub, and the gcc 13.3 static C++ runtime.
# With that toolchain the result is byte-identical to the submitted comp9
# (md5 c43265c83768bb569bf0362aebaf6a7f). See BUILD.md.
set -euo pipefail
top=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "${1:-$top/out}"); mkdir -p "$out"

# 1. release binary (PGO + LTO, linked against the glibc 2.31 sysroot)
bash "$top/portable/build_portable.sh" "$out/cmix_rel"

# 2. pack it
cp "$out/cmix_rel" "$top/tools/cm_v11/rel.in"
(cd "$top" && devenv shell -- bash -c "bash tools/cm_v11/build.sh rel.in '$out/cmix_cm'")
rm -f "$top/tools/cm_v11/rel.in"

# 3. tail values: the decompressor inside archive9 is the packed binary cut
#    before the compression-only segment (see tools/tailsplit/README)
cut=$(readelf -lW "$out/cmix_rel" | awk '$1=="LOAD"{o=$2} END{print o}')
CUT=$((cut)) "$top/tools/cm_v11/pack" c "$out/cmix_rel" "$out/cut.cm" 2> "$out/cutpos.txt"
cutpos=$(awk '/CUTPOS/{print $2}' "$out/cutpos.txt")
read -r trunc noff nnew < <(python3 "$top/tools/tailsplit/tailinfo.py" "$out/cmix_rel" "$out/cmix_cm" "$top/tools/cm_v11/payload.cm" "$cutpos")

# 4. data parts and header
dict=$top/tools/dict2/english_main.dc3
order=$top/tools/order2/data/order_v6min.oc
weights=$top/models/mb5_v5.tfw5
(cd "$out" && ./cmix_rel -h "$(stat -c%s "$dict")" "$(stat -c%s "$order")" 0 "$(stat -c%s "$weights")" "$trunc" "$noff" "$nnew")

# 5. assemble
cat "$out/cmix_cm" "$dict" "$order" "$weights" "$out/header.dat" > "$out/comp9"
chmod +x "$out/comp9"
ls -l "$out/comp9"; md5sum "$out/comp9"
