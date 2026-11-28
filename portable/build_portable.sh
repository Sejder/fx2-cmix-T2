#!/usr/bin/env bash
# Portable release: same clang-17 objects + PGO as build_rel.sh, final link
# against the Ubuntu 20.04 glibc 2.31 sysroot (portable/fetch_sysroot.sh),
# libstdc++/libgcc static (exceptions/unwinder stubbed, GLIBC_COMPAT_SHIMS),
# dynamic only against libc.so.6 via /lib64/ld-linux-x86-64.so.2.
# Runs on any x86-64-v3 Linux with glibc >= 2.31 (Ubuntu 20.04 and later).
# Usage: build_portable.sh <out> [defs] [make vars...]
#   SYSROOT=<dir> (default <tree>/.sysroot-focal, fetched if missing)
#   GCC13=<gcc 13.3.0 prefix> (static libstdc++/libgcc; default: the devenv's nix store path)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); wt=$(dirname "$here")
out=$(realpath -m "$1"); shift
defs=${1:--DSEED=923 -DUPDATE_LIMIT=3000 -DCMIX_COMBO -DCMIX_TTA_HEAD_DEFAULT=1 -DNO_LSTM -DORDER_AS_RANKS -DORDER_GRAPH_CODE -DCMIX_CM2X0=2 -DFX2_V34_ONLY -DFX2_TFW5_ONLY -DFX2_SLIM -DCMIX_NO_ANALYSIS -DCMIX_TERSE -DCMIX_TAILSPLIT -DCMIX_DICT_CODE -DNDEBUG}; shift || true
S=${SYSROOT:-$wt/.sysroot-focal}/lib
[ -f "$S/libc.so.6" ] || "$here/fetch_sysroot.sh" "$(dirname "$S")"
G13=${GCC13:-/nix/store/hx59pzhi1x2mfm1yjyg8rf3c9swa4nph-gcc-13.3.0}
GC=$G13/lib/gcc/x86_64-unknown-linux-gnu/13.3.0
L=$G13/lib64
PIE=${PIE:-0}
if [ "$PIE" = 1 ]; then CRT1=Scrt1.o; CB=crtbeginS.o; CE=crtendS.o; PF=-pie; else CRT1=crt1.o; CB=crtbegin.o; CE=crtend.o; PF=-no-pie; fi
LF="$PF -Wl,-T,$here/tail.ld -nostdlib -Wl,--dynamic-linker=/lib64/ld-linux-x86-64.so.2 -Wl,--hash-style=gnu -Wl,--build-id=none -Wl,-z,norelro -Wl,-z,noseparate-code -Wl,--as-needed $S/$CRT1 $S/crti.o $GC/$CB${MAPFILE:+ -Wl,-Map=$MAPFILE}"
LIBS="-Wl,--start-group $L/libstdc++.a $GC/libgcc.a $S/libc.so.6 $S/libc_nonshared.a -Wl,--end-group $S/ld-linux-x86-64.so.2 $GC/$CE $S/crtn.o"
CF="-fno-asynchronous-unwind-tables -fno-unwind-tables"; CF2=$CF; [ "$PIE" = 1 ] || CF2="$CF -fno-pie"
exec 8>/tmp/hbuild.lock; flock 8
cd "$wt" && devenv shell -- bash -c "cd '$wt' && rm -rf pgo_data && mkdir -p pgo_data && make CFLAGS_DEFINES='$defs' EXTRA_CFLAGS='$CF' TF_LOAD_OPT=-Oz $* prof_gen -j4 >/dev/null && ./cmix -c ./prof_input/input ./prof_comp >/dev/null 2>&1; rm -f ./prof_comp; llvm-profdata-17 merge -output=pgo_data/default.profdata ./pgo_data/*.profraw && NIX_LDFLAGS= NIX_DONT_SET_RPATH_x86_64_unknown_linux_gnu=1 make CFLAGS_DEFINES='$defs' EXTRA_CFLAGS='$CF2' TF_LOAD_OPT=-Oz $* SHIM_DEFS=-DGLIBC_COMPAT_SHIMS EXTRA_LFLAGS='$LF' EXTRA_LIBS='$LIBS' prof_use -j4 >/dev/null && objcopy -R .eh_frame -R .eh_frame_hdr -R .gcc_except_table -R .comment -R .note.gnu.property -R .note.ABI-tag cmix '$out' && ls -l '$out'"
