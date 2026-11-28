#!/usr/bin/env bash
# Fetch the Ubuntu 20.04 (focal) glibc 2.31 link sysroot: libc.so.6, ld-linux,
# crt*.o, libc_nonshared.a from the official .debs (no root, no container).
# Usage: fetch_sysroot.sh <dir>
set -euo pipefail
d=$(realpath -m "$1"); mkdir -p "$d"; cd "$d"
V=2.31-0ubuntu9.18
U=http://archive.ubuntu.com/ubuntu/pool/main/g/glibc
declare -A SHA=(
  [libc6]=1b2281aac4935dfea1f89dfc19e445fdbb45303202af60679ccb8bf035f081a0
  [libc6-dev]=11029900f2315b93ce487792ae1bf15f0927e5e50880c091e6a440b14d4e164a
)
for p in libc6 libc6-dev; do
  f=${p}_${V}_amd64.deb
  [ -f "$f" ] || curl -fsSLo "$f" "$U/$f"
  echo "${SHA[$p]}  $f" | sha256sum -c --quiet
  rm -rf "x_$p" && mkdir "x_$p" && (cd "x_$p" && ar x "../$f" && tar xf data.tar.*)
done
mkdir -p lib
cp -L x_libc6/lib/x86_64-linux-gnu/{libc.so.6,ld-linux-x86-64.so.2} lib/
cp x_libc6-dev/usr/lib/x86_64-linux-gnu/{Scrt1.o,crt1.o,crti.o,crtn.o,libc_nonshared.a} lib/
rm -rf x_libc6 x_libc6-dev
ls -l lib
