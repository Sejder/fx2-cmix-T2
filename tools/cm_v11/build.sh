#!/usr/bin/env bash
# build.sh <input binary> <output packed binary>  (CM packer v11 = v10 CM + order-1 compressed stub)
set -e; cd "$(dirname "$0")"
DEFS="-DTB=21 -DWI=1536 -DAR=6 -DSH2=14"
CF="-Oz -fno-pie -no-pie -static -nostdlib -fno-builtin -fno-asynchronous-unwind-tables -fno-stack-protector -fcf-protection=none -ffunction-sections -fdata-sections -Wl,--gc-sections -Wl,--build-id=none -Wl,-z,norelro -Wl,-z,noseparate-code -Wl,-N"
gcc -O2 $DEFS -o pack pack.c && ./pack c "$1" payload.cm
B=0x20000000
# stage 2, flat at B, entry first
gcc $DEFS $CF -Wl,-Ttext=$B -Wl,-e,s2main -o s2.elf stage2.c 2>&1 | grep -v RWX || true
objcopy -O binary -R .note.gnu.property -R .comment s2.elf s2.bin
END=$(nm s2.elf | awk '$3=="_end"{print $1}'); ENT=$(nm s2.elf | awk '$3=="s2main"{print $1}')
MEM=$(( (0x$END - B + 4095) / 4096 * 4096 )); OFF=$(( 0x$ENT - B )); LEN=$(stat -c%s s2.bin)
gcc -O2 -o s1pack s1pack.c && ./s1pack s2.bin s2.cm > /dev/null
sed -e "s/S2CM/s2.cm/" -e "s/PAYLOAD/payload.cm/" stage1.c > stage1_b.c
gcc $CF -DS2BASE=$B -DS2MEM=$MEM -DS2ENTRY=$OFF -DS2LEN=$LEN -o "${2}.raw" stage1_b.c 2>&1 | grep -v RWX || true
objcopy -R .comment -R .note.gnu.property "${2}.raw"
python3 -c '
import struct, sys, os
data = bytearray(open(sys.argv[1], "rb").read())
e_phoff = struct.unpack_from("<Q", data, 32)[0]
e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
max_end = e_phoff + e_phentsize * e_phnum
for i in range(e_phnum):
    off = e_phoff + i * e_phentsize
    p_offset = struct.unpack_from("<Q", data, off + 8)[0]
    p_filesz = struct.unpack_from("<Q", data, off + 32)[0]
    max_end = max(max_end, p_offset + p_filesz)
out = bytearray(data[:max_end])
struct.pack_into("<Q", out, 40, 0)
struct.pack_into("<HHH", out, 58, 0, 0, 0)
open(sys.argv[2], "wb").write(out)
os.chmod(sys.argv[2], 0o755)
' "${2}.raw" "$2"
rm -f "${2}.raw"
echo "stage2 $LEN B (mem $MEM, entry +$OFF) -> s2.cm $(stat -c%s s2.cm) B"
./pack d payload.cm rt.out && cmp rt.out "$1" && echo "roundtrip OK; payload $(stat -c %s payload.cm) packed $(stat -c %s "$2")"
