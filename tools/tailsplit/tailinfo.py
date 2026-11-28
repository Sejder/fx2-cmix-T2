#!/usr/bin/env python3
# tailinfo.py <raw release ELF> <packed binary> <payload.cm> <cutpos>
# Prints "trunc_len n_off n_new" for `cmix -h ... trunc_len n_off n_new`:
#   n_new = file offset of the .tailcode PT_LOAD (the last one) in the raw ELF,
#   n_off = offset of the payload (u32 decoded length + coded stream) in the packed binary,
#   trunc_len = n_off + 4 + cutpos + 8 (cutpos = coded bytes before n_new, from `CUT=n_new pack c`;
#               +8 covers the decoder's look-ahead).
import struct, sys
raw = open(sys.argv[1], "rb").read(); packed = open(sys.argv[2], "rb").read()
pay = open(sys.argv[3], "rb").read(); cut = int(sys.argv[4])
phoff = struct.unpack_from("<Q", raw, 32)[0]; phentsize, phnum = struct.unpack_from("<HH", raw, 54)
loads = []
for i in range(phnum):
    o = phoff + i * phentsize
    if struct.unpack_from("<I", raw, o)[0] == 1:  # PT_LOAD
        loads.append(struct.unpack_from("<QQ", raw, o + 8))  # p_offset, p_vaddr
n_new = max(loads)[0]
assert n_new + 0 < len(raw) and raw[n_new - 64:n_new] == b"\0" * 64, "tail must follow zero padding"
n_off = packed.find(pay)
assert n_off > 0 and packed.find(pay, n_off + 1) < 0 and n_off + len(pay) == len(packed)
assert struct.unpack_from("<I", pay, 0)[0] == len(raw)
print(n_off + 4 + cut + 8, n_off, n_new)
