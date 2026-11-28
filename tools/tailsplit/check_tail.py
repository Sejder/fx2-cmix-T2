#!/usr/bin/env python3
# check_tail.py <unstripped release ELF>  (needs llvm-objdump, llvm-readelf on PATH)
# Lists every function OUTSIDE .tailcode that references an address inside it
# (call/jmp/lea/mov), and every pointer into .tailcode stored in the kept data
# sections. Decompression must never reach .tailcode, so the only allowed
# referrer is main() (its -e/-c branches); everything else is printed as an error.
import re, struct, subprocess, sys
elf = sys.argv[1]
allowed = set(sys.argv[2:]) or {"main"}
# compiler-generated __invoke thunks of capture-less lambdas defined inside a
# tail function: their address is only taken there, so only tail code calls them
allowed_prefix = ("_ZZZ16OrderDecodeGraph",)
sh = subprocess.run(["llvm-readelf", "-SW", elf], capture_output=True, text=True).stdout
secs = {}
for m in re.finditer(r"\]\s+(\S+)\s+\S+\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)", sh):
    secs[m.group(1)] = (int(m.group(2), 16), int(m.group(3), 16), int(m.group(4), 16))
t0, _, tsz = secs[".tailcode"]
t1 = t0 + tsz
print(f".tailcode [{t0:#x}, {t1:#x}) {tsz} B")
dis = subprocess.run(["llvm-objdump", "-d", "--no-show-raw-insn", elf], capture_output=True, text=True).stdout
bad = {}
func = None
in_tail = False
for line in dis.splitlines():
    m = re.match(r"^([0-9a-f]+) <(.*)>:$", line)
    if m:
        a = int(m.group(1), 16); func = m.group(2); in_tail = t0 <= a < t1
        continue
    if in_tail or func is None:
        continue
    for h in re.findall(r"\b(?:0x)?([0-9a-f]{6,})\b", line.split("\t", 2)[-1] if "\t" in line else line):
        v = int(h, 16)
        if t0 <= v < t1:
            bad.setdefault(func, []).append(line.strip())
# data sections: 8-byte pointers into .tailcode
data = open(elf, "rb").read()
for name in (".rodata", ".data", ".data.rel.ro", ".init_array", ".fini_array", ".got", ".got.plt"):
    if name not in secs: continue
    addr, off, size = secs[name]
    for i in range(0, size - 7, 8):
        v = struct.unpack_from("<Q", data, off + i)[0]
        if t0 <= v < t1:
            bad.setdefault(f"DATA {name}+{i:#x}", []).append(f"{v:#x}")
errors = 0
for f, refs in sorted(bad.items()):
    ok = any(f == a or f.startswith(a + "(") or f.startswith(a + ".") for a in allowed) or f.startswith(allowed_prefix)
    print(("ok   " if ok else "ERROR ") + f + f": {len(refs)} refs  e.g. {refs[0][:100]}")
    errors += not ok
print("TAIL_CHECK_OK" if not errors else f"TAIL_CHECK_FAILED ({errors})")
sys.exit(1 if errors else 0)
