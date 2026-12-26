"""Print the stack frame of each function whose name matches a pattern in a MSVC /FA listing."""
import re, sys
name, pat = None, re.compile(sys.argv[2])
regs, frame, found = 0, 0, 0
for line in open(sys.argv[1], errors="replace"):
    m = re.match(r"\|?([^\s|]+)\|?\s+PROC", line)
    if m:
        name, regs, frame, big = m[1], 0, 0, 0
        continue
    if name is None:
        continue
    if re.search(r"\bENDP\b", line):
        if pat.search(name):
            print(f"{frame:>9} {name[:110]}"); found += 1
        name = None
        continue
    c = line.split(";")[0]
    if m := re.search(r"\bmov\s+[xw]15,\s*#(0x[0-9A-Fa-f]+|\d+)", c): big = int(m[1], 0)
    if m := re.search(r"\bmovk\s+[xw]15,\s*#(0x[0-9A-Fa-f]+|\d+),\s*lsl\s*#(?:0x10|16)", c): big += int(m[1], 0) << 16
    if m := re.search(r"\bmov\s+eax,\s*(\d+)", c): big = int(m[1])
    if re.search(r"\bsub\s+sp,\s*sp,\s*x15", c): frame += big * 16
    elif re.search(r"\bsub\s+rsp,\s*rax", c): frame += big
    elif m := re.search(r"\bsub\s+(?:sp,\s*sp,\s*#|rsp,\s*)(0x[0-9A-Fa-f]+|\d+)(,\s*lsl\s*#(?:0xC|12))?", c): frame += int(m[1], 0) << (12 if m[2] else 0)
if not found:
    sys.exit("no function matched")
