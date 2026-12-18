#!/usr/bin/env python3
"""Static TPC kernel ABI guard: verifies every k_.<field> call in src/*.cpp matches
the exact tensor and scalar parameter counts of `void main(...)` in tpc/kernels/*.c."""
import glob
import os
import re
import sys


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    kparams = {}
    for path in sorted(glob.glob(os.path.join(root, "tpc", "kernels", "*.c"))):
        txt = open(path, encoding="utf-8", errors="ignore").read()
        m = re.search(r"void\s+main\s*\(([^)]*)\)", txt, re.S)
        if not m:
            continue
        args = [a.strip() for a in m.group(1).split(",") if a.strip()]
        n_tensors = sum(1 for a in args if a.startswith("tensor "))
        scalars = [a for a in args if not a.startswith("tensor ")]
        kname = os.path.splitext(os.path.basename(path))[0]
        kparams[kname] = (n_tensors, len(scalars), scalars)

    eng_path = os.path.join(root, "src", "dsv41_engine.cpp")
    eng = open(eng_path, encoding="utf-8").read()
    fmap = dict(re.findall(r'k_\.(\w+)\s*=\s*ld\("([^"]+)"\)', eng))

    errors = []
    checked = 0
    for sp in sorted(glob.glob(os.path.join(root, "src", "*.cpp"))):
        lines = open(sp, encoding="utf-8").readlines()
        sdef = {}
        tdef = {}
        for i, ln in enumerate(lines, 1):
            ms = re.search(r"uint32_t\s+(\w+)\s*\[(\d+)\]", ln)
            if ms:
                sdef[ms.group(1)] = (i, int(ms.group(2)))
            mt = re.search(r"DirectTpcTensor\s+(\w+)\s*\[(\d+)\]", ln)
            if mt:
                tdef[mt.group(1)] = (i, int(mt.group(2)))
            mk = re.search(r"k_\.(\w+)\s*,\s*(\w+)\s*,\s*(\w+|\{\})", ln)
            if not mk:
                continue
            fld, targ, sarg = mk.group(1), mk.group(2), mk.group(3)
            kname = fmap.get(fld)
            if not kname or kname not in kparams:
                continue
            checked += 1
            exp_t, exp_s, sc = kparams[kname]
            got_s = 0 if sarg == "{}" else (sdef[sarg][1] if sarg in sdef and i - sdef[sarg][0] < 40 else -1)
            got_t = tdef[targ][1] if targ in tdef and i - tdef[targ][0] < 40 else -1
            rel = os.path.relpath(sp, root)
            if got_s != -1 and got_s != exp_s:
                errors.append(f"{rel}:{i} k_.{fld} ({kname}): passed {sarg}[{got_s}] vs kernel expects {exp_s} {sc}")
            if got_t != -1 and got_t != exp_t:
                errors.append(f"{rel}:{i} k_.{fld} ({kname}): passed {targ}[{got_t}] vs kernel expects {exp_t}")

    print(f"[check_tpc_abi] checked {checked} call sites across {len(kparams)} kernels")
    if errors:
        for e in errors:
            print(f"[check_tpc_abi] ERROR: {e}", file=sys.stderr)
        return 1
    print("[check_tpc_abi] PASS: 0 tensor/scalar count mismatches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
