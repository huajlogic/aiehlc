# Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rewrite a jev blob (qwen_convert.py, v7, with q4g64.order) into the prefill blob: every Q4G64 matrix becomes its
prefill launch images (one per 4096-row x 4096-K slice, slice-major, launches contiguous, each 16 KB aligned), in the
format and DDR order of the prefill kernel's plan (tools/jev_prefill_arrange.c); every other tensor is copied.

usage: python3 jev_prefill_blob.py <in.qwb> <out.qwb> --plan-header <lib build>/aiehlc_plan.h
"""
import argparse, ctypes, os, struct, subprocess, sys, tempfile

QW_Q4G64, ALIGN, Q4_ALIGN, CB, LAUNCH = 2, 64, 16384, 8704, 1024
HDR, ENT = "<IIII16i4fIIQ", "<64sIIIIQQ"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--plan-header", required=True)
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    so = os.path.join(tempfile.mkdtemp(), "arrange.so")
    subprocess.check_call(["cc", "-O2", "-shared", "-fPIC", "-include", os.path.abspath(a.plan_header),
                           os.path.join(here, "jev_prefill_arrange.c"), "-o", so])
    lib = ctypes.CDLL(so)
    lib.jp_image_bytes.restype = ctypes.c_long
    lib.jp_launch.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    img = lib.jp_image_bytes()
    stride = (img + Q4_ALIGN - 1) // Q4_ALIGN * Q4_ALIGN

    f = open(a.inp, "rb")
    h = struct.unpack(HDR, f.read(struct.calcsize(HDR)))
    nt, table_off, seg = h[24], h[26], h[4 + 15] << 20
    f.seek(table_off)
    ents = [list(struct.unpack(ENT, f.read(struct.calcsize(ENT)))) for _ in range(nt)]
    order = None
    for e in ents:
        if e[0].rstrip(b"\0") == b"q4g64.order":
            f.seek(e[5])
            order = struct.unpack("<%di" % LAUNCH, f.read(4 * LAUNCH))
    if order is None or order[0] < 0:
        sys.exit("the input blob has no usable q4g64.order (natural chunk -> position)")

    # new offsets: the same rules as qwen_convert.py (64 B, Q4G64 16 KB, no tensor across a segment)
    def size_of(e):
        if e[1] != QW_Q4G64:
            return e[6]
        S, L = e[3] // 4096, e[4] // 4096
        return S * L * stride
    off = (table_off + struct.calcsize(ENT) * nt + ALIGN - 1) // ALIGN * ALIGN
    new = []
    for e in ents:
        n = size_of(e)
        if e[1] == QW_Q4G64:
            off = (off + Q4_ALIGN - 1) // Q4_ALIGN * Q4_ALIGN
        if off % seg + n > seg:
            off = (off // seg + 1) * seg
        new.append((off, n))
        off = (off + n + ALIGN - 1) // ALIGN * ALIGN

    with open(a.out, "wb") as g:
        g.write(struct.pack(HDR, *h))
        g.seek(table_off)
        for e, (o, n) in zip(ents, new):
            g.write(struct.pack(ENT, e[0], e[1], e[2], e[3], e[4], o, n))
        nat, dst = ctypes.create_string_buffer(LAUNCH * CB), ctypes.create_string_buffer(img)
        for e, (o, n) in zip(ents, new):
            f.seek(e[5])
            if e[1] != QW_Q4G64:
                g.seek(o)
                g.write(f.read(e[6]))
                continue
            S, L = e[3] // 4096, e[4] // 4096
            for s in range(S):
                for l in range(L):
                    f.seek(e[5] + (s * L + l) * LAUNCH * CB)
                    old = f.read(LAUNCH * CB)
                    for k in range(LAUNCH):  # natural chunk k sits at position order[k] of the old launch
                        p = order[k]
                        ctypes.memmove(ctypes.addressof(nat) + k * CB, old[p * CB:(p + 1) * CB], CB)
                    lib.jp_launch(nat, dst)
                    g.seek(o + (s * L + l) * stride)
                    g.write(dst.raw)
            print(f"  {e[0].rstrip(b'0').decode(errors='replace').rstrip(chr(0))}: {S} x {L} launches", flush=True)
        g.truncate(off)
    print(f"wrote {a.out}: {off / 1e9:.3f} GB, image {img} B per launch")


if __name__ == "__main__":
    main()
