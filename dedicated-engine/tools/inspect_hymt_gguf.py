#!/usr/bin/env python3
"""Inspect a Hunyuan-Dense GGUF model and verify Q2_0C per-channel layout."""

import argparse
import collections
import os
import struct
import sys

GGUF_SCALAR_FMTS = {
    0: ("B", 1),
    1: ("b", 1),
    2: ("H", 2),
    3: ("h", 2),
    4: ("I", 4),
    5: ("i", 4),
    6: ("f", 4),
    7: ("?", 1),
    10: ("Q", 8),
    11: ("q", 8),
    12: ("d", 8),
}

QTYPE_NAMES = {
    0: "F32",
    1: "F16",
    14: "Q6_K",
    40: "Q2_0C",
}


def read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def skip_val(f, vtype: int):
    if vtype in GGUF_SCALAR_FMTS:
        fmt, sz = GGUF_SCALAR_FMTS[vtype]
        return struct.unpack("<" + fmt, f.read(sz))[0]
    if vtype == 8:
        return read_str(f)
    if vtype == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in GGUF_SCALAR_FMTS:
            _, sz = GGUF_SCALAR_FMTS[et]
            f.seek(cnt * sz, os.SEEK_CUR)
            return f"[scalar({et}) x {cnt}]"
        if et == 8:
            for _ in range(cnt):
                n = struct.unpack("<Q", f.read(8))[0]
                f.seek(n, os.SEEK_CUR)
            return f"[str x {cnt}]"
        for _ in range(cnt):
            skip_val(f, et)
        return f"[array({et}) x {cnt}]"
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def inspect_gguf(path: str, check_rows: int) -> int:
    file_bytes = os.path.getsize(path)
    with open(path, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            print(f"Error: {path} is not a GGUF file", file=sys.stderr)
            return 1

        kv = {}
        for _ in range(n_kv):
            key = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            val = skip_val(f, vt)
            if not key.startswith("tokenizer.ggml.") or key in (
                "tokenizer.ggml.model",
                "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.eos_token_id",
                "tokenizer.ggml.padding_token_id",
            ):
                kv[key] = val

        tensors = []
        for _ in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors.append((off, name, dims, ttype))

        align = int(kv.get("general.alignment", 32) or 32)
        data_start = ((f.tell() + align - 1) // align) * align
        tensors.sort(key=lambda item: item[0])

        qtype_counts = collections.Counter()
        qtype_bytes = collections.Counter()
        q2_invariance_ok = 0
        q2_invariance_fail = 0

        for idx, (off, name, dims, tt) in enumerate(tensors):
            next_off = (
                tensors[idx + 1][0]
                if idx + 1 < len(tensors)
                else max(off, file_bytes - data_start)
            )
            sz = next_off - off
            qtype_counts[tt] += 1
            qtype_bytes[tt] += sz

            if tt == 40 and len(dims) == 2 and dims[0] % 512 == 0 and check_rows > 0:
                blocks_per_row = dims[0] // 512
                sample_rows = min(check_rows, dims[1])
                f.seek(data_start + off)
                for _ in range(sample_rows):
                    row_bytes = f.read(blocks_per_row * 130)
                    scales = {
                        row_bytes[b * 130 : b * 130 + 2]
                        for b in range(blocks_per_row)
                    }
                    if len(scales) == 1:
                        q2_invariance_ok += 1
                    else:
                        q2_invariance_fail += 1

    print(f"File: {path} ({file_bytes / (1024 * 1024):.2f} MiB)")
    print(f"GGUF v{ver}: tensors={n_tensors}, kv={n_kv}, data_offset={data_start}")
    for key in (
        "general.architecture",
        "general.name",
        "hunyuan-dense.block_count",
        "hunyuan-dense.embedding_length",
        "hunyuan-dense.feed_forward_length",
        "hunyuan-dense.attention.head_count",
        "hunyuan-dense.attention.head_count_kv",
        "hunyuan-dense.attention.key_length",
        "hunyuan-dense.rope.freq_base",
        "tokenizer.ggml.model",
    ):
        if key in kv:
            print(f"  {key}: {kv[key]}")

    print("Tensor distribution:")
    for tt, cnt in sorted(qtype_counts.items()):
        label = QTYPE_NAMES.get(tt, f"type_{tt}")
        mib = qtype_bytes[tt] / (1024 * 1024)
        print(f"  {label:8s} (id={tt:2d}): {cnt:3d} tensors, ~{mib:.2f} MiB")

    if q2_invariance_ok + q2_invariance_fail > 0:
        print(
            f"Q2_0C per-channel scale check ({check_rows} rows/tensor): "
            f"{q2_invariance_ok} uniform rows, {q2_invariance_fail} mixed rows"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model_path",
        nargs="?",
        default=os.path.expanduser("~/.local/share/shadowbar/models/Hy-MT2-1.8B-2Bit.gguf"),
        help="Path to Hy-MT2 GGUF model",
    )
    parser.add_argument(
        "--check-rows",
        type=int,
        default=8,
        help="Sample rows per Q2_0C tensor to verify constant per-channel fp16 scale",
    )
    args = parser.parse_args()
    return inspect_gguf(args.model_path, max(0, args.check_rows))


if __name__ == "__main__":
    raise SystemExit(main())
