#!/usr/bin/env python3
"""Offline 32-core (8x4) AIE2p batched Q2_0C GEMM kernel builder."""

import argparse
import shutil
from pathlib import Path

import aie
import numpy as np
from aie import iron
from aie.extras.context import mlir_mod_ctx
from aie.helpers.taplib import TensorAccessPattern
from aie.iron.controlflow import range_
from aie.iron.dataflow import ObjectFifo
from aie.iron.device import NPU2, Tile
from aie.iron.kernel import ExternalFunction
from aie.iron.program import Program
from aie.iron.runtime import Runtime
from aie.iron.worker import Worker
from aie.utils.compile import compile_mlir_module


def build_q2_gemm(m: int, k: int, b: int, out_dir: Path) -> None:
    n_cols = 8
    n_rows = 4
    n_cores = n_cols * n_rows
    n_kgrps = k // 256
    if m % (n_cores * 8) != 0:
        raise ValueError(f"M={m} must be divisible by {n_cores * 8}")
    if k % 256 != 0:
        raise ValueError(f"K={k} must be divisible by 256")
    if b % 8 != 0:
        raise ValueError(f"B={b} must be divisible by 8")

    m_core = m // n_cores
    w_slice_bytes = m_core * 4 + (m_core // 8) * 8 * 64
    w_col_bytes = n_rows * w_slice_bytes
    total_w_bytes = n_kgrps * n_cols * w_col_bytes

    x_slice_bytes = b * 8 + 256 * b
    total_x_bytes = n_kgrps * x_slice_bytes

    y_core_floats = m_core * b
    y_col_floats = n_rows * y_core_floats
    total_y_floats = n_cols * y_col_floats

    w_all_ty = np.ndarray[(total_w_bytes,), np.dtype[np.uint8]]
    x_all_ty = np.ndarray[(total_x_bytes,), np.dtype[np.uint8]]
    y_all_ty = np.ndarray[(total_y_floats,), np.dtype[np.float32]]

    w_col_ty = np.ndarray[(w_col_bytes,), np.dtype[np.uint8]]
    w_core_ty = np.ndarray[(w_slice_bytes,), np.dtype[np.uint8]]
    x_slice_ty = np.ndarray[(x_slice_bytes,), np.dtype[np.uint8]]
    y_col_ty = np.ndarray[(y_col_floats,), np.dtype[np.float32]]
    y_core_ty = np.ndarray[(y_core_floats,), np.dtype[np.float32]]

    here = Path(__file__).resolve().parent
    kernel_src = here / "q2_0c_gemm_aie2p.cc"
    mlir_inc = str(Path(aie.__file__).resolve().parents[2] / "include")
    cflags = [
        f"-DM_CORE={m_core}",
        f"-DB_TOKENS={b}",
        "-std=c++20",
        "-O2",
        "-DNDEBUG",
        "-D__AIE_API_AIE_ADF_HPP__",
        "-Wno-deprecated-declarations",
    ]

    fn_zero = ExternalFunction(
        "q2_0c_gemm_zero",
        source_file=str(kernel_src),
        arg_types=[y_core_ty],
        compile_flags=cflags,
        include_dirs=[mlir_inc],
        object_file_name="q2_0c_gemm.o",
    )
    fn_kgrp = ExternalFunction(
        "q2_0c_gemm_kgrp",
        source_file=str(kernel_src),
        arg_types=[w_core_ty, x_slice_ty, y_core_ty, np.int32],
        compile_flags=cflags,
        include_dirs=[mlir_inc],
        object_file_name="q2_0c_gemm.o",
    )

    dev = NPU2()
    iron.set_current_device(dev)

    with mlir_mod_ctx():
        of_w_col = [ObjectFifo(w_col_ty, depth=2, name=f"wcol_{c}") for c in range(n_cols)]
        of_w_cores = [
            of_w_col[c].cons().split(
                [r * w_slice_bytes for r in range(n_rows)],
                tile=Tile(c, 1),
                depths=[2] * n_rows,
                obj_types=[w_core_ty] * n_rows,
                names=[f"wc_{c}_{r}" for r in range(n_rows)],
            )
            for c in range(n_cols)
        ]

        of_x_col = [
            ObjectFifo(x_slice_ty, depth=(1 if b >= 64 else 2), name=f"xcol_{c}")
            for c in range(n_cols)
        ]

        of_y_col = [ObjectFifo(y_col_ty, depth=1, name=f"ycol_{c}") for c in range(n_cols)]
        of_y_cores = [
            of_y_col[c].prod().join(
                [r * y_core_floats for r in range(n_rows)],
                tile=Tile(c, 1),
                depths=[1] * n_rows,
                obj_types=[y_core_ty] * n_rows,
                names=[f"yc_{c}_{r}" for r in range(n_rows)],
            )
            for c in range(n_cols)
        ]

        def core_body(in_w, in_x, out_y, f_zero, f_kgrp):
            y_elem = out_y.acquire(1)
            f_zero(y_elem)
            for _ in range_(n_kgrps - 1):
                w_elem = in_w.acquire(1)
                x_elem = in_x.acquire(1)
                f_kgrp(w_elem, x_elem, y_elem, 0)
                in_w.release(1)
                in_x.release(1)
            w_last = in_w.acquire(1)
            x_last = in_x.acquire(1)
            f_kgrp(w_last, x_last, y_elem, 1)
            in_w.release(1)
            in_x.release(1)
            out_y.release(1)

        workers = [
            Worker(
                core_body,
                [
                    of_w_cores[c][r].cons(),
                    of_x_col[c].cons(),
                    of_y_cores[c][r].prod(),
                    fn_zero,
                    fn_kgrp,
                ],
                tile=Tile(c, 2 + r),
            )
            for c in range(n_cols)
            for r in range(n_rows)
        ]

        w_taps = TensorAccessPattern.full((total_w_bytes,)).partition(n_cols)
        y_taps = TensorAccessPattern.full((total_y_floats,)).partition(n_cols)

        w_prods = [of_w_col[c].prod() for c in range(n_cols)]
        x_prods = [of_x_col[c].prod() for c in range(n_cols)]
        y_conses = [of_y_col[c].cons() for c in range(n_cols)]

        def sequence(w_ddr, x_ddr, y_ddr, wp, xp, yc):
            for c in range(n_cols):
                wp[c].fill(w_ddr, w_taps[c])
                xp[c].fill(x_ddr)
            for c in range(n_cols):
                yc[c].drain(y_ddr, y_taps[c], wait=True)

        rt = Runtime(sequence, [w_all_ty, x_all_ty, y_all_ty, w_prods, x_prods, y_conses])
        mod = Program(dev, rt, workers=workers).resolve_program()

        if out_dir.exists():
            shutil.rmtree(out_dir)
        work_dir = out_dir / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        compile_mlir_module(
            mod,
            work_dir=str(work_dir),
            pdi_path=str(out_dir / "kernel.pdi"),
            insts_path=str(out_dir / "insts.bin"),
            device=dev,
            fold_ddr_addr_offset=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile 32-core AIE2p Q2_0C batched GEMM")
    parser.add_argument("--M", type=int, default=2048)
    parser.add_argument("--K", type=int, default=2048)
    parser.add_argument("--B", type=int, default=64)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build_q2_gemm(args.M, args.K, args.B, args.out)
    pdi_sz = (args.out / "kernel.pdi").stat().st_size
    insts_sz = (args.out / "insts.bin").stat().st_size
    print(f"Built 32-core GEMM {args.out}: kernel.pdi={pdi_sz}B, insts.bin={insts_sz}B (M={args.M}, K={args.K}, B={args.B})")


if __name__ == "__main__":
    main()
