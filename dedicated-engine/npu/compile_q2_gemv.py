#!/usr/bin/env python3
"""Offline AIE2p (XDNA2 / Strix NPU2) kernel builder for Q2_0C GEMV.

Builds standalone `.pdi` and `insts.bin` artifacts for direct execution via
`shadowbar::hy_engine::XdnaDevice` without any runtime XRT dependency.
"""

import argparse
import os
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


def build_q2_gemv(m: int, k: int, n_cols: int, out_dir: Path, r_tile: int = 16) -> None:
    if m % (r_tile * n_cols) != 0:
        raise ValueError(f"M={m} must be divisible by r_tile*n_cols ({r_tile * n_cols})")
    if k % 256 != 0:
        raise ValueError(f"K={k} must be divisible by 256")
    if n_cols < 1 or n_cols > 8:
        raise ValueError(f"n_cols={n_cols} must be in [1, 8]")

    chunks_per_col = m // (r_tile * n_cols)
    w_chunk_bytes = r_tile * 4 + r_tile * (k // 4)
    total_w_bytes = (m // r_tile) * w_chunk_bytes
    x_bytes = k + 64

    w_all_ty = np.ndarray[(total_w_bytes,), np.dtype[np.uint8]]
    x_all_ty = np.ndarray[(x_bytes,), np.dtype[np.uint8]]
    y_all_ty = np.ndarray[(m,), np.dtype[np.float32]]
    w_tile_ty = np.ndarray[(w_chunk_bytes,), np.dtype[np.uint8]]
    y_tile_ty = np.ndarray[(r_tile,), np.dtype[np.float32]]

    here = Path(__file__).resolve().parent
    kernel_src = here / "q2_0c_gemv_aie2p.cc"
    mlir_inc = str(Path(aie.__file__).resolve().parents[2] / "include")

    q2_fn = ExternalFunction(
        "q2_0c_gemv_tile",
        source_file=str(kernel_src),
        arg_types=[w_tile_ty, x_all_ty, y_tile_ty],
        compile_flags=[
            f"-DDIM_K={k}",
            f"-DR_TILE={r_tile}",
            "-std=c++20",
            "-O2",
            "-DNDEBUG",
            "-D__AIE_API_AIE_ADF_HPP__",
            "-Wno-deprecated-declarations",
        ],
        include_dirs=[mlir_inc],
    )

    dev = NPU2()
    iron.set_current_device(dev)

    with mlir_mod_ctx():
        of_w = [ObjectFifo(w_tile_ty, depth=2, name=f"w_{c}") for c in range(n_cols)]
        of_x = [ObjectFifo(x_all_ty, depth=1, name=f"x_{c}") for c in range(n_cols)]
        of_y = [ObjectFifo(y_tile_ty, depth=2, name=f"y_{c}") for c in range(n_cols)]

        def core_body(in_w, in_x, out_y, fn):
            x_elem = in_x.acquire(1)
            for _ in range_(chunks_per_col):
                w_elem = in_w.acquire(1)
                y_elem = out_y.acquire(1)
                fn(w_elem, x_elem, y_elem)
                in_w.release(1)
                out_y.release(1)
            in_x.release(1)

        workers = [
            Worker(
                core_body,
                [of_w[c].cons(), of_x[c].cons(), of_y[c].prod(), q2_fn],
                tile=Tile(c, 2),
            )
            for c in range(n_cols)
        ]

        w_taps = TensorAccessPattern.full((total_w_bytes,)).partition(n_cols)
        y_taps = TensorAccessPattern.full((m,)).partition(n_cols)

        w_prods = [of_w[c].prod() for c in range(n_cols)]
        x_prods = [of_x[c].prod() for c in range(n_cols)]
        y_conses = [of_y[c].cons() for c in range(n_cols)]

        def sequence(w_ddr, x_ddr, y_ddr, wp, xp, yc):
            for c in range(n_cols):
                xp[c].fill(x_ddr)
                wp[c].fill(w_ddr, w_taps[c])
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
    parser = argparse.ArgumentParser(description="Compile AIE2p Q2_0C GEMV PDI & instructions")
    parser.add_argument("--M", type=int, default=2048)
    parser.add_argument("--K", type=int, default=2048)
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build_q2_gemv(args.M, args.K, args.cols, args.out)
    pdi_sz = (args.out / "kernel.pdi").stat().st_size
    insts_sz = (args.out / "insts.bin").stat().st_size
    print(f"Built {args.out}: kernel.pdi={pdi_sz}B, insts.bin={insts_sz}B (M={args.M}, K={args.K}, cols={args.cols})")


if __name__ == "__main__":
    main()
