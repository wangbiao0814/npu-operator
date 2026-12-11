#!/usr/bin/env python3
"""Validate A3 row-split GEMM, then compare device-event latency on identical inputs."""

import argparse
import csv
import ctypes as ct
import hashlib
import json
import os
import platform
import re
import sys
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from itertools import product
from math import gcd
from pathlib import Path

import numpy as np


MODES = ("cube", "vector", "body", "tail", "serial", "parallel")
ROOT = Path(__file__).resolve().parents[1]
UINT32_MAX = 2**32 - 1


def split_values(value):
    items = [item.strip() for item in value.split(",")]
    if not all(items):
        raise argparse.ArgumentTypeError("empty entry in comma-separated list")
    return list(dict.fromkeys(items))


def positive_list(value):
    items = [int(item) for item in split_values(value)]
    if any(not 1 <= item <= UINT32_MAX for item in items):
        raise argparse.ArgumentTypeError("expected positive uint32 values")
    return list(dict.fromkeys(items))


def tail_values(value):
    items = split_values(value)
    for item in items:
        if item not in ("auto", "all") and not (item.isdecimal() and int(item) <= UINT32_MAX):
            raise argparse.ArgumentTypeError("tails must be unsigned row counts, auto or all")
    return items


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, default=ROOT / "build/libcvf.so")
    parser.add_argument("--out", type=Path, required=True, help="directory for new CSV files")
    parser.add_argument("--device", type=int, default=0)
    row_group = parser.add_mutually_exclusive_group()
    row_group.add_argument("--m", type=positive_list, help="explicit row counts")
    row_group.add_argument("--wave", action="store_true", help="sweep rows around the Cube wave boundary (default)")
    parser.add_argument("--n", type=positive_list, default=[256], help="reduction lengths, multiple of 16")
    parser.add_argument("--k", type=positive_list, default=[128], help="output widths, multiple of 16")
    parser.add_argument("--tails", type=tail_values, default=["auto", "0", "1", "all"],
                        help="comma-separated row counts, auto=M%%tile_m, all=M")
    parser.add_argument("--tile-m", type=int, default=64, help="candidate row boundary for auto")
    parser.add_argument("--vector-blocks", type=positive_list,
                        help="AIV launch block counts, comma-separated; default is the reported AIV count")
    parser.add_argument("--warmup", type=int, default=3, help="warm-up rounds per split")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=1,
                        help="number of individually event-timed invocations averaged in a sample")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=5e-4)
    args = parser.parse_args()
    if any(x >= 2**31 for x in (args.m or []) + args.n + args.k):
        parser.error("M, N and K must fit positive int32 values for Matmul tiling")
    if any(x >= 2**31 for x in (args.m or []) + args.n + args.k):
        parser.error("M, N and K must fit in positive int32")
    if any(x % 16 for x in args.n + args.k):
        parser.error("N and K must be multiples of 16")
    if args.tile_m <= 0 or not 0 <= args.device < 2**31 or not 0 <= args.seed <= UINT32_MAX:
        parser.error("specify a positive tile-m, nonnegative device and uint32 seed")
    if args.warmup < 0 or args.rounds < 1 or not 1 <= args.repeats < 2**31:
        parser.error("warmup must be nonnegative; rounds and repeats must be positive")
    if any(not np.isfinite(x) or x < 0 for x in (args.atol, args.rtol)):
        parser.error("tolerances must be finite and nonnegative")
    return args


class Runtime:
    def __init__(self, path):
        self.lib = ct.CDLL(str(path.resolve()))
        ptr, u32 = ct.c_void_p, ct.c_uint32
        signatures = {
            "cvf_device_info": (ct.c_int, [ct.c_int, ct.POINTER(u32), ct.POINTER(u32)]),
            "cvf_create": (ptr, [ct.c_int, u32, u32, u32, u32, u32, ptr, ptr]),
            "cvf_run": (ct.c_int, [ptr, ct.c_int, ct.c_int, ct.POINTER(ct.c_float)]),
            "cvf_copy": (ct.c_int, [ptr, ptr]),
            "cvf_poison": (ct.c_int, [ptr]),
            "cvf_destroy": (None, [ptr]),
            "cvf_error": (ct.c_char_p, []),
        }
        for name, (restype, argtypes) in signatures.items():
            fn = getattr(self.lib, name)
            fn.restype = restype
            fn.argtypes = argtypes
        timing_method = getattr(self.lib, "cvf_timing_method", None)
        self.timing_method = "unreported"
        if timing_method is not None:
            timing_method.restype = ct.c_char_p
            timing_method.argtypes = []
            self.timing_method = timing_method().decode()

    def cores(self, device):
        aic, aiv = ct.c_uint32(), ct.c_uint32()
        if self.lib.cvf_device_info(device, ct.byref(aic), ct.byref(aiv)):
            self.fail("cvf_device_info")
        if not aic.value or not aiv.value:
            raise RuntimeError("device reported zero AIC or AIV cores")
        return aic.value, aiv.value

    def fail(self, operation):
        detail = self.lib.cvf_error() or b"no message"
        raise RuntimeError(f"{operation}: {detail.decode(errors='replace')}")

    @contextmanager
    def context(self, device, a, b, tail, blocks):
        handle = self.lib.cvf_create(device, *a.shape, b.shape[1], tail, blocks,
                                     a.ctypes.data, b.ctypes.data)
        if not handle:
            self.fail("cvf_create")
        try:
            yield handle
        finally:
            self.lib.cvf_destroy(handle)

    def run(self, handle, mode, repeats):
        elapsed = ct.c_float()
        if self.lib.cvf_run(handle, MODES.index(mode), repeats, ct.byref(elapsed)):
            self.fail(f"cvf_run({mode})")
        return elapsed.value


def validate(rt, handle, ref, tail, args):
    m, k = ref.shape
    out = np.empty((m, k), dtype=np.float32)
    errors = {}
    for mode in MODES:
        if rt.lib.cvf_poison(handle):
            rt.fail("cvf_poison")
        rt.run(handle, mode, 1)
        if rt.lib.cvf_copy(handle, out.ctypes.data):
            rt.fail("cvf_copy")
        start = m - tail if mode == "tail" else 0
        stop = m - tail if mode == "body" else m
        for untouched in (out[:start], out[stop:]):
            if not np.all(untouched.view(np.uint32) == UINT32_MAX):
                raise ValueError(f"{mode} wrote outside rows [{start},{stop})")
        actual, expected = out[start:stop], ref[start:stop]
        diff = np.abs(actual - expected)
        errors[mode] = float(np.max(diff, initial=0))
        valid = np.isfinite(actual) & (diff <= args.atol + args.rtol * np.abs(expected))
        if not np.all(valid):
            i, j = np.unravel_index(int(np.argmin(valid)), valid.shape)
            raise ValueError(f"{mode} mismatch at ({start+i},{j}): "
                             f"actual={actual[i,j]}, reference={expected[i,j]}, max_abs={errors[mode]}")
    return errors


def csv_writer(stack, path, fields):
    stream = stack.enter_context(path.open("x", newline="", encoding="utf-8"))
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    return writer


def measure(rt, handle, args, ref, tail, order, case, writers):
    m = ref.shape[0]
    errors = validate(rt, handle, ref, tail, args)
    modes = [mode for mode in MODES if not ((mode == "tail" and tail == 0) or
                                             (mode == "body" and tail == m))]
    times = {mode: [] for mode in modes}
    for iteration in range(-args.warmup, args.rounds):
        for pos, mode in enumerate(order.permutation(modes)):
            elapsed = rt.run(handle, mode, args.repeats)
            if not np.isfinite(elapsed) or elapsed <= 0:
                raise ValueError(f"{mode}: invalid event time {elapsed} us; check the device timing events")
            if iteration >= 0:
                times[mode].append(elapsed)
                writers["samples"].writerow(dict(case, mode=mode, round=iteration, position=pos, us=elapsed))
    for mode in MODES:
        samples = times.get(mode, [])
        stats = np.percentile(samples, [10, 50, 90]) if samples else ("", "", "")
        writers["timings"].writerow(dict(case, mode=mode, samples=len(samples), max_abs=errors[mode],
                                         p10_us=stats[0], median_us=stats[1], p90_us=stats[2]))
    cube, vector, serial, parallel = (
        np.asarray(times[mode]) for mode in ("cube", "vector", "serial", "parallel")
    )
    body = np.array(times.get("body", np.zeros(args.rounds)))
    vec_tail = np.array(times.get("tail", np.zeros(args.rounds)))
    speedup = cube / parallel
    result = {
        "cube_median_us": np.median(cube),
        "vector_median_us": np.median(vector),
        "parallel_median_us": np.median(parallel),
        "vector_over_cube": np.median(vector / cube),
        "vector_over_parallel": np.median(vector / parallel),
        "cube_over_parallel": np.median(speedup),
        "cube_over_parallel_p10": np.percentile(speedup, 10),
        "cube_over_parallel_p90": np.percentile(speedup, 90),
        "parallel_win_fraction": np.mean(parallel < cube),
        "serial_over_parallel": np.median(serial / parallel),
        "cube_minus_body_us": np.median(cube - body),
        "serial_minus_cube_us": np.median(serial - cube),
        "serial_minus_parallel_us": np.median(serial - parallel),
        "parallel_minus_max_standalone_us": np.median(parallel - np.maximum(body, vec_tail)),
        "cube_minus_parallel_us": np.median(cube - parallel),
    }
    writers["comparisons"].writerow(dict(case, **result))
    print(f"M,N,K={m},{case['n']},{case['k']} tail={tail} blocks={case['vector_blocks']} "
          f"cube={result['cube_median_us']:.2f}us vector={result['vector_median_us']:.2f}us "
          f"hybrid={result['parallel_median_us']:.2f}us "
          f"vector/cube={result['vector_over_cube']:.3f}x "
          f"vector/hybrid={result['vector_over_parallel']:.3f}x "
          f"cube/hybrid={result['cube_over_parallel']:.3f}x "
          f"serial/hybrid={result['serial_over_parallel']:.3f}x", flush=True)


def sweep_shapes(args, aic):
    for k in args.k:
        rows = args.m
        if rows is None:
            col_tiles = (k + 127) // 128
            tile_rows = aic // col_tiles if col_tiles <= aic else aic // gcd(aic, col_tiles)
            wave_rows = tile_rows * 64
            rows = [wave_rows + d for d in (-1, 0, 1, 2, 4, 8, 16)]
        for value in args.tails:
            if value.isdecimal() and int(value) > min(rows):
                raise ValueError(f"tail {value} exceeds the smallest M; use all for the endpoint")
        for m, n in product(rows, args.n):
            yield m, n, k


def toolkit_version():
    if os.environ.get("CANN_VERSION"):
        return {"version": os.environ["CANN_VERSION"], "source": "CANN_VERSION"}
    root = os.environ.get("ASCEND_CANN_PACKAGE_PATH") or os.environ.get("ASCEND_HOME_PATH")
    if root:
        for name in ("version.cfg", "version.info"):
            path = Path(root) / name
            if path.is_file():
                content = path.read_text(encoding="utf-8", errors="replace")
                match = re.search(r"(?im)^version\s*=\s*(\S+)\s*$", content)
                if match:
                    return {"version": match[1], "source": str(path)}
    return None


def library_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def record_metadata(path, data, first=False):
    dest = path if first else path.with_suffix(".json.tmp")
    with dest.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, default=str)
        stream.write("\n")
    if not first:
        os.replace(dest, path)


def main():
    args = get_args()
    rt = Runtime(args.lib)
    aic, aiv = rt.cores(args.device)
    blocks_to_try = args.vector_blocks or [aiv]
    if any(v > aiv for v in blocks_to_try):
        raise ValueError(f"vector block count exceeds the reported {aiv} AIV cores")
    shapes = list(sweep_shapes(args, aic))
    print(f"device={args.device} AIC={aic} AIV={aiv} timing={rt.timing_method} shapes={shapes}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    keys = ["device", "aic", "aiv", "m", "n", "k", "tail", "vector_blocks", "seed", "repeats"]
    columns = {
        "samples": ["mode", "round", "position", "us"],
        "timings": ["mode", "samples", "max_abs", "p10_us", "median_us", "p90_us"],
        "comparisons": ["cube_over_parallel", "cube_over_parallel_p10", "cube_over_parallel_p90",
                        "parallel_win_fraction", "serial_over_parallel", "cube_minus_body_us",
                        "serial_minus_cube_us", "serial_minus_parallel_us", "parallel_minus_max_standalone_us",
                        "cube_minus_parallel_us", "cube_median_us", "vector_median_us",
                        "parallel_median_us", "vector_over_cube", "vector_over_parallel"],
    }
    for name in columns:
        if (args.out / f"{name}.csv").exists():
            raise FileExistsError(f"output {name}.csv already exists; choose a new --out directory")
    metadata_path = args.out / "run.json"
    metadata = {
        "completed": False, "started_utc": datetime.now(timezone.utc).isoformat(),
        "argv": sys.argv, "parameters": vars(args), "shapes": shapes,
        "aic": aic, "aiv": aiv, "vector_blocks": blocks_to_try,
        "soc_version": os.environ.get("SOC_VERSION"), "cann_toolkit": toolkit_version(),
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "runner_sha256": library_hash(args.lib), "timing_method": rt.timing_method,
    }
    record_metadata(metadata_path, metadata, first=True)
    print(f"Writing results to {args.out.resolve()}", flush=True)
    with ExitStack() as stack:
        writers = {name: csv_writer(stack, args.out / f"{name}.csv", keys + extra)
                   for name, extra in columns.items()}
        for m, n, k in shapes:
            rng = np.random.default_rng([args.seed, m, n, k])
            a = rng.uniform(-1, 1, (m, n)).astype(np.float16)
            b = rng.uniform(-1, 1, (n, k)).astype(np.float16)
            ref = a.astype(np.float64) @ b.astype(np.float64)
            counts = {"auto": m % args.tile_m, "all": m}
            tails = list(dict.fromkeys(counts[x] if x in counts else int(x) for x in args.tails))
            cases = list(product(tails, blocks_to_try))
            rng.shuffle(cases)
            for tail, blocks in cases:
                case = dict(device=args.device, aic=aic, aiv=aiv, m=m, n=n, k=k, tail=tail, vector_blocks=blocks,
                            seed=args.seed, repeats=args.repeats)
                order = np.random.default_rng([args.seed, m, n, k, tail, blocks])
                try:
                    with rt.context(args.device, a, b, tail, blocks) as handle:
                        measure(rt, handle, args, ref, tail, order, case, writers)
                except (ValueError, RuntimeError) as exc:
                    raise RuntimeError(f"{case}: {exc}") from exc

    metadata.update(completed=True, finished_utc=datetime.now(timezone.utc).isoformat())
    record_metadata(metadata_path, metadata)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
