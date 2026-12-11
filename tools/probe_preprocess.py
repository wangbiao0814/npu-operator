"""Replay the failing Cube preprocessing compile and link in a temporary directory."""

import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile


def describe(path):
    if not path.is_file():
        return "missing"
    with path.open("rb") as source:
        header = source.read(20)
    if header.startswith(b"\x7fELF") and len(header) == 20 and header[5] in (1, 2):
        order = "little" if header[5] == 1 else "big"
        etype = int.from_bytes(header[16:18], order)
        machine = int.from_bytes(header[18:20], order)
        kind = {1: "ET_REL", 2: "ET_EXEC", 3: "ET_DYN"}.get(etype, str(etype))
        return f"{kind} machine=0x{machine:x} bytes={path.stat().st_size}"
    return f"bytes={path.stat().st_size} header={header.hex()}"


def probe(build, target, tmp):
    db = build / "cvf_kernels_preprocess-prefix/src/cvf_kernels_preprocess-build/compile_commands.json"
    for entry in json.loads(db.read_text()):
        if Path(entry["file"]).name != "cube_body.cpp":
            continue
        args = entry.get("arguments") or shlex.split(entry["command"])
        output_index = args.index("-o") + 1
        output = Path(args[output_index])
        if target + "_obj.dir" not in output.parts:
            continue
        cwd = Path(entry["directory"])
        print(f"{target} existing: {describe(cwd / output)}", flush=True)
        fresh = tmp / f"{target}.o"
        args[output_index] = str(fresh)
        status = subprocess.run(args, cwd=cwd).returncode
        print(f"{target} compile={status} fresh: {describe(fresh)}", flush=True)
        if status or not fresh.is_file():
            return False
        # Match CANN's in-place invocation on a private copy. Retain the raw
        # compiler output for comparison and leave all build products untouched.
        scratch = tmp / f"{target}-linked.o"
        shutil.copyfile(fresh, scratch)
        linker = Path(args[0]).with_name("ld.lld")
        cmd = [str(linker), "-m", "aicorelinux", "-Ttext=0", str(scratch), "-o", str(scratch)]
        status = subprocess.run(cmd, cwd=cwd).returncode
        print(f"{target} link={status} linked: {describe(scratch)}", flush=True)
        return status == 0
    raise ValueError(f"no {target} compile command for cube_body.cpp in {db}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, nargs="?", default=Path("build"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cvf-object-") as directory:
        outcomes = [probe(args.build, target, Path(directory)) for target in ("aic", "aiv")]
    return 0 if all(outcomes) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError) as error:
        sys.exit(str(error))
