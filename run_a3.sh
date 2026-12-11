#!/usr/bin/env bash
# Usage: source your CANN set_env.sh, then run bash run_a3.sh smoke or sweep.
set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd)
action=${1:-smoke}
if (( $# )); then shift; fi
case "$action" in
    smoke|sweep|build) ;;
    -h|--help)
        echo 'Usage: bash run_a3.sh [build|smoke|sweep] [bench/ablate.py options]'
        echo 'Load CANN first. Set SOC_VERSION to the exact A3 model if pyACL is unavailable.'
        exit 0 ;;
    *) echo "Unknown action: $action" >&2; exit 2 ;;
esac

python_bin=${PYTHON:-python3}
cann_root=${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH:-}}
if [[ -z "$cann_root" || ! -d "$cann_root" ]]; then
    echo 'Load the remote CANN toolkit set_env.sh, or set ASCEND_CANN_PACKAGE_PATH to its root.' >&2
    exit 1
fi
soc=${SOC_VERSION:-}
if [[ -z "$soc" ]]; then
    if ! soc=$("$python_bin" -c '
import acl
code = acl.init()
if code:
    raise SystemExit(f"acl.init failed ({code})")
try:
    print(acl.get_soc_name())
finally:
    acl.finalize()
'); then
        echo 'Set SOC_VERSION to your exact A3 SoC (see npu-smi info -t board -i 0 -c 0).' >&2
        exit 1
    fi
fi
if [[ ! "$soc" =~ ^Ascend910_93[0-9A-Za-z]+$ ]]; then
    echo "Expected an A3 SoC version such as Ascend910_9391. Found: $soc" >&2
    exit 1
fi
build_dir=${BUILD_DIR:-"$root/build"}
export SOC_VERSION="$soc"
export ASCEND_CANN_PACKAGE_PATH="$cann_root"
cmake -S "$root" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release \
    "-DSOC_VERSION=$soc" "-DASCEND_CANN_PACKAGE_PATH=$cann_root"
cmake --build "$build_dir" --parallel "${BUILD_JOBS:-4}"
if [[ "$action" == build ]]; then exit 0; fi

"$python_bin" -c 'import numpy'
if [[ "$action" == smoke ]]; then
    args=(--m 1,15,65 --n 48 --k 80,144 --tails auto,0,1,all --warmup 1 --rounds 3)
else
    args=(--n 256,1024 --k 512 --tails auto,0,1,4,8 --warmup 3 --rounds 15)
fi
out="$root/results/${action}-$(date +%Y%m%d-%H%M%S)-$$"
echo "A3 SoC=$soc; build=$build_dir"
exec "$python_bin" "$root/bench/ablate.py" --lib "$build_dir/libcvf.so" \
    --out "$out" "${args[@]}" "$@"
