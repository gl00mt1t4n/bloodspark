#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/ptx"

if [ -x /usr/local/cuda/bin/nvcc ]; then
    NVCC=/usr/local/cuda/bin/nvcc
elif command -v nvcc >/dev/null 2>&1; then
    NVCC="$(command -v nvcc)"
else
    echo "error: nvcc not found (checked /usr/local/cuda/bin/nvcc and PATH)" >&2
    exit 1
fi

CCBIN_ARGS=()
if [ -n "${NVCC_CCBIN:-}" ]; then
    CCBIN_ARGS=(-ccbin "${NVCC_CCBIN}")
elif command -v g++ >/dev/null 2>&1; then
    CCBIN_ARGS=()
elif command -v clang++ >/dev/null 2>&1; then
    CCBIN_ARGS=(-ccbin "$(command -v clang++)")
    for cxx_dir in /usr/include/c++/[0-9]*; do
        if [ -f "${cxx_dir}/new" ]; then
            ver="$(basename "${cxx_dir}")"
            arch_dir="/usr/include/x86_64-linux-gnu/c++/${ver}"
            CCBIN_ARGS+=(-Xcompiler "-isystem,${cxx_dir}")
            if [ -d "${arch_dir}" ]; then
                CCBIN_ARGS+=(-Xcompiler "-isystem,${arch_dir}")
            fi
            break
        fi
    done
fi

CUDA_ARCH="${CUDA_ARCH:-sm_80}"

mkdir -p "${OUT_DIR}"

found=0
for cu in "${SCRIPT_DIR}"/*.cu; do
    [ -e "${cu}" ] || continue
    found=1
    stem="$(basename "${cu}" .cu)"
    out="${OUT_DIR}/${stem}.ptx"
    echo "Compiling ${cu} -> ${out} (${CUDA_ARCH})"
    "${NVCC}" "${CCBIN_ARGS[@]}" -ptx -arch="${CUDA_ARCH}" -O3 "${cu}" -o "${out}"
done

if [ "${found}" -eq 0 ]; then
    echo "error: no .cu files found in ${SCRIPT_DIR}" >&2
    exit 1
fi
