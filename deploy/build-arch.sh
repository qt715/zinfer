#!/usr/bin/env bash
# Build zinfer for a specific NVIDIA GPU architecture or a single portable multi-arch fatbin.
# Usage:
#   ./deploy/build-arch.sh [ampere|ada|laptop|hopper|blackwell|all|<custom_sm_list>]
# Examples:
#   ./deploy/build-arch.sh laptop              # Native sm_89 (RTX 4090M / RTX 4090)
#   ./deploy/build-arch.sh ampere              # sm_80 + sm_86 (A100 + RTX 3090/A6000)
#   ./deploy/build-arch.sh hopper              # sm_90a (H100 / H200)
#   ./deploy/build-arch.sh all                 # Single fatbin: sm_80,86,89,90a,120a
set -euo pipefail

ARCH_TARGET="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ZINFER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${ZINFER_DIR}"
echo "[zinfer-build] Building release binary for ZINFER_CUDA_ARCH=${ARCH_TARGET}..."
ZINFER_CUDA_ARCH="${ARCH_TARGET}" cargo build --release

BIN="${ZINFER_DIR}/target/release/zinfer"
echo "[zinfer-build] Built: ${BIN}"
ls -lh "${BIN}"
