#!/usr/bin/env bash
# Hardware-tailored zinfer serve launcher for Ampere, Ada (incl. RTX 4090M Laptop), Hopper, and Blackwell.
# Usage:
#   ./deploy/serve-preset.sh <preset> --bundle <BUNDLE_DIR> [extra zinfer serve args...]
#
# Presets:
#   auto            Detect GPU compute capability + VRAM via nvidia-smi and pick the closest preset
#   ampere-24g      sm_80/86  (RTX 3090 / A5000, 24 GiB)      — BF16 dense, SealKV-3 131K, MTP
#   ada-16g-laptop    sm_89     (RTX 4090M Laptop / 4080 16 GiB)— FP8 dense, SealKV-3 131K, --no-spec-prefixes
#   ada-16g-laptop-1m sm_89     (RTX 4090M Laptop 16 GiB, 1M)   — FP8 dense, SealKV-2 1M (1,048,576), --no-spec-prefixes
#   ada-24g           sm_89     (RTX 4090 24 GiB)               — FP8 dense, SealKV-3 1M, MTP
#   ada-48g         sm_89     (L40S / RTX 6000 Ada 48 GiB)    — FP8 dense, SealKV-3 1M, batch=4, MTP
#   hopper-80g      sm_90a    (H100 / H200 80+ GiB)           — FP8 + FP8-HC + PDL + DSM clusters, 1M, batch=8
#   blackwell-32g   sm_120a   (RTX 5090 32 GiB)               — FP8 + PDL + DSM clusters, SealKV-3 1M, 131K default out, MTP-16K
#   max-context     P4 auto-tier preset (12/16/24/32 GB): max context (SealKV2/4 + aux_slot)
#   max-performance P4 auto-tier preset (12/16/24/32 GB): max speed (SealKV4 + DFlash-2 + aux_slot)
#   max-features    P4 auto-tier preset (12/16/24/32 GB): SealKV4 + DFlash-2 + resident vision + aux_slot
#   hua35b_v2_*     Explicit JSON recipe slug from deploy/recipes/<slug>.json
set -euo pipefail

if [[ $# -lt 1 ]]; then
  sed -n '2,19p' "$0"
  exit 2
fi

PRESET="$1"
shift

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ZINFER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ZINFER_BIN="${ZINFER_BIN:-}"
if [[ -z "${ZINFER_BIN}" ]]; then
  if [[ -x "${ZINFER_DIR}/target/release/zinfer" ]]; then
    ZINFER_BIN="${ZINFER_DIR}/target/release/zinfer"
  elif command -v zinfer >/dev/null 2>&1; then
    ZINFER_BIN="$(command -v zinfer)"
  else
    echo "[serve-preset] ERROR: zinfer binary not found. Set ZINFER_BIN or run ./deploy/build-arch.sh" >&2
    exit 1
  fi
fi

detect_preset() {
  local gpu_idx="${CUDA_VISIBLE_DEVICES:-0}"
  gpu_idx="${gpu_idx%%,*}"
  local line cc mem_mib
  line="$(nvidia-smi --id="${gpu_idx}" --query-gpu=compute_cap,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
  if [[ -z "${line}" ]]; then
    echo "blackwell-32g"
    return
  fi
  cc="$(echo "${line}" | cut -d',' -f1 | tr -d ' ')"
  mem_mib="$(echo "${line}" | cut -d',' -f2 | tr -d ' ')"
  case "${cc}" in
    8.0|8.6|8.7)
      if (( mem_mib >= 70000 )); then echo "ampere-80g"; else echo "ampere-24g"; fi
      ;;
    8.9)
      if (( mem_mib >= 40000 )); then echo "ada-48g"
      elif (( mem_mib >= 22000 )); then echo "ada-24g"
      else echo "ada-16g-laptop"
      fi
      ;;
    9.*)
      echo "hopper-80g"
      ;;
    10.*|12.*)
      echo "blackwell-32g"
      ;;
    *)
      echo "ampere-24g"
      ;;
  esac
}

if [[ "${PRESET}" == "auto" ]]; then
  PRESET="$(detect_preset)"
  echo "[serve-preset] Auto-selected preset: ${PRESET}"
fi

PRESET_ARGS=()
export CUDA_DEVICE_ORDER=PCI_BUS_ID

case "${PRESET}" in
  max-context|max-performance|max-features)
    export ZINFER_DRAFT_VOCAB="${ZINFER_DRAFT_VOCAB:-65536}"
    PRESET_ARGS=(
      --preset "${PRESET}"
    )
    ;;
  hua35b_v2_*)
    RECIPE_PATH="${SCRIPT_DIR}/recipes/${PRESET}.json"
    if [[ ! -f "${RECIPE_PATH}" ]]; then
      echo "[serve-preset] ERROR: recipe not found: ${RECIPE_PATH}" >&2
      exit 2
    fi
    export ZINFER_DRAFT_VOCAB="${ZINFER_DRAFT_VOCAB:-65536}"
    PRESET_ARGS=(
      --recipe "${RECIPE_PATH}"
    )
    ;;
  ampere-24g)
    export ZINFER_DENSE_FP8=0
    export ZINFER_PDL=0
    export ZINFER_ATTN_NOCLUSTER=1
    export ZINFER_DRAFT_VOCAB="${ZINFER_DRAFT_VOCAB:-65536}"
    PRESET_ARGS=(
      --kv-dtype sealkv3
      --max-seqs 1
      --max-ctx 131072
      --kv-pool-tokens 131072
      --max-tokens 512
      --spec-mode mtp
    )
    ;;
  ampere-80g)
    export ZINFER_DENSE_FP8=0
    export ZINFER_PDL=0
    export ZINFER_ATTN_NOCLUSTER=1
    export ZINFER_DRAFT_VOCAB="${ZINFER_DRAFT_VOCAB:-65536}"
    PRESET_ARGS=(
      --kv-dtype q8
      --max-seqs 8
      --max-ctx 1048576
      --kv-pool-tokens 1048576
      --max-tokens 1024
      --spec-mode mtp
    )
    ;;
  ada-16g-laptop|laptop)
    export ZINFER_DENSE_FP8=1
    export ZINFER_PDL=0
    export ZINFER_ATTN_NOCLUSTER=1
    export ZINFER_DRAFT_VOCAB="${ZINFER_DRAFT_VOCAB:-65536}"
    PRESET_ARGS=(
      --kv-dtype sealkv3
      --max-seqs 1
      --max-ctx 131072
      --kv-pool-tokens 131072
      --max-tokens 512
      --no-spec-prefixes
      --spec-mode mtp
    )
    ;;
  ada-16g-laptop-1m|laptop-1m)
    export ZINFER_DENSE_FP8=1
    export ZINFER_PDL=0
    export ZINFER_ATTN_NOCLUSTER=1
    export ZINFER_DRAFT_VOCAB="${ZINFER_DRAFT_VOCAB:-65536}"
    PRESET_ARGS=(
      --kv-dtype sealkv2
      --max-seqs 1
      --cpu-ckpts 64
      --max-ctx 1048576
      --kv-pool-tokens 1048576
      --max-tokens 512
      --no-spec-prefixes
      --spec-mode mtp
    )
    ;;
  ada-24g)
    export ZINFER_DENSE_FP8=1
    export ZINFER_PDL=0
    export ZINFER_ATTN_NOCLUSTER=1
    export ZINFER_DRAFT_VOCAB="${ZINFER_DRAFT_VOCAB:-65536}"
    PRESET_ARGS=(
      --kv-dtype sealkv3
      --max-seqs 1
      --max-ctx 1048576
      --kv-pool-tokens 1048576
      --max-tokens 512
      --spec-mode mtp
    )
    ;;
  ada-48g)
    export ZINFER_DENSE_FP8=1
    export ZINFER_PDL=0
    export ZINFER_ATTN_NOCLUSTER=1
    export ZINFER_DRAFT_VOCAB="${ZINFER_DRAFT_VOCAB:-65536}"
    PRESET_ARGS=(
      --kv-dtype sealkv3
      --max-seqs 4
      --max-ctx 1048576
      --kv-pool-tokens 1048576
      --max-tokens 512
      --spec-mode mtp
    )
    ;;
  hopper-80g)
    export ZINFER_DENSE_FP8=1
    export ZINFER_FP8_HC=1
    export ZINFER_PDL=1
    export ZINFER_DRAFT_VOCAB="${ZINFER_DRAFT_VOCAB:-65536}"
    PRESET_ARGS=(
      --kv-dtype sealkv3
      --max-seqs 8
      --max-ctx 1048576
      --kv-pool-tokens 1048576
      --max-tokens 1024
      --spec-mode mtp
    )
    ;;
  blackwell-32g)
    export ZINFER_DENSE_FP8=1
    export ZINFER_PDL=1
    export ZINFER_DRAFT_VOCAB="${ZINFER_DRAFT_VOCAB:-65536}"
    export ZINFER_NCM_HALT_THRESH="${ZINFER_NCM_HALT_THRESH:-1.0}"
    export ZINFER_DEFAULT_THINKING_BUDGET="${ZINFER_DEFAULT_THINKING_BUDGET:-0}"
    PRESET_ARGS=(
      --kv-dtype sealkv3
      --max-seqs 4
      --gpu-ckpts 4
      --cpu-ckpts 128
      --max-ctx 1048576
      --kv-pool-tokens 1048576
      --max-tokens 512
      --prefill-chunk 512
      --spec-mode mtp
    )
    ;;
  *)
    echo "[serve-preset] ERROR: unknown preset '${PRESET}'" >&2
    exit 2
    ;;
esac

echo "[serve-preset] preset=${PRESET} bin=${ZINFER_BIN} fp8=${ZINFER_DENSE_FP8:-0} pdl=${ZINFER_PDL:-auto} nocluster=${ZINFER_ATTN_NOCLUSTER:-0} ncm_halt=${ZINFER_NCM_HALT_THRESH:-1.0}"
exec "${ZINFER_BIN}" serve "${PRESET_ARGS[@]}" "$@"
