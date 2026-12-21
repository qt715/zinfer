#!/usr/bin/env bash
# Sync zinfer source to the RTX 4090 Mobile (sm_89, 16 GiB) laptop, compile a native sm_89
# binary, and install a user systemd service (zinfer-hua35b-laptop.service).
#
# Usage:
#   ./deploy/deploy-laptop.sh [ssh-host=laptop] [remote-dir=~/zinfer] [--sync-bundle <local_16gb_bundle>]
set -euo pipefail

HOST="${1:-laptop}"
REMOTE_DIR="${2:-~/zinfer}"
SYNC_BUNDLE=""
if [[ "${3:-}" == "--sync-bundle" && -n "${4:-}" ]]; then
  SYNC_BUNDLE="$4"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ZINFER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "[1/4] Checking SSH + RTX 4090M GPU on ${HOST}..."
ssh -o BatchMode=yes -o ConnectTimeout=8 "${HOST}" \
  "hostname && nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free --format=csv,noheader"

echo "[2/4] Syncing zinfer source to ${HOST}:${REMOTE_DIR}..."
ssh "${HOST}" "mkdir -p ${REMOTE_DIR} ~/.local/bin ~/.config/systemd/user"
rsync -az --delete \
  --exclude 'target/' \
  --exclude '.git/' \
  "${ZINFER_DIR}/" "${HOST}:${REMOTE_DIR}/"

echo "[3/4] Compiling native Ada (sm_89) release binary on ${HOST}..."
ssh "${HOST}" "bash -lc '
  set -euo pipefail
  cd ${REMOTE_DIR}
  chmod +x deploy/*.sh
  ZINFER_CUDA_ARCH=ada cargo build --release
  install -m 0755 target/release/zinfer ~/.local/bin/zinfer
  ~/.local/bin/zinfer --version
'"

if [[ -n "${SYNC_BUNDLE}" ]]; then
  BNAME="$(basename "${SYNC_BUNDLE}")"
  echo "[3b/4] Syncing 16 GiB zinfer bundle (${BNAME}) to ${HOST}:~/models/${BNAME}..."
  ssh "${HOST}" "mkdir -p ~/models/${BNAME}"
  rsync -avz --copy-links --progress "${SYNC_BUNDLE}/" "${HOST}:~/models/${BNAME}/"
fi

echo "[4/4] Installing systemd user service zinfer-hua35b-laptop.service on ${HOST}..."
ssh "${HOST}" "bash -lc '
  cat > ~/.config/systemd/user/zinfer-hua35b-laptop.service <<\"EOF\"
[Unit]
Description=zinfer Hua-35B Ada Laptop (RTX 4090M 16 GiB, sm_89 FP8 + SealKV-3)
After=network-online.target

[Service]
Type=simple
WorkingDirectory=%h/zinfer
Environment=CUDA_DEVICE_ORDER=PCI_BUS_ID
Environment=CUDA_VISIBLE_DEVICES=0
Environment=ZINFER_BIN=%h/.local/bin/zinfer
Environment=ZINFER_BUNDLE=%h/models/Hua-35B-16gb-zinfer
ExecStart=%h/zinfer/deploy/serve-preset.sh ada-16g-laptop \
  --bundle %h/models/Hua-35B-16gb-zinfer \
  --host 0.0.0.0 \
  --port 8089 \
  --model-name Hua-35B-Laptop
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
  systemctl --user daemon-reload
'"

echo "[done] zinfer (sm_89 native) ready on ${HOST}!"
echo "       Binary:  ~/.local/bin/zinfer"
echo "       Launcher: ${REMOTE_DIR}/deploy/serve-preset.sh ada-16g-laptop --bundle <DIR> --port 8089"
echo "       Service:  systemctl --user start zinfer-hua35b-laptop.service (after placing a 12GB/16GB bundle at ~/models/Hua-35B-16gb-zinfer)"
