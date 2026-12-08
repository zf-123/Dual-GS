#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
config="${1:-configs/dtu/scan24.yaml}"
shift "$(( $# > 0 ? 1 : 0 ))"
python launch.py --config "$config" --gpu "${GPU:-0}" --exp_dir "${EXP_DIR:-./exp}" --train --eval "tag=${TAG:-release}" "$@"
