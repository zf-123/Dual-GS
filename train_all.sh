#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
dataset="${1:-dtu}"
case "$dataset" in dtu|mipnerf360|tnt|db|thin) ;; *) echo "Unknown dataset: $dataset" >&2; exit 2 ;; esac
for config in "configs/$dataset/"*.yaml; do
    scene="$(basename "$config" .yaml)"
    TAG="${TAG_PREFIX:-release}_${scene}" bash train.sh "$config"
done
