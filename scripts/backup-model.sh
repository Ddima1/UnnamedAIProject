#!/bin/bash
# backup-model.sh -- copy the training outputs to ~/backups/UAIP/ with rsync.
#   ./scripts/backup-model.sh
# Backs up whichever of these exist: the SFT and GRPO checkpoints and the two finished
# adapters. Each goes to ~/backups/UAIP/<name>/ (SFT checkpoints stay in .../checkpoints,
# where earlier backups went). rsync only copies what changed, so re-running is cheap.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARTIFACTS="$(cd "$SCRIPT_DIR/.." && pwd)/artifacts"   # repo root from this script's location
DEST_ROOT="$HOME/backups/UAIP"

copied=0
for name in checkpoints grpo_checkpoints final_adapter grpo_adapter; do
    src="$ARTIFACTS/$name"
    if [[ ! -d "$src" ]]; then
        echo "[skip] $name: not found"
        continue
    fi
    mkdir -p "$DEST_ROOT/$name"
    rsync -a --progress "$src/" "$DEST_ROOT/$name/"
    echo "Backed up $name -> $DEST_ROOT/$name"
    copied=$((copied + 1))
done

if [[ "$copied" -eq 0 ]]; then
    echo "Nothing to back up: no checkpoints or adapters in $ARTIFACTS" >&2
    exit 1
fi
