#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # 🟢
SRC="$(cd "$SCRIPT_DIR/.." && pwd)/artifacts/checkpoints"   # 🟢 repo root from this script's location (was $HOME/UnnamedAIProject)
DEST="$HOME/backups/UAIP/checkpoints"
mkdir -p "$DEST"
rsync -a --progress "$SRC/" "$DEST/"
echo "Backed up checkpoints -> $DEST"