#!/bin/bash
set -euo pipefail
SRC="$HOME/UnnamedAIProject/checkpoints"
DEST="$HOME/backups/UAIP/checkpoints"
mkdir -p "$DEST"
rsync -a --progress "$SRC/" "$DEST/"
echo "Backed up checkpoints -> $DEST"