#!/usr/bin/env bash
set -euo pipefail

DEST="${1:-data/shakespeare}"
URL="https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUT="$DEST/input.txt"

mkdir -p "$DEST"

if [ -f "$OUT" ]; then
  echo "already exists: $OUT"
else
  echo "downloading tinyshakespeare input.txt ..."
  curl -fsSL "$URL" -o "$OUT"
fi

ls -lh "$OUT"
