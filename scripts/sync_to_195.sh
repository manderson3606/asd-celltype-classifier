#!/usr/bin/env bash
set -euo pipefail

REMOTE="${1:-matta@192.168.1.195}"
REMOTE_DIR="/home/matta/projects/asd-celltype-classifier"
LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "Syncing $LOCAL_DIR -> $REMOTE:$REMOTE_DIR"
rsync -avz --delete \
  --exclude '.git/' \
  --exclude '.venv/' \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  --exclude '*.pyc' \
  --exclude '.DS_Store' \
  --exclude '/data/' \
  --exclude 'reports/' \
  --exclude '*.egg-info/' \
  "$LOCAL_DIR/" "$REMOTE:$REMOTE_DIR/"
