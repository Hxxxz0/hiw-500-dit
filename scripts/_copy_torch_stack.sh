#!/usr/bin/env bash
# Replace the new venv's cu130 torch stack with molmoact2's working cu128 stack via
# hardlinks (same filesystem). mv-aside is instant; hardlink-copy is fast; the slow
# delete of the old cu130 dirs runs in the background.
set -uo pipefail
M=/mnt/workspace/Jensen/project/molmoact2/.venv/lib/python3.12/site-packages
N=/mnt/workspace/Jensen/project/hiw500-dit/.venv/lib/python3.12/site-packages
PY=/mnt/workspace/Jensen/project/hiw500-dit/.venv/bin/python
PKGS="torch torchvision torchcodec triton nvidia functorch"

echo "[$(date +%T)] mv old dirs aside"
for p in $PKGS; do [ -e "$N/$p" ] && mv "$N/$p" "$N/.old_$p" 2>/dev/null || true; done

echo "[$(date +%T)] remove old dist-info (cu130/2.13/2.28)"
rm -rf $N/torch-2.13*.dist-info $N/torchvision-0.28*.dist-info $N/triton-3.7*.dist-info \
       $N/nvidia_*cu13*.dist-info 2>/dev/null || true

echo "[$(date +%T)] hardlink-copy new stack from molmoact2"
for p in $PKGS; do [ -e "$M/$p" ] && cp -al "$M/$p" "$N/$p"; done
for d in $M/torch-*.dist-info $M/torchvision-*.dist-info $M/torchcodec-*.dist-info \
         $M/triton-*.dist-info $M/nvidia_*.dist-info $M/functorch-*.dist-info; do
  [ -e "$d" ] && cp -a "$d" "$N/"
done

echo "[$(date +%T)] verify"
$PY -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'ndev',torch.cuda.device_count() if torch.cuda.is_available() else 0)"
echo "[$(date +%T)] COPY_DONE"

echo "[$(date +%T)] deleting old dirs in background"
rm -rf $N/.old_* &
