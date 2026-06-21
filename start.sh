#!/usr/bin/env bash
# Image NHÚNG model — ComfyUI + model nằm sẵn trong /comfyui (không volume).
set -e
cd /comfyui
python3 main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch > /tmp/comfy.log 2>&1 &
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:8188/system_stats >/dev/null 2>&1 && { echo "[start] ComfyUI ready ${i}s"; break; }
  sleep 1
done
exec python3 -u /handler.py
