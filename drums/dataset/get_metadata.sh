#!/bin/sh
set -eu
B="https://huggingface.co/datasets/XayahHina/nerf_synthetic/resolve/b7e3565dc1c788adb81624aff73b4a989e88b1f1/nerf_synthetic.zip"
C="pablovela5620/nerf-synthetic-mirror"
REV="23e7eaa65ff836405329c7b6b4a34afaeb3a70e2"
curl -fsSL --retry 2 -r -1048576 --max-filesize 1048576 "$B" -o XayahHina.tail
curl -fsSL --retry 2 "https://huggingface.co/api/datasets/$C/tree/$REV/drums?recursive=true" -o mirror.json
curl -fsSL --retry 2 "https://huggingface.co/datasets/$C/resolve/$REV/README.txt" -o README.txt
