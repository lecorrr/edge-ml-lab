#!/usr/bin/env bash
# Clones TensorFlow Lite Micro, CMSIS-NN and FlatBuffers into DEST at the commits this build was
# checked with, checking each commit. CMSIS-NN and FlatBuffers are the versions this TFLM commit
# pins in its own download scripts.
set -euo pipefail

dest="${1:?usage: fetch_deps.sh DEST}"
mkdir -p "$dest"

fetch() {
  local name="$1" url="$2" commit="$3"
  local dir="$dest/$name"
  if [ -d "$dir/.git" ] && [ "$(git -C "$dir" rev-parse HEAD)" = "$commit" ]; then
    echo "$dir: already at ${commit:0:12}"
    return
  fi
  rm -rf "$dir.part"
  git init --quiet "$dir.part"
  git -C "$dir.part" fetch --quiet --depth 1 "$url" "$commit"
  git -C "$dir.part" -c advice.detachedHead=false checkout --quiet FETCH_HEAD
  local actual
  actual="$(git -C "$dir.part" rev-parse HEAD)"
  if [ "$actual" != "$commit" ]; then
    echo "fetch_deps.sh: $name is at $actual, expected $commit" >&2
    exit 1
  fi
  rm -rf "$dir"
  mv "$dir.part" "$dir"
  echo "$dir: ${commit:0:12}"
}

fetch tflite-micro https://github.com/tensorflow/tflite-micro.git \
  ad2bff0afea6fe5364f03a87516cff1724bc7572  # main, 2026-12-08
fetch CMSIS-NN https://github.com/ARM-software/CMSIS-NN.git \
  773c0ca2cb7ea7f04199837dbbfcbc042594f1e8  # TFLM's ext_libs/cmsis_nn_download.sh
fetch flatbuffers https://github.com/google/flatbuffers.git \
  187240970746d00bbd26b0f5873ed54d2477f9f3  # tag v25.9.23, TFLM's download_dependencies.py
