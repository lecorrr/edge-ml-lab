#!/usr/bin/env bash
# Puts esp-tflite-micro, at the version the firmware pins, into DEST for the host build.
# The version comes from firmware/esp32s3/main/idf_component.yml; the commit below checks it.
set -euo pipefail

dest="${1:?usage: fetch_tflm.sh DEST}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
manifest="$here/../esp32s3/main/idf_component.yml"
version="$(sed -n 's|^ *espressif/esp-tflite-micro: *"==\([0-9.]*\)".*|\1|p' "$manifest")"
expected_commit="131773e66a9860ae88a32bde952676af4615f338"  # tag v1.4.4

if [ "$version" != "1.4.4" ]; then
  echo "fetch_tflm.sh: $manifest pins esp-tflite-micro '$version'; update expected_commit" >&2
  exit 1
fi
if [ -d "$dest/.git" ] && [ "$(git -C "$dest" rev-parse HEAD)" = "$expected_commit" ]; then
  echo "$dest: esp-tflite-micro v$version already there"
  exit 0
fi
rm -rf "$dest.part"
git clone --quiet --depth 1 --branch "v$version" \
  https://github.com/espressif/esp-tflite-micro.git "$dest.part"
actual="$(git -C "$dest.part" rev-parse HEAD)"
if [ "$actual" != "$expected_commit" ]; then
  echo "fetch_tflm.sh: tag v$version is $actual, expected $expected_commit" >&2
  exit 1
fi
rm -rf "$dest"
mv "$dest.part" "$dest"
echo "$dest: esp-tflite-micro v$version ($expected_commit)"
