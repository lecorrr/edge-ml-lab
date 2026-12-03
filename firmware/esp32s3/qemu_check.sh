#!/usr/bin/env bash
# Builds the QEMU variant, boots it and fails unless the replay check passes.
# Needs ESP-IDF's environment and its QEMU: python "$IDF_PATH/tools/idf_tools.py" install qemu-xtensa
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

build="build-qemu"
config=(-B "$build" -D SDKCONFIG="$build/sdkconfig" -D SDKCONFIG_DEFAULTS="sdkconfig.defaults;sdkconfig.qemu")
idf.py "${config[@]}" set-target esp32s3
idf.py "${config[@]}" build

log="$build/qemu.log"
status=0
timeout 900 idf.py "${config[@]}" qemu --qemu-extra-args="-no-reboot" < /dev/null > "$log" 2>&1 || status=$?
grep -a "edgeml" "$log" || true
if ! grep -aq "edgeml: replay PASS" "$log"; then
  echo "qemu_check.sh: no PASS from the replay check (exit $status); the whole log follows" >&2
  cat "$log" >&2
  exit 1
fi
