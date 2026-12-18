#!/usr/bin/env bash
# Run E71 training with file-backed IPC in a private directory on 160's local disk.
# The launcher expects Ubuntu's proot and libtalloc2 packages unpacked under tools/.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
ipc_root=$(realpath -e -- "$1")
case "$ipc_root" in
    /tmp/ygc-e71-ipc.*) ;;
    *) printf "Expected the E71 IPC directory under /tmp\n" >&2; exit 2 ;;
esac
test -d "$ipc_root/shm"
test -d "$ipc_root/tmp"
export LD_LIBRARY_PATH="$ipc_root/tools/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PROOT_TMP_DIR="$ipc_root/tmp"
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 MOON_GIT_TIMEOUT=180
printf "%s 160 E71 training uses private local IPC\n" "$(date -Is)"
exec "$ipc_root/tools/usr/bin/proot" -b "$ipc_root/shm:/dev/shm" \
    /opt/envs/loftr/bin/python runs/E71/code/queue.py 160 train
