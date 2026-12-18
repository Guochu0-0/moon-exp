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
bridge=$(mktemp -d "$ipc_root/git.XXXXXXXX")
export E71_GIT_SOCKET="$bridge/socket"
ln -s -- "$PWD/runs/E71/code/native_git.py" "$bridge/git"
/opt/envs/wb/bin/python runs/E71/code/native_git.py &
git_service=$!
trap 'kill "$git_service" 2>/dev/null || true; wait "$git_service" 2>/dev/null || true; rm -f -- "$E71_GIT_SOCKET" "$bridge/git"; rmdir -- "$bridge"' EXIT
for ((attempt=0; attempt<50; attempt++)); do
    if [[ -S "$E71_GIT_SOCKET" ]]; then break; fi
    sleep 0.1
done
test -S "$E71_GIT_SOCKET"
export PATH="$bridge:$PATH"
export LD_LIBRARY_PATH="$ipc_root/tools/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PROOT_TMP_DIR="$ipc_root/tmp"
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 MOON_GIT_TIMEOUT=300
printf "%s 160 E71 training uses private local IPC and native Git checks\n" "$(date -Is)"
"$ipc_root/tools/usr/bin/proot" -b "$ipc_root/shm:/dev/shm" \
    /opt/envs/loftr/bin/python runs/E71/code/queue.py 160 train
