#!/usr/bin/env bash
# Use the same per-rank file-backed IPC as E71 on 160's local disk.
# The launcher expects Ubuntu's proot and libtalloc2 packages unpacked under tools/.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
ipc_root=$(realpath -e -- "$1")
case "$ipc_root" in
    /tmp/ygc-e68-ipc.*) ;;
    *) printf "Expected the E68 IPC directory under /tmp\n" >&2; exit 2 ;;
esac
test -d "$ipc_root/shm"
test -d "$ipc_root/tmp"
test -x "$ipc_root/tools/usr/bin/proot"
bridge=$(mktemp -d "$ipc_root/git.XXXXXXXX")
export E68_GIT_SOCKET="$bridge/socket"
ln -s -- "$PWD/runs/E68/code/native_git.py" "$bridge/git"
/opt/envs/wb/bin/python runs/E68/code/native_git.py &
git_service=$!
trap 'kill "$git_service" 2>/dev/null || true; wait "$git_service" 2>/dev/null || true; rm -f -- "$E68_GIT_SOCKET" "$bridge/git"; rmdir -- "$bridge"' EXIT
for ((attempt=0; attempt<50; attempt++)); do
    if [[ -S "$E68_GIT_SOCKET" ]]; then break; fi
    sleep 0.1
done
test -S "$E68_GIT_SOCKET"
export E68_LOCAL_IPC="$ipc_root" E68_NATIVE_GIT_PATH="$bridge"
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 MOON_GIT_TIMEOUT=300
printf "%s 160 E68 training runs torchrun natively, with one IPC tracer per rank\n" "$(date -Is)"
/opt/envs/loftr/bin/python -m runs.E68.code.queue 160
