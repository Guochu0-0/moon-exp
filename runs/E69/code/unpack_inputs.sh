#!/usr/bin/env bash
set -euo pipefail

data=/remote-home/xufang/YGC/dataset/PSC6K
python=/opt/envs/wb/bin/python

case "${1:?pass annotations or images}" in
    annotations)
        "$python" - "$data" <<'PY'
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys

root = Path(sys.argv[1])
source = root / "PSC6K.zip"
with source.open("rb") as handle:
    if file_digest(handle, "md5").hexdigest() != "6101ea32f9aeaf5796f8d5f126d055f4":
        raise ValueError("PSC6K.zip does not match the official S3 ETag")

target = root / "annotations"
if target.exists():
    print(f"Existing: {target}")
    sys.exit(0)

with TemporaryDirectory(dir=root, prefix=".annotations-") as temp, ZipFile(source) as archive:
    stage = Path(temp) / "annotations"
    stage.mkdir()
    for split in ("train", "test"):
        for layout in ("ps", "st"):
            name = f"{split}_pairs_{layout}.csv"
            member, = (path for path in archive.namelist() if Path(path).name == name)
            (stage / name).write_bytes(archive.read(member))
    stage.rename(target)
    print(f"Published: {target}")
PY
        ;;
    images)
        target="$data/sketchy"
        render="$target/rendered_256x256"
        if [[ -d "$target" ]]; then
            # The initial extraction had the archive's bare 256x256 root.
            if [[ -d "$target/256x256" && ! -e "$render/256x256" ]]; then
                mkdir -p "$render"
                mv -T --no-clobber "$target/256x256" "$render/256x256"
            fi
            [[ -d "$render/256x256" ]]
            chmod --reference="$data" "$target"
            printf 'Existing: %s\n' "$target"
            exit 0
        fi
        tool=$(mktemp -d)
        trap 'rm -f -- "$tool/7zz" "$tool/7zz.tar.xz"; rmdir -- "$tool"' EXIT
        curl --fail --show-error --silent --location --connect-timeout 15 --max-time 120 \
            --proxy socks5h://127.0.0.1:11080 --noproxy '' \
            --output "$tool/7zz.tar.xz" 'https://www.7-zip.org/a/7z2501-linux-x64.tar.xz'
        tar -xJf "$tool/7zz.tar.xz" -C "$tool" 7zz
        stage=$(mktemp -d "$data/.sketchy-XXXXXX")
        # The official CSV paths include rendered_256x256 above the archive's root.
        printf 'Extracting official 7z archive to %s/rendered_256x256\n' "$stage"
        "$tool/7zz" x -mmt=2 -bb0 -bsp0 -o"$stage/rendered_256x256" -- "$data/rendered_256x256.7z"
        [[ -d "$stage/rendered_256x256/256x256" ]]
        chmod --reference="$data" "$stage"
        mv -T --no-clobber "$stage" "$target"
        [[ ! -e "$stage" ]]
        printf 'Published: %s\n' "$target"
        ;;
    *) printf 'Unknown archive group: %s\n' "$1" >&2; exit 2 ;;
esac
