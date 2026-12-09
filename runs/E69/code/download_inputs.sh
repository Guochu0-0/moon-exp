#!/usr/bin/env bash
set -euo pipefail

root=/remote-home/xufang/YGC
data="$root/dataset/PSC6K"
checkpoints="$root/weights/torch_home/hub/checkpoints"
mkdir -p "$data" "$checkpoints"

download() {
    local target=$1 bytes=$2 proxy=$3 url=$4
    if [[ -e "$target" ]]; then
        [[ $(stat -c %s -- "$target") == "$bytes" ]]
        printf 'Existing: %s (%s bytes)\n' "$target" "$bytes"
        return
    fi

    local partial="$target.cmrw-328.part"
    if [[ ! -f "$partial" || $(stat -c %s -- "$partial") != "$bytes" ]]; then
        curl --fail --show-error --location --retry 2 --retry-delay 5 \
            --connect-timeout 15 --max-time 7200 --speed-limit 8192 --speed-time 120 \
            --proxy "$proxy" --noproxy '' --continue-at - --output "$partial" "$url"
    fi
    [[ $(stat -c %s -- "$partial") == "$bytes" ]]
    ln -- "$partial" "$target"
    rm -- "$partial"
    printf 'Downloaded: %s (%s bytes)\n' "$target" "$bytes"
}

case "${1:?pass small or images}" in
    small)
        download "$data/PSC6K.zip" 9749252 socks5h://127.0.0.1:11080 \
            https://photo-sketch-correspondence-6k.s3.amazonaws.com/PSC6K.zip
        download "$checkpoints/dinov2_vits14_pretrain.pth" 88283115 socks5h://127.0.0.1:11080 \
            https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
        ;;
    images)
        download "$data/rendered_256x256.7z" 3624446549 http://127.0.0.1:17890 \
            'https://drive.usercontent.google.com/download?id=1z4--ToTXYb0-2cLuUWPYM5m7ST7Ob3Ck&export=download&confirm=t'
        ;;
    *) printf 'Unknown download group: %s\n' "$1" >&2; exit 2 ;;
esac
