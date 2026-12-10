#!/bin/sh
# Official model files for the revision recorded in vendor/tinyasr/UPSTREAM.
set -eu

manifest() {
    cat <<'MODELS'
ar ar.tzf.gz 5fe1ead077de58c3ad899b9ca8f25bf64797872ca8f8a380d41a8ed927e8cbb4
en-es-it-pt en-es-it-pt.tzf.gz 7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20
en-fa en-fa.tzf.gz 026ec5da9f9eede7619f2c18e1fe2766a389dd6368f998572d2edc7cb9e36411
en-km en-km.tzf.gz 3c967ecf85208ef859f8610084df306b844f01a82f072aeda1413f960774d590
en-ru-uk en-ru-uk.tzf.gz 5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53
fr-de fr-de.tzf.gz bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226
hi-mr-ur hi-mr-ur.tzf.gz 5f537351717b1770462a9d5b5c073e02a8f861b7610afcf517f7b7127cff3840
id-ms id-ms.tzf.gz 6182c427226c7ac59e92690fb86cde8414eba8ecb41af1d048bfb19d0e552756
silero_vad silero_vad.onnx.gz 4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13
tr-az tr-az.tzf.gz 84120b4649fa4d0d44888ef149d03cac9e4cdfd895d3dd17739f07cc63c85f67
uz uz.tzf.gz 525696fb30a35ca5adb5615faec55553f451b9c2aa5401b33fa15bec2ae833b6
zh zh.tzf.gz 5c381dab6ed388ac485c957835e3fe0d67edaebf00c98163b0666dabab478eea
MODELS
}

case "${1:-}" in
    -h|--help)
        printf '%s\n' 'Usage: download-tinyasr-model.sh [MODEL_ID [DIRECTORY]]' \
            '       download-tinyasr-model.sh --list' \
            'Defaults: ar and ./tinyasr-models. Each model includes its language definitions.'
        exit 0
        ;;
    --list)
        manifest | awk '$1 != "silero_vad" {print $1}'
        exit 0
        ;;
esac
if [ "$#" -gt 2 ]; then
    printf '%s\n' 'Use --help for usage.' >&2
    exit 2
fi
model=${1:-ar}
directory=${2:-tinyasr-models}
if [ "$model" = silero_vad ] || ! manifest | awk -v model="$model" '$1 == model { found = 1 } END { exit !found }'; then
    printf 'Unknown TinyASR model %s. Use --list for model IDs.\n' "$model" >&2
    exit 2
fi
case "$directory" in
    /*) ;;
    *) directory="./$directory" ;;
esac
mkdir -p "$directory"
command -v curl >/dev/null 2>&1 || { printf '%s\n' 'Install curl to download TinyASR models.' >&2; exit 1; }
if command -v sha256sum >/dev/null 2>&1; then
    digest() { sha256sum < "$1" | awk '{print $1}'; }
elif command -v shasum >/dev/null 2>&1; then
    digest() { shasum -a 256 < "$1" | awk '{print $1}'; }
else
    printf '%s\n' 'Install sha256sum or shasum to verify TinyASR models.' >&2
    exit 1
fi

base=https://raw.githubusercontent.com/dkaraush/tinyasr/979d2682ddc14cf88ddedf9e661049765f239143/models
tmp=
trap 'if [ -n "$tmp" ]; then rm -f "$tmp"; fi' EXIT
trap 'exit 1' HUP INT TERM

download() {
    output="$directory/$1"
    if [ -f "$output" ] && [ "$(digest "$output")" = "$2" ]; then
        printf 'Verified existing %s\n' "$output"
        return
    fi
    tmp=$(mktemp "$directory/.tinyasr-model.XXXXXXXX")
    curl --fail --show-error --location --retry 2 --proto '=https' --proto-redir '=https' \
        --output "$tmp" "$base/$1"
    if [ "$(digest "$tmp")" != "$2" ]; then
        printf 'SHA-256 verification failed for %s\n' "$1" >&2
        exit 1
    fi
    mv -f "$tmp" "$output"
    tmp=
    printf 'Downloaded and verified %s\n' "$output"
}

for id in "$model" silero_vad; do
    entry=$(manifest | awk -v model="$id" '$1 == model {print $2, $3}')
    filename=${entry%% *}
    checksum=${entry#* }
    download "$filename" "$checksum"
done
