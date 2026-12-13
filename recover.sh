#!/bin/sh
set -eu
if [ "$#" -lt 2 ]; then
    echo "Usage: ./recover.sh /path/to/original/kth-v2 verify-recovery|train|status|export|finish [--budget N]" >&2
    exit 2
fi
original=$(cd "$1" && pwd -P)
shift
cd "$(dirname "$0")"
[ -x "$original/.venv/bin/python" ] || { echo "Expected the original kit with its working .venv at $original" >&2; exit 1; }
case "$1" in
    verify-recovery|train|status|export|finish) ;;
    *) echo "Unknown recovery command: $1" >&2; exit 2 ;;
esac
if [ -f SHA256SUMS ]; then shasum -a 256 -c SHA256SUMS >/dev/null; fi
exec "$original/.venv/bin/python" -m experiments.kth_v2 "$@" --recover-kit "$original"
