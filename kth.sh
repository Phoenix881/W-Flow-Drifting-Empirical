#!/bin/sh
set -eu
cd "$(dirname "$0")"
action=${1:-help}
if [ "$#" -gt 0 ]; then shift; fi
case "$action" in
  pack) exec python3 -m experiments.kth_kit ;;
  setup)
    command -v python3.14 >/dev/null || { echo 'Install native CPython 3.14 (python.org or brew install python@3.14) and rerun setup.' >&2; exit 1; }
    [ "$(uname -m)" = arm64 ] || { echo 'Use a native ARM64 terminal on Apple Silicon.' >&2; exit 1; }
    [ "$(df -Pk . | awk 'END{print $4}')" -ge 5242880 ] || { echo 'Setup needs 5 GiB free.' >&2; exit 1; }
    [ -x .venv/bin/python ] || python3.14 -m venv .venv
    .venv/bin/python -c 'import sys; assert sys.version_info[:2] == (3,14), "Use a native Python 3.14 virtual environment"'
    .venv/bin/python -m pip --isolated install --only-binary=:all: --index-url https://pypi.org/simple -r configs/kth-requirements.txt
    .venv/bin/python -m pip check
    exec ./kth.sh check "$@" ;;
  check|prepare|plan|pilot|benchmark|train|evaluate|export|status)
    [ -x .venv/bin/python ] || { echo 'Run ./kth.sh setup first.' >&2; exit 1; }
    .venv/bin/python -c 'from importlib.util import find_spec; import sys; sys.exit(any(find_spec(k) is None for k in ("torch","numpy","PIL","imageio_ffmpeg")))' || {
      echo 'Missing project dependencies. Run ./kth.sh setup.' >&2; exit 1
    }
    exec .venv/bin/python -m experiments.kth "$action" "$@" ;;
  *) echo 'Usage: ./kth.sh setup|check|prepare|plan|pilot|benchmark|train|status|evaluate|export|pack'; exit 2 ;;
esac
