#!/bin/sh
set -eu
cd "$(dirname "$0")"
action=${1:-help}
if [ "$#" -gt 0 ]; then shift; fi
case "$action" in
  pack) exec python3 -m experiments.mnist_kit ;;
  setup)
    free_kib=$(df -Pk . | awk 'END {print $4}')
    if [ "$free_kib" -lt 2097152 ]; then echo 'Setup needs 2 GiB free for wheels and the environment.' >&2; exit 1; fi
    command -v python3.14 >/dev/null || { echo 'Install native CPython 3.14 from python.org (or brew install python@3.14), then rerun setup.' >&2; exit 1; }
    if [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" != arm64 ]; then
      echo 'Use a native arm64 terminal on the training Mac.' >&2; exit 1
    fi
    [ -x .venv/bin/python ] || python3.14 -m venv .venv
    .venv/bin/python -c 'import sys; assert sys.version_info[:2] == (3,14), "Existing .venv needs CPython 3.14"'
    .venv/bin/python -m pip --isolated install --only-binary=:all: --index-url https://pypi.org/simple -r requirements.txt
    .venv/bin/python -m pip check
    exec ./mnist.sh check "$@" ;;
  check|prepare|plan|train|pilot|status|evaluate|export)
    [ -x .venv/bin/python ] || { echo 'Run ./mnist.sh setup first.' >&2; exit 1; }
    .venv/bin/python -c 'from importlib.util import find_spec; import sys; sys.exit(any(find_spec(m) is None for m in ("torch","numpy","matplotlib","PIL")))' || {
      echo 'A required package is missing. Rerun ./mnist.sh setup.' >&2; exit 1
    }
    : "${MPLCONFIGDIR:=$PWD/results/runs/.matplotlib}"
    export MPLCONFIGDIR
    if [ "$action" = check ]; then
      if [ "$#" = 0 ]; then set -- --device mps; fi
      .venv/bin/python experiments/check_environment.py "$@"
    fi
    exec .venv/bin/python -m experiments.mnist "$action" "$@" ;;
  *) echo 'Usage: ./mnist.sh pack|setup|check|prepare|plan|pilot|train|status|evaluate|export [--device mps|cpu]'; exit 2 ;;
esac
