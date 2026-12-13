#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "${1:-}" = setup ]; then
    command -v python3.14 >/dev/null || { echo 'Install native ARM64 Python 3.14 and rerun ./demo.sh setup.' >&2; exit 1; }
    if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
        echo 'The verified dependency lock targets native ARM64 macOS.' >&2
        exit 1
    fi
    [ -x .venv/demo/bin/python ] || python3.14 -m venv .venv/demo
    .venv/demo/bin/python -m pip --isolated install --only-binary=:all: -r requirements-demo.txt
    exec .venv/demo/bin/python -m pip check
fi
[ -x .venv/demo/bin/python ] || { echo 'Run ./demo.sh setup first.' >&2; exit 1; }
export GRADIO_ANALYTICS_ENABLED=False HF_HUB_OFFLINE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/.venv/demo/cache/matplotlib"
mkdir -p "$MPLCONFIGDIR"
exec .venv/demo/bin/python -m app.main "$@"
