#!/bin/sh
set -eu
cd "$(dirname "$0")"
command=${1:-help}
if [ "$#" -gt 0 ]; then shift; fi
case "$command" in
  setup)
    if [ -f SHA256SUMS ]; then
      shasum -a 256 -c SHA256SUMS >/dev/null || { echo 'Damaged kit. Re-extract the original ZIP.' >&2; exit 1; }
    fi
    exec ./kth.sh setup "$@" ;;
  check|prepare|pilot|bench|train|status|finish|export)
    [ -x .venv/bin/python ] || { echo 'Run ./v2.sh setup first.' >&2; exit 1; }
    exec .venv/bin/python -m experiments.kth_v2 "$command" "$@" ;;
  *) echo 'Usage: ./v2.sh setup|check|prepare|pilot|bench|train|status|finish|export'; exit 2 ;;
esac
