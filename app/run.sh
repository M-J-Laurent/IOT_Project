#!/bin/sh
# Runs the app with its own venv, no activation needed:  ./run.sh live     ./run.sh --port fake live --fingers trained
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/python ] || { echo "No app/.venv yet. Run ./setup.sh first."; exit 1; }
exec .venv/bin/python glovesense.py "$@"
