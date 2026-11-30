#!/bin/sh
# One-time setup on Mac/Linux: makes app/.venv and installs requirements.txt. Safe to re-run.
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
echo
echo "Setup done. Try:  ./run.sh --port fake live"
