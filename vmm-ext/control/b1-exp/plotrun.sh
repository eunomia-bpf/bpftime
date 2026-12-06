#!/usr/bin/env bash
# Draw B-1 figures for a result dir (installs matplotlib on first use).
python3 -c 'import matplotlib' 2>/dev/null || sudo apt-get install -y -qq python3-matplotlib >/dev/null
python3 "$(dirname "$0")/plot.py" "${1:?usage: plotrun.sh <OUT dir>}"
