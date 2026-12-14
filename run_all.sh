#!/bin/sh
# Re-runs everything behind the numbers and figures of the paper (about 20 minutes).
# Requires Python 3 with numpy, scipy and matplotlib.
set -e
cd "$(dirname "$0")"
exec python3 main.py "$@"
