#!/usr/bin/env bash
# VisionTrack AI launcher — always runs from the project folder so the bundled
# model, sample clip and config are found regardless of the current directory.
set -euo pipefail
cd "$(dirname "$0")"
exec .venv/bin/python main.py "$@"
