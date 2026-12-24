#!/usr/bin/env sh
# Cross-platform POSIX launcher for Linux (delegates directly to suiai.py)
exec python3 "$(dirname "$0")/suiai.py" "$@"
