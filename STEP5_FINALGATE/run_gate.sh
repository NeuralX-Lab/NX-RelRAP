#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
export MODE=gate
exec bash run.sh "$@"
