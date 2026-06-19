#!/usr/bin/env bash
set -e
ROOT=${1:-DATA_ROOT}
mkdir -p "$ROOT/capslpdb"
aws s3 sync --no-sign-request s3://physionet-open/capslpdb/1.0.0 "$ROOT/capslpdb/1.0.0"
