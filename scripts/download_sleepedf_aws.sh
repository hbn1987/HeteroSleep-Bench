#!/usr/bin/env bash
set -e
ROOT=${1:-DATA_ROOT}
mkdir -p "$ROOT/sleep-edfx"
aws s3 sync --no-sign-request s3://physionet-open/sleep-edfx/1.0.0 "$ROOT/sleep-edfx/1.0.0"
