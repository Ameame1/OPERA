#!/usr/bin/env bash
# Run the pinned inference policy from any directory.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd -P)"
export PYTHONPATH="$root/src" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export NO_PROXY="localhost,127.0.0.1,::1${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
exec "${PYTHON:-python}" -P -B -m opera.inference "$@"
