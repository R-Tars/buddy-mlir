#!/usr/bin/env bash
set -euo pipefail
board=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec python3 -B "$board/bin-021/queue/chat-k3.py" "$@"
