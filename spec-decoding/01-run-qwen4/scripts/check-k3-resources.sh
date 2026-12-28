#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/qwen4"
minimum_disk_bytes=$1
if pgrep -a -x buddy-cli; then
    printf 'Another buddy-cli is active.\n' >&2
    exit 1
fi
mount_options=$(findmnt -n -o OPTIONS --target "$PWD")
[[ ",$mount_options," == *,rw,* ]]
free -m | awk '/^Mem:/ {print; if ($2-$7 > 1536) exit 1}'
df -PB1 . | awk -v minimum="$minimum_disk_bytes" 'NR==2 {print; if ($4 < minimum) exit 1}'
who
ps -eo user,pid,pcpu,pmem,rss,comm --sort=-rss | awk 'NR <= 12'
