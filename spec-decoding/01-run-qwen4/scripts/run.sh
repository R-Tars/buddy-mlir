#!/bin/sh
# Run buddy-cli on the A100 cores of the K3.
cd "$HOME/qwen4" || exit 1
if pgrep -x buddy-cli > /dev/null; then echo "buddy-cli is running" >&2; exit 1; fi
./verify-payload.sh || exit 1
free -m | awk '/^Mem:/ { if ($2-$7 > 1536) exit 1 }' || exit 1
df -PB1 . | awk 'NR==2 { if ($4 < 20000000000) exit 1 }' || exit 1
export TMPDIR="$HOME/qwen4/tmp"
export BUDDY_RAX_PAYLOAD_DIR="$HOME/qwen4/rax_payload"
# Out of memory: the kernel ends this process first, not sshd
echo 1000 > /proc/self/oom_score_adj || exit 1
echo 0 > /proc/set_ai_thread || exit 1
exec ./buddy-cli --model qwen4_moe.rax "$@"
