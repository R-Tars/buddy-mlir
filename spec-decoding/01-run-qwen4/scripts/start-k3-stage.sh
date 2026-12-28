#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/qwen4"
stage=$1
shift
case "$stage" in
    extract)
        ./check-k3-resources.sh 65000000000
        cache_key=$(./payload-cache-key qwen4_moe.rax)
        case "$cache_key" in ''|*[!0-9]*) exit 2 ;; esac
        payload_dir="rax_payload/$cache_key"
        test -d rax_payload && test ! -L rax_payload
        mkdir -p -- "$payload_dir"
        test -d "$payload_dir" && test ! -L "$payload_dir"
        while IFS=$'\t' read -r _ name; do
            test ! -L "$payload_dir/$name" && test ! -L "$payload_dir/$name.tmp"
        done < payload-files.tsv
        ;;
    smoke|smoke-isa|think|timing|profile|bench)
        ./check-k3-resources.sh 20000000000
        ./verify-payload.sh
        ;;
    *) exit 2 ;;
esac
if ! [ -e "control/001-$stage.exit" ] && [ -s "control/001-$stage.pid" ] &&
    kill -0 "$(cat "control/001-$stage.pid")" 2>/dev/null; then
    printf 'Stage %s is already active.\n' "$stage" >&2
    exit 1
fi
exec 9>"control/001-$stage.lock"
flock -n 9
rm -f -- "control/001-$stage.exit"
printf '%s\n' "$$" > "control/001-$stage.pid"
status=0
case "$stage" in
    extract)
        python3 extract_rax.py qwen4_moe.rax "$payload_dir" 40 > logs/extract.log 2>&1 || status=$?
        ;;
    smoke)
        ./run.sh --prompt '用三句话介绍一下 RISC-V。' --max-tokens 200 > logs/smoke.out 2> logs/smoke.err || status=$?
        ;;
    smoke-isa)
        ./run.sh --prompt 'RISC-V 是一种开放的指令集架构。用三句话介绍它的开放性、用途和应用场景。' --max-tokens 200 > logs/smoke-isa.out 2> logs/smoke-isa.err || status=$?
        ;;
    think)
        BUDDY_QWEN4_REASONING=low ./run.sh --prompt '17 乘以 23 等于多少？' --max-tokens 600 > logs/think.out 2> logs/think.err || status=$?
        ;;
    timing)
        BUDDY_QWEN4_TIMING=1 ./run.sh --prompt '用三句话介绍一下 RISC-V。' --max-tokens 200 > logs/timing.out 2> logs/timing.err || status=$?
        ;;
    profile)
        BUDDY_THREAD_POOL_PROFILE=1 ./run.sh --prompt '用三句话介绍一下 RISC-V。' --max-tokens 200 > logs/profile.out 2> logs/profile.err || status=$?
        ;;
    bench)
        ./bench.sh "$1" > logs/bench.log 2>&1 || status=$?
        ;;
esac
printf '%s\n' "$status" > "control/001-$stage.exit.tmp"
mv -f -- "control/001-$stage.exit.tmp" "control/001-$stage.exit"
exit "$status"
