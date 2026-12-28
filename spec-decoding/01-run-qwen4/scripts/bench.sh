#!/bin/bash
# Usage: bench.sh TOTAL_TOKENS (prompt + 128)
cd "$HOME/qwen4" || exit 1
mkdir -p logs && rm -f logs/bench-* logs/mem.txt logs/done
(while sleep 1; do free -m | awk '/^Mem/{print $7}'; done > logs/mem.txt) &
sampler=$!
for i in 1 2 3 4 5; do
  ./run.sh --prompt "$(cat prompt.txt)" --max-tokens "$1" \
    > logs/bench-$i.out 2> logs/bench-$i.err
  echo "run $i exit $?" >> logs/bench-exit.txt
  sleep 5
done
kill $sampler
touch logs/done
