#!/bin/sh
set -eu
cd "$HOME/qwen4"
cache_key=$(./payload-cache-key qwen4_moe.rax)
case "$cache_key" in
    ''|*[!0-9]*) echo "Invalid RAX payload cache key" >&2; exit 1 ;;
esac
payload_dir="$PWD/rax_payload/$cache_key"
test -d "$payload_dir" && test ! -L "$payload_dir"
tab=$(printf '\t')
while IFS="$tab" read -r expected name; do
    file="$payload_dir/$name"
    if ! [ -f "$file" ] || [ -L "$file" ] || [ "$(stat -c %s "$file")" != "$expected" ]; then
        printf 'Missing or incomplete RAX payload: %s\n' "$name" >&2
        exit 1
    fi
done < payload-files.tsv
