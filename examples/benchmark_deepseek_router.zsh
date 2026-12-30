#!/bin/zsh
# Run in a clean shell with the selected server stopped. No editor or tools.
set -eu
cd "${0:A:h:h}"
umask 077
case "${1:-}" in
    "") legs=(off1 auto1 auto2 off2) ;;
    --zero-copy) legs=(copy1 direct1 direct2 copy2) ;;
    *) echo "Usage: $0 [--zero-copy]" >&2; exit 2 ;;
esac
model=mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
status_text=$(./badger status "$model")
[[ "$status_text" == *Stopped* ]] || { echo "Stop the Q4 server before benchmarking" >&2; exit 1; }
out=$(mktemp -d)
echo "Local results in $out"
./native/muse/build
export BADGER_PROFILE=1 BADGER_DEEPSEEK_ROUTE_AGE=5 BADGER_DEEPSEEK_BALANCE=1
export BADGER_DEEPSEEK_OVERLAP=1 BADGER_DEEPSEEK_ASYNC=1 BADGER_DIRECT_ROWS=1
export BADGER_DEEPSEEK_ELASTIC=1 BADGER_DEEPSEEK_FIT=1 BADGER_DEEPSEEK_WARM_ROWS=10
export BADGER_DEEPSEEK_PREFETCH=draft BADGER_DEEPSEEK_DRAFT_ROWS=auto BADGER_DEEPSEEK_SUFFIX=1
export BADGER_DEEPSEEK_BACKOFF=1 BADGER_DEEPSEEK_ADAPTIVE=1
prompt=$(cat docs/benchmark-pricing-page.txt)
for leg in "${legs[@]}"; do
    export BADGER_DEEPSEEK_NEXT_ROUTER=auto BADGER_DEEPSEEK_PARALLEL_COPY=1
    export BADGER_DEEPSEEK_ZERO_COPY=0
    if [[ $leg == off* ]]; then
        export BADGER_DEEPSEEK_NEXT_ROUTER=off BADGER_DEEPSEEK_PARALLEL_COPY=0
    elif [[ $leg == direct* ]]; then
        export BADGER_DEEPSEEK_ZERO_COPY=1
    fi
    ./badger run "$model" "$prompt" --tokens 512 --ram-gb 110 --mtp-depth 5 --optimize auto \
        >"$out/$leg.txt" 2>"$out/$leg.log"
    echo "$leg"
    grep -E 'SSD offload|V4.1 profile|V4.1 split|Next router|Expert prefetch|Direct slots' "$out/$leg.log"
    cmp "$out/${legs[1]}.txt" "$out/$leg.txt"
    if [[ $leg == direct* ]]; then
        grep -Eq 'Direct slots .*installed [1-9]' "$out/$leg.log"
    fi
done
