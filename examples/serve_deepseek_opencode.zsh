#!/bin/zsh
# DeepSeek V4.1 Flash 1214, 110 GB target on a 128 GiB Mac.
set -eu
cd "${0:A:h:h}"
model=mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
export BADGER_PROFILE=1
# One stable anchor avoids a second system split and tiny final prefill.
export BADGER_DEEPSEEK_SYSTEM_TOKENS="${BADGER_DEEPSEEK_SYSTEM_TOKENS:-7168}"
export BADGER_DEEPSEEK_BRANCHES=1 BADGER_DEEPSEEK_WARM_ROWS=10
export BADGER_DEEPSEEK_STAGE=1 BADGER_DEEPSEEK_FIT=1 BADGER_DEEPSEEK_KEEP_DECODE=1
export BADGER_DEEPSEEK_BALANCE=1 BADGER_DEEPSEEK_OVERLAP=1
export BADGER_DEEPSEEK_RETAIN=1 BADGER_DEEPSEEK_ELASTIC=1
export BADGER_DEEPSEEK_DISK="${BADGER_DEEPSEEK_DISK:-1}"
export BADGER_DEEPSEEK_ASYNC="${BADGER_DEEPSEEK_ASYNC:-1}"
export BADGER_DEEPSEEK_PREFETCH="${BADGER_DEEPSEEK_PREFETCH:-draft}"
export BADGER_DEEPSEEK_ADAPTIVE="${BADGER_DEEPSEEK_ADAPTIVE:-1}"
export BADGER_DEEPSEEK_DRAFT_ROWS="${BADGER_DEEPSEEK_DRAFT_ROWS:-auto}"
export BADGER_DEEPSEEK_ROUTE_AGE="${BADGER_DEEPSEEK_ROUTE_AGE:-4}"
lib=native/.build-muse/rows.dylib
if [[ ! -f $lib || native/muse/async_rows.cpp -nt $lib || native/muse/rows.c -nt $lib ]]; then
    ./native/muse/build
fi
exec ./badger serve "$model" --ram-gb 110 --optimize auto --compact-agent \
    --lookup 15 --mtp-depth 5 "$@"
