#!/bin/zsh
# Standalone V4.1, 100 decimal GB target on a 128 GiB Mac.
set -eu
cd "${0:A:h:h}"
model=mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
export BADGER_PROFILE=1
export BADGER_DSPARK_PREFETCH="${BADGER_DSPARK_PREFETCH:-0}"
lib=native/.build-muse/rows.dylib
if [[ ! -f $lib || native/muse/async_rows.cpp -nt $lib || native/muse/rows.c -nt $lib ]]; then
    ./native/muse/build
fi
exec ./badger serve "$model" --ram-gb 100 --optimize auto --compact-agent \
    --lookup 15 --mtp-depth 5 "$@"
