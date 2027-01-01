#!/bin/zsh
# Used by the model manager for an already registered VS Code profile.
set -eu
cd "${0:A:h:h}"
export BADGER_DEEPSEEK_VERIFY_GUIDE="${BADGER_DEEPSEEK_VERIFY_GUIDE:-1}"
exec zsh examples/serve_deepseek_opencode.zsh --output-tokens 12288 "$@"
