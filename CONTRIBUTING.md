# Contributing to Badger Inference

Start with the [setup instructions](README.md#quick-start). Keep changes focused and include a regression test with synthetic data. Run these checks from the repository root.

```sh
./install
BADGER_INCLUDE_OMLX=0 ./test
git diff --check
```

For native changes, build the affected worker from a clean checkout. Report macOS, chip, RAM, Xcode version, Python environment, checkpoint publisher and revision, exact flags, numerical checks and skipped tests. Keep new adapters experimental until a real load, deterministic reference check and tool-call round trip pass. Retain an explicit fallback for approximate modes.

For performance work, follow the [benchmark procedure](docs/benchmark-template.md) and [coding suite](docs/agent-suite.md). Report cold and warm runs separately, include failures and approval time, and distinguish decode speed from task latency. Avoid tuning to benchmark wording.

Do not submit weights, model code without permission, personal chats, credentials, generated caches or raw traces. Include upstream notices and identify any modified sources. Submit original contributions under the [project license](LICENSE). See [security reporting](SECURITY.md) for sensitive issues.
