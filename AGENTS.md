# Benchmark prompts

For every VS Code benchmark, use a fresh Agent chat in the isolated benchmark folder. Before submitting the prompt or starting the timer, select **Allow all** in the chat permissions menu and verify the active model and permission label. Keep global settings unchanged. If unavailable, report BLOCKED before timing.

When the user requests a **subscription prompt test** or **sub prompt test** (case-insensitive), use the complete contents of [docs/benchmark-pricing-page.txt](docs/benchmark-pricing-page.txt) verbatim, including verification. Follow the [subscription test procedure](docs/benchmark-template.md#subscription-prompt-test). Only change the scenario if the user explicitly requests a variant. Use the [shared Playwright verifier](tools/pricing/verify.cjs) unchanged for all engines. Run preflight before timing. Never generate a separate test script. Use `--retry` only after a failed result and application repair.

# GitHub releases

When the user says **GitHub release** as a command, follow the [github-release skill](.agents/skills/github-release/SKILL.md) to cut and verify the next release. Default to a patch bump. Questions and setup requests are read-only with respect to GitHub.
