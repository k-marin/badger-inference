# Preparing 0.1.0-alpha

This is a local source candidate for Apple Silicon, including a checkout-scoped installer. It does not bundle a Python interpreter, weights or a signed macOS application. Installation needs the network. Native builds require Xcode.

**Publication hold.** The existing Muse Spark adapter and its terms are unchanged. Resolve redistribution of that adapter before distributing this archive or publishing the repository and its history. Keep [NOTICE](../NOTICE) and [third-party notices](../THIRD_PARTY.md) with the source. Review commit author emails before making history public. The source archive has no Git metadata.

## Cut a private GitHub release

Open this repository in Codex and say **GitHub release** to run the [release skill](../.agents/skills/github-release/SKILL.md). The first release uses `release/badger-inference/0.1.0` and tag `v0.1.0-alpha`. Later requests increment the patch number. Say **GitHub release minor** or **GitHub release major** for a larger bump. Preview the next version without pushing with `python3 .agents/skills/github-release/scripts/next_version.py` once origin is connected.

The skill pushes main and creates a new release branch at the same commit. GitHub Actions tests macOS and scans history and the source archive. After both jobs pass, it checks that the repository is still private and both branches still point to the triggering commit. It publishes a GitHub prerelease containing the scanned archive and SHA-256 file. Keep main at the release commit until publication completes. Pull requests, main pushes and updates to existing release branches only run checks.

Use a private repository restricted to the authorized review team. Public publication remains blocked. If the release fails, inspect the run and any existing tag or draft before retrying. Never move the release ref.

## Local checklist

1. Review the proposed index with `git diff --cached --stat` and `git diff --cached --check`. The builder includes every file in the index, including staged changes. It excludes untracked files, unstaged edits, history and ignored build outputs. Check the archive manifest independently.
2. Run the checks below on Apple Silicon. Use Gitleaks 8.30.1. Its narrow exception covers only full 64-character token digests in four benchmark files. An automated scan cannot guarantee absence of private data.
3. Review skipped tests. Run model smoke tests sequentially on a machine with enough free memory. Compare numerics and test real tool calls in an isolated project before claiming support for a new runtime. Record limitations in [CHANGELOG](../CHANGELOG.md).
4. Rebuild from a clean reviewed commit, verify the digest and repeat the install test from the extracted package. Run hosted CI and enable private security reporting before public release. Only a new private release branch can trigger the publication job.

```sh
./install
BADGER_INCLUDE_OMLX=0 ./test
node --test vscode/speed/meter.test.js
./native/flash-next/build
gitleaks git --redact --log-opts='--all' .
python3 tools/release.py
(cd dist && shasum -a 256 -c badger-inference-0.1.0-alpha.tar.gz.sha256)
stage=$(mktemp -d)
tar -xzf dist/badger-inference-0.1.0-alpha.tar.gz -C "$stage"
gitleaks dir --redact --config .gitleaks.toml "$stage"
(cd "$stage/badger-inference-0.1.0-alpha" && ./install && BADGER_INCLUDE_OMLX=0 ./test)
```

## Update the Python lock

The installer first installs the hash-pinned pip wheel in [requirements-bootstrap.lock](../requirements-bootstrap.lock) inside the checkout environment. Older versions such as pip 24.3.1 can fail with `Invalid version: 'music'` while reading optional extras from mlx-audio. When updating pip, verify the wheel hash and test `./install` in a fresh checkout with the older pip as well as the current one.

Start with an empty CPython 3.12 arm64 environment on macOS 26. Install only binary wheels from `requirements.txt`, run `pip check`, then use `pip freeze` to capture the full dependency set. Download those pinned wheels with `pip download --only-binary=:all: --no-deps`. Review the upstream packages and record the SHA-256 of each selected wheel using `pip hash`. Update the [lock](../requirements-macos-arm64-py312.lock) and repeat the clean install and runtime checks. A new platform needs its own tested lock.
