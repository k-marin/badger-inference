---
name: github-release
description: Cut a Badger Inference release from main when the user says “GitHub release”, “cut a release” or asks for a minor or major GitHub release. Questions, previews, setup and release-status checks do not authorize a push.
---

# GitHub Release

Work from the Badger Inference repository root. Treat the standalone command “GitHub release” as a request to execute the workflow through verification. Use patch by default. Respect explicit minor or major requests.

1. Read `docs/release.md`. Check `git status -sb`, the current branch, origin, and repository visibility using authenticated GitHub metadata. Stop before either push if visibility is unknown. For public releases verify the repository and version match the explicit workflow allowlist and preserve the Muse notices, license and usage policy. Never change visibility. If origin is missing, report that the repository needs connecting.
2. Fetch origin. Start from main and fast-forward if behind. Handle an empty remote as the first push. Preserve unrelated edits. Review staged, unstaged and untracked files, including the proposed release contents. Commit only intended changes. Resolve ambiguity with the user if unrelated changes cannot be separated. Never reset, rewrite published history or bypass branch protection.
3. Run `python3 .agents/skills/github-release/scripts/next_version.py`, optionally with `minor` or `major`. The first default branch is `release/badger-inference/0.1.0`. Keep the alpha suffix in the package and tag. Update VERSION in tools/release.py, README and release documentation for the chosen version. Add an accurate dated changelog entry, preserving prior releases.
4. Run the local checks in docs/release.md on the proposed index. Check the archive and digest, tests and secret scan. Stop on failure. Commit the reviewed changes on main when needed. Record the exact commit and announce the planned version. Push main normally and verify the remote SHA matches.
5. Create the new branch at that same SHA using `git push --force-with-lease="refs/heads/$branch:" origin "$sha:refs/heads/$branch"` with branch set to `release/badger-inference/$version`. The empty expected value requires a previously absent ref. Never overwrite a branch, use unconditional force, check out a release branch or push a tag manually. Stop on a collision and report the existing ref. If a push result is uncertain, check the remote refs and Actions before retrying.
6. Follow the release branch Actions run for that SHA. Verify the GitHub prerelease, tag commit, source archive and checksum. Report branch, SHA, run URL and release URL. If checks fail or publication is blocked, report the failing step. Resume the same run when appropriate. Never cut a second version to retry a failed run.
