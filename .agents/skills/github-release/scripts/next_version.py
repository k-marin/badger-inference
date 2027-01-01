"""Select a release from remote branches and tags without changing Git state."""
import argparse
import re
import subprocess

PREFIX = "refs/heads/release/badger-inference/"


def next_version(refs, bump="patch"):
    versions = []
    for ref in refs:
        match = re.fullmatch(
            rf"(?:{re.escape(PREFIX)}|refs/tags/v?)([0-9]+)\.([0-9]+)(?:\.([0-9]+))?(?:-alpha)?",
            ref,
        )
        if match:
            versions.append(tuple(map(int, match.groups("0"))))
    if not versions and bump == "patch":
        return "0.1.0"
    major, minor, patch = max(versions, default=(0, 0, 0))
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if patch >= 1000:
        raise ValueError("Patch limit reached. Request a minor or major release.")
    return f"{major}.{minor}.{patch + 1}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bump", nargs="?", choices=("patch", "minor", "major"), default="patch")
    args = parser.parse_args()
    result = subprocess.check_output(
        ["git", "ls-remote", "--refs", "origin", PREFIX + "*", "refs/tags/*"], text=True
    )
    try:
        print(next_version((line.split("\t")[1] for line in result.splitlines()), args.bump))
    except ValueError as exc:
        parser.error(str(exc))
