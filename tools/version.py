#!/usr/bin/env python3
"""
Prints the version of the package, which is determined by the latest git tag. Used by
meson.build, so this can only use the standard library.

A commit with the tag v1.2.3 has version 1.2.3. The third commit after it has a version such
as 1.2.4.dev3+g0a1b2c3.
"""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def get_version() -> str:
    # Source distributions are not git repositories, but contain the version in this file.
    metadata_file = ROOT / "PKG-INFO"
    if metadata_file.exists():
        match = re.search(r"^Version: (\S+)$", metadata_file.read_text(encoding="utf-8"), re.MULTILINE)
        if match is None:
            raise ValueError(f"No version in {metadata_file}.")
        return match[1]

    try:
        # Don't use the tags of another repository that contains this folder.
        if Path(run_git("rev-parse", "--show-toplevel")).resolve() != ROOT:
            return "0.0.0"
        description = run_git("describe", "--tags", "--long", "--dirty", "--match", "v[0-9]*")
    except (OSError, subprocess.CalledProcessError):
        # There is no git, or no tag, e.g. in a shallow clone. The publish workflow checks the
        # version, so this can't be released by accident.
        return "0.0.0"

    match = re.fullmatch(r"v(.*?)(\d+)-(\d+)-(g[0-9a-f]+)(-dirty)?", description)
    if match is None:
        raise ValueError(f"Can't determine the version from {description!r}.")

    prefix, last_number, distance, commit, dirty = match.groups()
    if distance == "0" and not dirty:
        return f"{prefix}{last_number}"
    return f"{prefix}{int(last_number) + 1}.dev{distance}+{commit}{'.dirty' if dirty else ''}"


if __name__ == "__main__":
    print(get_version())
