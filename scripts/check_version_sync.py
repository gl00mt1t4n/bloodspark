#!/usr/bin/env python3
"""Verify version strings stay synchronized across package.blood, lib.blood,
README.md, and .release-please-manifest.json (when present).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
PACKAGE_VER_RE = re.compile(r'version:\s*"([^"]+)"')
LIB_VER_RE = re.compile(
    r'pub\s+fn\s+version\s*\(\s*\)\s*->\s*str\s*\{[^}]*"([^"]+)"[^}]*\}',
    re.DOTALL,
)
README_VER_RE = re.compile(r"blood pkg add github:gl00mt1t4n/bloodspark@v([^\s]+)")


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    package_path = root / "package.blood"
    lib_path = root / "lib.blood"
    readme_path = root / "README.md"
    manifest_path = root / ".release-please-manifest.json"

    versions: dict[str, str] = {}
    errors: list[str] = []

    if not package_path.is_file():
        errors.append("missing package.blood")
    else:
        match = PACKAGE_VER_RE.search(package_path.read_text(encoding="utf-8"))
        if not match:
            errors.append('could not extract version: "X.Y.Z" from package.blood')
        else:
            versions["package.blood"] = match.group(1)

    if not lib_path.is_file():
        errors.append("missing lib.blood")
    else:
        match = LIB_VER_RE.search(lib_path.read_text(encoding="utf-8"))
        if not match:
            errors.append("could not extract version string from pub fn version() -> str in lib.blood")
        else:
            versions["lib.blood"] = match.group(1)

    if not readme_path.is_file():
        errors.append("missing README.md")
    else:
        match = README_VER_RE.search(readme_path.read_text(encoding="utf-8"))
        if not match:
            errors.append("could not extract bloodspark@vX.Y.Z install version from README.md")
        else:
            versions["README.md"] = match.group(1)

    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"invalid JSON in .release-please-manifest.json: {exc}")
        else:
            manifest_ver = manifest.get(".")
            if not isinstance(manifest_ver, str):
                errors.append('missing string "." entry in .release-please-manifest.json')
            else:
                versions[".release-please-manifest.json"] = manifest_ver

    for source, ver in versions.items():
        if not SEMVER_RE.match(ver):
            errors.append(f"invalid SemVer in {source}: {ver!r} (expected X.Y.Z)")

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    unique = set(versions.values())
    if len(unique) != 1:
        print("ERROR: version mismatch across files:", file=sys.stderr)
        for source, ver in versions.items():
            print(f"  {source}: {ver}", file=sys.stderr)
        return 1

    ver = next(iter(unique))
    print(f"ok: version sync ({ver})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
