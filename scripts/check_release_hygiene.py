#!/usr/bin/env python3
"""Release hygiene checker for the MUSE open-source repository.

Fails with a non-zero exit code if any checked repository file:
- exceeds the maximum allowed file size (default: 10 MB)
- contains machine-specific absolute paths
- contains hardcoded API keys, private keys, or internal IPv4 addresses
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".venv",
    "venv",
    "outputs",
    "test_outputs",
    "logs",
    "tmp",
    "cache",
    "datasets",
}

SKIP_REL_PREFIXES = (
    "studio/sessions/",
    "studio/runs/",
)

TEXT_CHECK_EXCLUDED_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".ico",
    ".glb",
    ".gltf",
    ".pdf",
    ".zip",
    ".gz",
    ".pyc",
    ".pyo",
    ".so",
    ".woff",
    ".woff2",
    ".mp4",
}

# Build sensitive tokens dynamically so this checker does not trigger raw substring scans.
_FORBIDDEN_SUBSTRINGS: list[tuple[str, str]] = [
    ("machine_path_mnt", "".join(["/", "mnt", "/"])),
    ("machine_path_root", "".join(["/", "root", "/"])),
    ("machine_path_home", "".join(["/", "home", "/"])),
    ("machine_path_users", "".join(["/", "Users", "/"])),
]

_FORBIDDEN_REGEXES: list[tuple[str, re.Pattern[str]]] = [
    ("openai_secret_key", re.compile("".join(["s", "k", "-"]) + r"[A-Za-z0-9_-]{16,}")),
    ("google_api_key", re.compile("".join(["AI", "za"]) + r"[0-9A-Za-z_-]{25,}")),
    ("github_pat", re.compile("".join(["gh", "p_"]) + r"[0-9A-Za-z]{20,}")),
    ("aws_access_key", re.compile("".join(["AK", "IA"]) + r"[0-9A-Z]{16}")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    (
        "private_ipv4",
        re.compile(
            r"(?<![0-9.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
            r"|192\.168\.\d{1,3}\.\d{1,3}"
            r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?![0-9.])"
        ),
    ),
]


def _collect_repo_files(repo_root: Path) -> list[Path]:
    """Return tracked + untracked non-ignored files, falling back to a tree walk."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "--cached", "--others", "--exclude-standard"],
            capture_output=True,
            text=True,
            check=True,
        )
        files: list[Path] = []
        for line in proc.stdout.splitlines():
            rel = line.strip()
            if not rel:
                continue
            path = repo_root / rel
            if path.is_file():
                files.append(path)
        return sorted(files)
    except Exception:
        files = []
        for path in repo_root.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(repo_root)
            if any(part in SKIP_DIRS for part in rel.parts):
                continue
            rel_posix = rel.as_posix()
            if any(rel_posix.startswith(prefix) for prefix in SKIP_REL_PREFIXES):
                continue
            files.append(path)
        return sorted(files)


def check_hygiene(repo_root: Path, max_file_mb: float = 10.0) -> list[str]:
    violations: list[str] = []
    max_bytes = int(max_file_mb * 1024 * 1024)
    files = _collect_repo_files(repo_root)

    for path in files:
        rel_posix = path.relative_to(repo_root).as_posix()
        if any(part in SKIP_DIRS for part in path.relative_to(repo_root).parts):
            continue
        if any(rel_posix.startswith(prefix) for prefix in SKIP_REL_PREFIXES):
            continue

        size_bytes = path.stat().st_size
        if size_bytes > max_bytes:
            violations.append(
                f"[SIZE] {rel_posix}: {size_bytes / (1024 * 1024):.2f} MB exceeds {max_file_mb:.1f} MB limit"
            )

        if path.suffix.lower() in TEXT_CHECK_EXCLUDED_SUFFIXES:
            continue

        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            violations.append(f"[READ_ERROR] {rel_posix}: {exc}")
            continue

        for line_no, line in enumerate(content.splitlines(), start=1):
            for label, needle in _FORBIDDEN_SUBSTRINGS:
                if needle in line:
                    violations.append(f"[{label}] {rel_posix}:{line_no}: matched forbidden path prefix")
            for label, pattern in _FORBIDDEN_REGEXES:
                if pattern.search(line):
                    violations.append(f"[{label}] {rel_posix}:{line_no}: matched forbidden pattern")

    return violations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify MUSE repository release hygiene.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root directory.")
    parser.add_argument("--max-file-mb", type=float, default=10.0, help="Maximum allowed file size in MB.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    files = _collect_repo_files(repo_root)
    violations = check_hygiene(repo_root, max_file_mb=args.max_file_mb)

    if violations:
        print(f"Release hygiene check FAILED ({len(violations)} issue(s) across {len(files)} files):")
        for item in violations:
            print(f"  - {item}")
        return 1

    print(
        f"Release hygiene check PASSED: {len(files)} files verified "
        f"(0 forbidden paths/secrets, all files <= {args.max_file_mb:.1f} MB)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
