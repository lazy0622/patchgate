"""Scan files that would be included in a public checkout."""

import gzip
import os
import re
import subprocess
import zlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DIRS = {"src", "configs", "benchmarks", "docker", "docs", "scripts", "tests"}
PUBLIC_FILES = {".gitignore", "README.md", "pyproject.toml", "LICENSE"}
PUBLIC_PATTERNS = {
    "server identity": re.compile(r"(?i)\b(?:wang[-_]daiyuan|xia[-_]yijun)\b"),
    "server address or path": re.compile(r"(?i)\b59[.]68[.]|/storage[/]users\b"),
    "private IPv4": re.compile(
        r"(?<![\d.])(?:10[.]\d{1,3}|192[.]168|172[.](?:1[6-9]|2\d|3[01]))[.]\d{1,3}[.]\d{1,3}(?![\d.])"
    ),
    "local user path": re.compile(r"(?i)(?:[a-z]:[/\\]|/[a-z]/)Users[/\\][^/\\ \t]+[/\\]"),
    "credential prefix": re.compile(
        r"(?i)(?<!\w)(?:(?:sk[-]|gh[pousr]_|github_pat_|glpat-|xox[baprs]-)[a-z0-9_-]{12,}|hf_[a-z0-9]{12,}(?!\w))"
    ),
}
SECRET_NAME = re.compile(r"(?:^|_)(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)(?:_|$)", re.I)
ENV_ENTRY = re.compile(r"^\s*(?:export\s+)?([A-Za-z_]\w*)\s*=\s*(.*?)\s*$")


def load_known_keys():
    """Read configured dotenv credentials into memory. Never log the lines or values."""
    path = os.environ.get("VCA_KEY_FILE")
    if not path:
        return ()
    values = set()
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        match = ENV_ENTRY.fullmatch(line)
        if not match or not SECRET_NAME.search(match[1]):
            continue
        value = match[2]
        if value.startswith(("'", '"')):
            value = value[1:value.rfind(value[0])] if value[0] in value[1:] else ""
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0]
        if value:
            values.add(value)
    if not values:
        raise ValueError("No credential assignments found in VCA_KEY_FILE")
    return tuple(values)


def has_known_key(text, keys):
    return any(key in text for key in keys)


def findings(text, keys):
    for name, pattern in PUBLIC_PATTERNS.items():
        if pattern.search(text):
            yield name
    if has_known_key(text, keys):
        yield "known credential"


def public_paths(root):
    listed = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=root,
    )
    return sorted({Path(os.fsdecode(name)) for name in listed.split(b"\0") if name})


def scan_path(root, path, keys):
    if hits := tuple(findings(path.as_posix(), keys)):
        yield "<redacted filename>", 1, ", ".join(hits)
        return
    if path.as_posix() not in PUBLIC_FILES and (len(path.parts) == 1 or path.parts[0] not in PUBLIC_DIRS):
        yield path.as_posix(), 1, "outside the public file list"
    file = root / path
    try:
        if file.is_symlink():
            yield path.as_posix(), 1, "symbolic link"
            return
        data = file.read_bytes()
        if file.suffix == ".gz":
            data = gzip.decompress(data)
        for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
            if hits := tuple(findings(line, keys)):
                yield path.as_posix(), number, ", ".join(hits)
    except (OSError, EOFError, zlib.error):
        yield path.as_posix(), 1, "file could not be read"


def main():
    try:
        keys = load_known_keys()
        if not keys:
            print("Set VCA_KEY_FILE to enable required exact credential matching.")
            return 2
        paths = public_paths(ROOT)
    except (OSError, ValueError, subprocess.CalledProcessError):
        print("Could not load the Git file list or local credential file.")
        return 2
    hits = 0
    for path in paths:
        for filename, number, reason in scan_path(ROOT, path, keys):
            print(f"{filename}:{number}: {reason}")
            hits += 1
    print(f"Public files: {len(paths)}; hits: {hits}; known credentials checked: {len(keys)}")
    return int(hits != 0)


if __name__ == "__main__":
    raise SystemExit(main())
