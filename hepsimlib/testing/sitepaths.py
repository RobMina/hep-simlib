"""A scan for site paths and user names written into a repository, for a test that keeps a public repository clean.

Paths to a site's storage, scratch or home areas and the names of the people who ran things belong in configuration,
not in code. :func:`check_site_paths` lists every line of a repository that has one:

- **User names**, matched as whole alphanumeric tokens (case-insensitive) by SHA-256 (:class:`UserNames`), so a
  repository can check for names without writing them down.
- **Site paths**: an absolute path whose first component is one of ``prefixes`` (:func:`site_path_pattern`), at the
  start of a path (after ``file://``, or not after a word character, ``.``, ``~``, ``}``, ``$`` or ``/``, so
  ``${VAR:-/scratch/x}`` is still caught). A bare quoted top-level prefix (``"/scratch/"``) names no location and is
  allowed, so code can keep refusing such paths.
- **Temporary and home directories**: ``/tmp/<name>`` (a bare ``/tmp`` and mktemp templates ``/tmp/x.XXXXXX`` are
  allowed) and ``~/<name>`` (hidden tool state such as ``~/.tool`` is allowed).

Files come from ``git ls-files`` (tracked and untracked, not ignored); without git, from a walk that leaves out what
the top-level ``.gitignore`` names. Binary files are skipped.
"""
import fnmatch
import hashlib
import os
import re
import subprocess
from pathlib import Path

DEFAULT_PREFIXES = ("home", "Users", "scratch", "project", "projects", "gpfs", "lustre", "work")
_TOKEN = re.compile(r"[A-Za-z0-9]+")
_START = r"(?:(?<=://)|(?<![\w.~}$/]))"
TMP_DIR = re.compile(_START + r"/tmp/(?![\w.-]*\.XXXXXX)[A-Za-z0-9_$]")
HOME_DIR = re.compile(r"~/(?!\.)[A-Za-z0-9_]")
_SKIP_DIRS = (".git", "__pycache__", ".pytest_cache", ".venv")


class UserNames:
    """search() like a compiled pattern: the first token whose lower-case SHA-256 is in ``hashes``, or None."""

    def __init__(self, hashes=frozenset()):
        self.hashes = frozenset(hashes)

    def search(self, line):
        for m in _TOKEN.finditer(line):
            if hashlib.sha256(m.group(0).lower().encode()).hexdigest() in self.hashes:
                return m
        return None


def site_path_pattern(prefixes=DEFAULT_PREFIXES):
    """Compiled pattern of absolute paths under the top-level ``prefixes`` (module docstring)."""
    return re.compile(_START + r"/(?:" + "|".join(prefixes) + r")(?=/|\b)(?!/[\"'])")


def patterns(user_name_hashes=(), prefixes=DEFAULT_PREFIXES):
    """The checker's patterns: user names, site paths, temporary and home directories."""
    return (UserNames(user_name_hashes), site_path_pattern(prefixes), TMP_DIR, HOME_DIR)


def site_path_hit(line, patterns):
    """The first match of any pattern in the line, or None."""
    for rx in patterns:
        m = rx.search(line)
        if m:
            return m
    return None


def repo_files(root, skip_top=()):
    """Files of the repository at ``root``: git's tracked and untracked (not ignored) files, else a walk."""
    root = Path(root)
    try:
        # tracked plus untracked, not ignored, so a check before `git add` sees new files; submodules are not entered
        out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root,
                             check=True, capture_output=True).stdout
        names = [n for n in out.decode().split("\0") if n and n.split("/")[0] not in skip_top]
        if names:
            return [root / n for n in names]
    except (OSError, subprocess.CalledProcessError):
        pass
    # no git (e.g. inside an image): walk the tree, leaving out what the top-level .gitignore names
    ignored = gitignore_patterns(root)
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        top = here == root
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS and not (top and d in skip_top)
                       and not ignored_by(here / d, root, ignored, True)]
        found.extend(here / f for f in filenames
                     if f not in _SKIP_DIRS and not ignored_by(here / f, root, ignored, False))
    return found


def gitignore_patterns(root):
    """The non-comment, non-negated patterns of the top-level .gitignore."""
    try:
        lines = (Path(root) / ".gitignore").read_text().splitlines()
    except OSError:
        return []
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith(("#", "!"))]


def ignored_by(path, root, patterns, is_dir):
    """True when a .gitignore pattern (name or root-relative glob; a trailing / for directories only) matches."""
    rel = path.relative_to(root).as_posix()
    for pat in patterns:
        if pat.endswith("/"):
            if not is_dir:
                continue
            pat = pat.rstrip("/")
        pat = pat.lstrip("/")
        if fnmatch.fnmatch(path.name, pat) or fnmatch.fnmatch(rel, pat):
            return True
    return False


def check_site_paths(root, patterns, skip_top=(), skip_files=()):
    """List "file:line: match in text" for every pattern hit in the repository at ``root``.

    ``patterns``: from :func:`patterns` (or any objects with ``search(line)``). ``skip_top``: top-level directories
    to leave out (e.g. nested repositories). ``skip_files``: files not scanned (the module that holds the
    repository's own lists, a self test that writes example paths)."""
    root = Path(root).resolve()
    skip = {Path(f).resolve() for f in skip_files}
    bad = []
    for path in repo_files(root, tuple(skip_top)):
        if not path.is_file() or path.resolve() in skip:
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if b"\0" in data[:8192]:
            continue
        for lineno, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
            m = site_path_hit(line, patterns)
            if m:
                bad.append(f"{path.relative_to(root)}:{lineno}: {m.group(0)!r} in {line.strip()[:120]}")
    return bad


__all__ = ["DEFAULT_PREFIXES", "HOME_DIR", "TMP_DIR", "UserNames", "check_site_paths", "gitignore_patterns",
           "ignored_by", "patterns", "repo_files", "site_path_hit", "site_path_pattern"]
