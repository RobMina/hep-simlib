"""hepsimlib.testing.pytest_plugin (tiers, parameter subsets) and hepsimlib.testing.sitepaths."""
import hashlib
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from hepsimlib.testing import sitepaths as SP

SUITE = textwrap.dedent('''
    import pytest

    def test_fast():
        pass

    @pytest.mark.slow
    def test_slow():
        pass

    @pytest.mark.weekly
    def test_weekly():
        pass

    @pytest.mark.pr_params("a")
    @pytest.mark.parametrize("x", ["a", "b", "c"], ids=["a", "b", "c"])
    def test_params(x):
        pass
''')


def run(tmp_path, *args):
    (tmp_path / "test_suite.py").write_text(SUITE)
    out = subprocess.run([sys.executable, "-m", "pytest", "-p", "hepsimlib.testing.pytest_plugin", "-rA", "-q",
                          "-p", "no:cacheprovider", str(tmp_path / "test_suite.py"), *args],
                         capture_output=True, text=True, cwd=tmp_path)
    passed = {ln.split("::")[1] for ln in out.stdout.splitlines() if ln.startswith("PASSED")}
    return passed, out


@pytest.mark.parametrize("args, want", [
    ((), {"test_fast", "test_params[a]"}),
    (("--runslow",), {"test_fast", "test_slow", "test_params[a]", "test_params[b]", "test_params[c]"}),
    (("--runweekly", "-m", "weekly"), {"test_weekly"}),
    (("-m", "slow"), {"test_slow", "test_params[b]", "test_params[c]"}),
])
def test_tiers(tmp_path, args, want):
    pytest.importorskip("pytest")
    passed, out = run(tmp_path, *args)
    assert passed == want, out.stdout + out.stderr


def test_hooks_imported_by_several_conftests(tmp_path):
    """One session over two test directories whose conftests both import the hooks: the options are added once."""
    pytest.importorskip("pytest")
    hooks = ("from hepsimlib.testing.pytest_plugin import (release_jax_caches, pytest_addoption,  # noqa: F401\n"
             "                                             pytest_collection_modifyitems, pytest_configure)\n")
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "conftest.py").write_text(hooks)
        (tmp_path / sub / f"test_{sub}.py").write_text(SUITE)
    out = subprocess.run([sys.executable, "-m", "pytest", "-rA", "-q", "-p", "no:cacheprovider", "--runslow",
                          str(tmp_path / "a"), str(tmp_path / "b")], capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    passed = [ln for ln in out.stdout.splitlines() if ln.startswith("PASSED")]
    assert len(passed) == 2 * 5, out.stdout


def test_user_names_match_whole_tokens_by_hash():
    names = SP.UserNames({hashlib.sha256(b"alice").hexdigest()})
    assert names.search("user ALICE here") and names.search("/data/alice/x") and names.search("nts.alice.tv2")
    assert not names.search("malice") and SP.UserNames().search("alice") is None


def test_site_path_patterns():
    pats = SP.patterns({hashlib.sha256(b"alice").hexdigest()}, prefixes=("scratch", "home", "data9"))
    for s in ("cd /scratch/abc", "'/scratch/abc'", "x=/home/u", "file:///data9/x", "out=/tmp/my_run",
              "Path('/tmp/run-a')", "mkdir /tmp/$USER/x", "D=${DATA:-/data9/x}", "cd ~/area/x", "alice"):
        assert SP.site_path_hit(s, pats), s
    for s in ("/usr/bin/env", "/path/to/scratch", "$HOME/scratch/x", "${SCRATCH}/scratch/y", "relative/home/z",
              "https://example.org/home/x", "/tmp", "mktemp -d /tmp/probe.XXXXXXXX", "/dev/shm/x", "~/.tool/kit",
              'startswith("/scratch/")', "/project/x"):
        assert not SP.site_path_hit(s, pats), s


def test_check_site_paths_walks_without_git(tmp_path):
    (tmp_path / ".gitignore").write_text("site.env\nplots/\n")
    (tmp_path / "a.py").write_text("ok = 1\npath = '/scratch/abc'\n")
    (tmp_path / "site.env").write_text("DATA=/scratch/real\n")
    (tmp_path / "plots").mkdir()
    (tmp_path / "plots" / "p.txt").write_text("/scratch/x\n")
    (tmp_path / "lists.py").write_text("PREFIXES = '/scratch/'\nexample = '/scratch/abc'\n")
    (tmp_path / "blob.bin").write_bytes(b"\0/scratch/abc")
    pats = SP.patterns(prefixes=("scratch",))
    bad = SP.check_site_paths(tmp_path, pats, skip_files=[tmp_path / "lists.py"])
    assert bad == ["a.py:2: '/scratch' in path = '/scratch/abc'"]
    assert SP.ignored_by(Path("/r/x/y.root"), Path("/r"), ["*.root"], False)
    assert not SP.ignored_by(Path("/r/plots"), Path("/r"), ["plots/"], False)
