"""hepsimlib.library.inputs: input manifests use explicit roots, fetch atomically and never silently repair corrupt
files; unsafe paths, symbolic-link escapes and non-HTTPS URLs are refused."""
import hashlib
import json

import pytest

from hepsimlib.library import inputs


def record(path="nested/input.bin", redistribution="approved"):
    return dict(path=path, size_bytes=3, sha256=hashlib.sha256(b"abc").hexdigest(),
                provenance="synthetic fixture", redistribution=redistribution)


def obj(row=None):
    return dict(schema_version=1, release="test", files=[row or record()])


def source(tmp_path):
    root = tmp_path / "source"
    (root / "nested").mkdir(parents=True)
    (root / "nested/input.bin").write_bytes(b"abc")
    return root


def test_inventory(tmp_path):
    src = source(tmp_path) / "nested/input.bin"
    spec = dict(release="fixture", files=[dict(path="out.bin", source=str(src), provenance="fixture",
                                                redistribution="pending")])
    out = inputs.inventory(spec)
    assert out["files"][0]["size_bytes"] == 3
    assert out["files"][0]["sha256"] == record()["sha256"]
    assert "source" not in out["files"][0]


def test_inventory_cli_writes_once(tmp_path):
    src = source(tmp_path) / "nested/input.bin"
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(dict(release="fixture", files=[dict(path="out.bin", source=str(src),
                                                                   provenance="fixture", redistribution="approved")])))
    out = tmp_path / "manifest.json"
    assert inputs.main(["inventory", "--spec", str(spec), "--out", str(out)]) == 0
    assert inputs.manifest(out)["files"][0]["sha256"] == record()["sha256"]
    assert inputs.main(["inventory", "--spec", str(spec), "--out", str(out)]) == 2     # never overwrites


def test_check_and_fetch(tmp_path):
    src = source(tmp_path)
    dst = tmp_path / "dest"
    assert inputs.fetch(obj(), dst, source_dir=src)[0]["status"] == "would-fetch"
    assert not dst.exists()
    assert inputs.fetch(obj(), dst, source_dir=src, execute=True)[0]["status"] == "fetched"
    assert inputs.check(obj(), dst)[0]["status"] == "ok"
    assert inputs.fetch(obj(), dst, source_dir=src, execute=True)[0]["status"] == "ok"
    (dst / "nested/input.bin").write_bytes(b"abd")
    assert inputs.check(obj(), dst)[0]["status"] == "hash-mismatch"
    with pytest.raises(ValueError, match="overwrite"):
        inputs.fetch(obj(), dst, source_dir=src, execute=True)
    (dst / "nested/input.bin").write_bytes(b"ab")
    assert inputs.check(obj(), dst)[0]["status"] == "size-mismatch"


@pytest.mark.parametrize("data", [b"bad", b"a", b"toolong"])
def test_failed_download_is_atomic(tmp_path, data):
    src = source(tmp_path)
    (src / "nested/input.bin").write_bytes(data)
    dst = tmp_path / "dest"
    with pytest.raises(ValueError, match="mismatch|oversize"):
        inputs.fetch(obj(), dst, source_dir=src, execute=True)
    assert not (dst / "nested/input.bin").exists()
    assert not list(dst.rglob(".input-*"))


def test_unapproved(tmp_path):
    src = source(tmp_path)
    with pytest.raises(ValueError, match="not approved"):
        inputs.fetch(obj(record(redistribution="pending")), tmp_path / "dest", source_dir=src, execute=True)


def test_exactly_one_source(tmp_path):
    with pytest.raises(ValueError, match="exactly one"):
        inputs.fetch(obj(), tmp_path)
    with pytest.raises(ValueError, match="exactly one"):
        inputs.fetch(obj(), tmp_path, source_dir=tmp_path, base_url="https://example.org")


@pytest.mark.parametrize("path", ["../escape", "/absolute", "a/../../x", "a//b", "a/./b", "", "a\\b"])
def test_unsafe_path(path, tmp_path):
    with pytest.raises(ValueError):
        inputs.under(tmp_path, path)


def test_symlink_escape(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "nested").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        inputs.check(obj(), root)


def test_dangling_symlink_not_replaced(tmp_path):
    root = tmp_path / "root"
    (root / "nested").mkdir(parents=True)
    (root / "nested/input.bin").symlink_to(root / "missing")
    with pytest.raises(ValueError, match="existing"):
        inputs.fetch(obj(), root, source_dir=source(tmp_path), execute=True)


@pytest.mark.parametrize("url", ["http://example.org", "file:///tmp", "https://u:p@example.org",
                                 "https://example.org?q=1", "https://example.org#f", "https://"])
def test_bad_url(tmp_path, url):
    with pytest.raises(ValueError, match="HTTPS"):
        inputs.fetch(obj(), tmp_path, base_url=url)


def test_manifest_validation_and_cli(tmp_path, capsys):
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(obj()))
    assert inputs.manifest(p)["release"] == "test"
    assert inputs.main(["check-inputs", "--manifest", str(p), "--root", str(tmp_path)]) == 1
    assert "missing" in capsys.readouterr().out
    p.write_text(json.dumps(obj(dict(record(), sha256="bad"))))
    assert inputs.main(["check-inputs", "--manifest", str(p), "--root", str(tmp_path)]) == 2
    p.write_text(json.dumps(dict(obj(), files=[record(), record()])))
    with pytest.raises(ValueError, match="duplicate"):
        inputs.manifest(p)


def test_fetch_cli_dry_run_then_execute(tmp_path, capsys):
    src, dst = source(tmp_path), tmp_path / "dest"
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(obj()))
    argv = ["fetch-inputs", "--manifest", str(p), "--root", str(dst), "--source-dir", str(src)]
    assert inputs.main(argv) == 1
    assert json.loads(capsys.readouterr().out)["files"][0]["status"] == "would-fetch"
    assert inputs.main(argv + ["--execute"]) == 0
    assert json.loads(capsys.readouterr().out)["files"][0]["status"] == "fetched"


@pytest.mark.parametrize("value", [[], None, {"schema_version": 1, "files": [None]},
                                   {"schema_version": 2, "files": [{}]},
                                   {"schema_version": 1, "files": []},
                                   {"schema_version": 1, "files": [dict(record(), size_bytes=-1)]},
                                   {"schema_version": 1, "files": [dict(record(), size_bytes=True)]},
                                   {"schema_version": 1, "files": [dict(record(), provenance=" ")]}])
def test_malformed_json_object(value):
    with pytest.raises(ValueError):
        inputs.validate(value)


class FakeResponse:
    """What urlopen returns: read in blocks, the final URL after redirects, a context manager."""

    def __init__(self, data, url):
        self.data, self.url, self.pos = data, url, 0

    def read(self, n):
        block = self.data[self.pos:self.pos + n]
        self.pos += len(block)
        return block

    def geturl(self):
        return self.url

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _https(monkeypatch, data, final=None):
    asked = []

    def fake(url, timeout):
        asked.append(url)
        return FakeResponse(data, final or url)
    monkeypatch.setattr(inputs, "urlopen", fake)
    return asked


def _leftovers(dest):
    return sorted(p.name for p in dest.rglob(".input-*"))


def test_https_fetch_quotes_the_path_and_links_the_file(tmp_path, monkeypatch):
    row = record(path="nested/a b.bin")
    asked = _https(monkeypatch, b"abc")
    dest = tmp_path / "dest"
    assert inputs.fetch(obj(row), dest, base_url="https://example.org/inputs/", execute=True)[0]["status"] == "fetched"
    assert asked == ["https://example.org/inputs/nested/a%20b.bin"]
    assert (dest / "nested/a b.bin").read_bytes() == b"abc" and _leftovers(dest) == []


@pytest.mark.parametrize("data, final, match", [
    (b"abc", "http://example.org/inputs/nested/input.bin", "non-HTTPS redirect"),
    (b"abcd", None, "oversize"),
    (b"abd", None, "checksum/size mismatch"),
    (b"ab", None, "checksum/size mismatch"),
])
def test_https_fetch_refusals_leave_nothing_behind(tmp_path, monkeypatch, data, final, match):
    _https(monkeypatch, data, final)
    dest = tmp_path / "dest"
    with pytest.raises(ValueError, match=match):
        inputs.fetch(obj(), dest, base_url="https://example.org/inputs", execute=True)
    assert not (dest / "nested/input.bin").exists() and _leftovers(dest) == []
