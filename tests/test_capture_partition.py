"""Neighbour-partition check on synthetic linked captures (not transport physics); ported from mu2e-fastsim."""
import numpy as np
import pytest

from hepsimlib.capture import partition
from test_capture_audit import BIG, tables  # noqa: F401 -- the shared synthetic capture fixture
from test_capture_links import balance, make_links, set_processes


def with_neighbour(tables):
    """Add an unrecorded neighbour volume per event and placement paths; event 1's first exit enters it on +z."""
    v, s, e = tables["volumes"], tables["steps"], tables["events"]
    world_rows = np.flatnonzero(v["name"] == "world")
    for field, value in v.items():
        v[field] = np.concatenate([value, value[world_rows]])
    added = np.arange(len(v["event"]) - len(world_rows), len(v["event"]))
    v["id"][added], v["name"][added], v["index"][added] = BIG + 3, "NeighbourEnvelope", 2
    v["logical"][added] = "NeighbourEnvelopeLogical"
    e["nVolumes"][:] += 1
    world, env, nb = f"/{BIG + 2}:0", f"/{BIG + 2}:0/{BIG + 1}:0", f"/{BIG + 2}:0/{BIG + 3}:3"
    s["pre_placement"][:] = np.where(s["preInside"], env, world)
    s["post_placement"][:] = np.where(s["postInside"], env, world)
    s["post_placement"][1] = nb
    return tables


@pytest.fixture
def neighboured(tables):
    balance(tables)
    set_processes(tables, "eIoni")
    return with_neighbour(tables)


def test_partition_passes_through_shared_face(neighboured):
    result = partition.report(neighboured, make_links(neighboured), 2, face="+z")
    assert result["partition_passed"] and result["first_exits_into_neighbour"] == 1
    assert result["steps_starting_in_neighbour"] == 0 and result["accounting"]["energy_accounting_passed"]
    assert result["first_exits"] == 1 and result["first_exits_elsewhere"] == 0
    assert result["diagnostic_only"] and not result["bank_admissible"]


@pytest.mark.parametrize("fault", ["pre-in-neighbour", "wrong-face", "no-neighbour", "bad-face-name"])
def test_partition_faults(neighboured, fault):
    face = "+z"
    if fault == "pre-in-neighbour":
        neighboured["steps"]["pre_placement"][4] = f"/{BIG + 2}:0/{BIG + 3}:3"
    elif fault == "wrong-face":
        face = "+x"
    elif fault == "bad-face-name":
        face = "z"
    with pytest.raises(ValueError):
        partition.report(neighboured, make_links(neighboured), 2, face=face,
                         neighbour="Other" if fault == "no-neighbour" else "NeighbourEnvelope")


def test_partition_needs_links(neighboured):
    with pytest.raises(ValueError):
        partition.report(neighboured, None, 2, face="+z")


def test_accounting_hook(neighboured):
    calls = []

    def hook(t, links, n):
        calls.append(n)
        return {"hooked": True}

    result = partition.report(neighboured, None, 2, face="+z", accounting=hook)
    assert result["accounting"] == {"hooked": True} and calls == [2]


def test_bare_volume_names_are_refused(neighboured):
    """A recorder that writes bare placement names (hepsimlib's own) cannot show membership: refused, not passed."""
    s = neighboured["steps"]
    s["pre_placement"][:] = np.where(s["preInside"], "Envelope", "world")
    s["post_placement"][:] = np.where(s["postInside"], "Envelope", "world")
    with pytest.raises(ValueError, match="touchable paths"):
        partition.report(neighboured, make_links(neighboured), 2, face="+z")
    s["pre_placement"][:] = np.where(s["preInside"], f"/{BIG + 2}:0/{BIG + 1}:0", "world")   # one path is not enough
    s["post_placement"][:] = "asm/part:1"
    with pytest.raises(ValueError, match="touchable paths"):
        partition.report(neighboured, make_links(neighboured), 2, face="+z")


def test_contains_hook(neighboured):
    calls = []

    def contains(placements, ids):
        calls.append(len(ids))
        return partition.placement_contains(placements, ids)

    result = partition.report(neighboured, make_links(neighboured), 2, face="+z", contains=contains)
    assert result["partition_passed"] and len(calls) == 3


def test_missing_envelope_row_is_refused(neighboured):
    v = neighboured["volumes"]
    env = np.flatnonzero(v["name"] == neighboured["events"]["envelope"][0])
    v["name"][env] = "Renamed"
    with pytest.raises(ValueError, match="component envelope"):
        partition.report(neighboured, None, 2, face="+z", accounting=lambda t, links, n: {})


def test_cli(tmp_path, neighboured, capsys):
    import json

    import uproot

    from hepsimlib.capture.__main__ import main
    path, output = tmp_path / "capture.root", tmp_path / "partition.json"
    links = make_links(neighboured)
    with uproot.recreate(path) as root:
        for name, table in {**neighboured, **links}.items():
            root.mktree("capture/" + name, table)
    argv = ["partition", str(path), "--expected-events", "2", "--face", "+z", "--output", str(output)]
    assert main(argv) == 0
    result = json.loads(output.read_text())
    assert result["partition_passed"] and result["input"] == "capture.root" and result["face"] == "+z"
    with pytest.raises(ValueError, match="clobber"):
        main(argv)
    with pytest.raises(SystemExit):
        main(["partition", str(path), "--expected-events", "2", "--face", "z", "--output", str(tmp_path / "x.json")])
