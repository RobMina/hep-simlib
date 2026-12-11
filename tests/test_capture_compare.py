"""Reference-versus-candidate capture diagnostics on synthetic captures; ported from mu2e-fastsim core tests."""
import numpy as np
import pytest

from hepsimlib.capture import compare, tables as capture
from hepsimlib.capture.audit import audit
from test_capture_audit import BIG, tables  # noqa: F401 -- the shared synthetic capture fixture
from test_capture_links import make_links


def clone(tables):
    return {name: {field: value.copy() for field, value in table.items()} for name, table in tables.items()}


def test_identical_and_reordered(tables):
    candidate = clone(tables)
    for name in capture.TABLES:
        candidate[name] = {field: value[::-1].copy() for field, value in candidate[name].items()}
    for other in (tables, candidate):
        report = compare.compare_exact(tables, other, 2)
        assert report["capture_fields_identical"] and report["diagnostic_only"]
        assert not report["bank_admissible"]
        assert not report["geometry_equivalence_established"]
        assert not report["statistical_equivalence_established"]
        assert report["excluded_fields"] == ["events.cpuTime", "events.realTime"]
        assert len(report["audits"]) == 2
        assert "metrics" not in report


def test_single_event(tables):
    one = {name: {field: value[table["event"] == BIG + 1] for field, value in table.items()}
           for name, table in tables.items()}
    assert compare.compare_exact(one, one, 1)["capture_fields_identical"]
    with pytest.raises(ValueError, match="at least two"):
        compare.compare(one, one, 1)


@pytest.mark.parametrize("identity", capture.EVENT)
def test_full_signed_int64_join(tables, identity):
    # Adjacent IDs that collide as float64, differing in just one triplet component.
    for table in tables.values():
        for field in capture.EVENT:
            table[field][:] = table[field] - 1 if field == identity else BIG
    assert np.unique(tables["events"][identity].astype(float)).size == 1
    candidate = clone(tables)
    for name in capture.TABLES:
        candidate[name] = {field: value[::-1].copy() for field, value in candidate[name].items()}
    assert compare.compare_exact(tables, candidate, 2)["capture_fields_identical"]
    # A valid capture with a different triplet must not match merely by row position.
    for table in candidate.values():
        table[identity] += 2
    audit(candidate, 2)
    with pytest.raises(ValueError, match="unmatched events identity"):
        compare.compare_exact(tables, candidate, 2)


@pytest.mark.parametrize("field", ["cpuTime", "realTime"])
def test_only_timing_values_excluded(tables, field):
    candidate = clone(tables)
    candidate["events"][field] += 100
    assert compare.compare_exact(tables, candidate, 2)["capture_fields_identical"]
    for bad in (np.nan, np.inf, -np.inf):
        candidate["events"][field][0] = bad
        for reference, other in ((tables, candidate), (candidate, tables)):
            with pytest.raises(ValueError, match="nonfinite " + field):
                compare.compare_exact(reference, other, 2)


@pytest.mark.parametrize("name,field,index", [
    ("events", "translation", (0, 0)), ("events", "rotation", (0, 0)),
    ("events", "halfSize", (0, 0)), ("volumes", "translation", (0, 0)),
    ("volumes", "rotation", (0, 0)), ("volumes", "density", 0),
    ("tracks", "begin_energy", 0), ("classifications", "state_mass", 0),
    ("steps", "deposit", 3), ("steps", "nonIonizingDeposit", 3),
    ("steps", "length", 1), ("steps", "post_lz", 1),
])
def test_one_ulp_is_not_a_tolerance(tables, name, field, index):
    candidate = clone(tables)
    value = candidate[name][field][index]
    candidate[name][field][index] = np.nextafter(value, np.inf)
    audit(candidate, 2)  # The audit tolerance must not become comparison tolerance.
    with pytest.raises(ValueError, match=rf"{name}\.{field}: exact field mismatch"):
        compare.compare_exact(tables, candidate, 2)


@pytest.mark.parametrize("name,field,value", [
    ("events", "geometryTag", "different"), ("events", "physicsTag", "different"),
    ("tracks", "creator", "different"), ("tracks", "stopProcess", "different"),
    ("classifications", "status", 1), ("steps", "trackStatus", 1),
    ("steps", "pre_process", "different"), ("volumes", "copy", BIG + 3),
    ("volumes", "logical", "different"),
])
def test_other_audit_valid_fields_are_not_ignored(tables, name, field, value):
    candidate = clone(tables)
    candidate[name][field][0] = value
    audit(candidate, 2)
    with pytest.raises(ValueError, match=rf"{name}\.{field}: exact field mismatch"):
        compare.compare_exact(tables, candidate, 2)


@pytest.mark.parametrize("side", ["reference", "candidate"])
@pytest.mark.parametrize("fault", ["missing_table", "missing_field", "duplicate", "count", "status", "identity"])
def test_both_inputs_audited(tables, side, fault):
    bad = clone(tables)
    if fault == "missing_table":
        del bad["steps"]
    elif fault == "missing_field":
        del bad["steps"]["deposit"]
    elif fault == "duplicate":
        bad["steps"]["index"][1] = 0
    elif fault == "count":
        bad["events"]["nSteps"][0] += 1
    elif fault == "status":
        bad["events"]["complete"][0] = False
    else:
        bad["tracks"]["event"] = bad["tracks"]["event"].astype(float)
    with pytest.raises(ValueError):
        compare.compare_exact(bad if side == "reference" else tables,
                                      bad if side == "candidate" else tables, 2)


@pytest.mark.parametrize("fault", ["value", "missing", "dtype", "shape", "rows", "scalar"])
def test_future_fields_checked(tables, fault):
    for name in capture.TABLES:
        tables[name]["future"] = np.zeros((len(tables[name]["event"]), 2), dtype=np.int64)
    candidate = clone(tables)
    assert compare.compare_exact(tables, candidate, 2)["capture_fields_identical"]
    for name in capture.TABLES:
        changed = clone(candidate)
        if fault == "value":
            changed[name]["future"][0, 0] = 1
        elif fault == "missing":
            del changed[name]["future"]
        elif fault == "dtype":
            changed[name]["future"] = changed[name]["future"].astype(float)
        elif fault == "shape":
            changed[name]["future"] = changed[name]["future"][:, :1]
        elif fault == "rows":
            changed[name]["future"] = changed[name]["future"][:1]
        else:
            changed[name]["future"] = np.array(0)
        with pytest.raises(ValueError, match=name):
            compare.compare_exact(tables, changed, 2)


@pytest.mark.parametrize("field", ["cpuTime", "realTime"])
def test_dtypes_not_excluded(tables, field):
    candidate = clone(tables)
    candidate["events"][field] = candidate["events"][field].astype(np.float32)
    with pytest.raises(ValueError, match="dtype mismatch"):
        compare.compare_exact(tables, candidate, 2)


def test_string_storage_width_is_not_a_dtype_difference(tables):
    candidate = clone(tables)
    candidate["events"]["geometryTag"] = candidate["events"]["geometryTag"].astype("U40")
    report = compare.compare_exact(tables, candidate, 2)
    assert report["capture_fields_identical"] and report["process_class_equated"] == {}
    candidate["events"]["geometryTag"][:] = "other-box"
    with pytest.raises(ValueError, match=r"events\.geometryTag: exact field mismatch"):
        compare.compare_exact(tables, candidate, 2)



@pytest.mark.parametrize("expected", [0, 1, 3])
def test_expected_event_census(tables, expected):
    with pytest.raises(ValueError, match="expected event"):
        compare.compare_exact(tables, tables, expected)


def test_exclusions_are_only_event_timing_values(tables):
    candidate = clone(tables)
    candidate["events"]["cpuTime"] = candidate["events"]["cpuTime"].reshape(-1, 1)
    with pytest.raises(ValueError, match="cpuTime: shape mismatch"):
        compare.compare_exact(tables, candidate, 2)
    tables["tracks"]["cpuTime"] = np.zeros(len(tables["tracks"]["event"]))
    candidate = clone(tables)
    candidate["tracks"]["cpuTime"][0] = 1
    with pytest.raises(ValueError, match="tracks.cpuTime: exact field mismatch"):
        compare.compare_exact(tables, candidate, 2)


def widen(tables, extra):
    """Store every string field as fixed-width unicode, padded by extra characters."""
    out = clone(tables)
    for table in out.values():
        for field, value in table.items():
            if value.dtype == object:
                table[field] = value.astype(f"<U{max([len(v) for v in value] + [1]) + extra}")
    return out


def transport(tables, name):
    """Set every process-name field except creator to one transport process name.

    Track ends get kinetic energy, so a Transportation stop is not a zero-energy natural boundary stop.
    """
    out = clone(tables)
    for table in out.values():
        for field in table:
            if capture.is_process_field(field) and field != "creator":
                table[field][:] = name
    t, s = out["tracks"], out["steps"]
    for row in range(len(t["track"])):
        steps = np.flatnonzero((s["event"] == t["event"][row]) & (s["track"] == t["track"][row]))
        last = steps[np.argmax(s["number"][steps])]
        t["end_kinetic"][row] = s["post_kinetic"][last] = 1.
    return out


def test_string_width_is_not_a_difference(tables):
    narrow, wide = widen(tables, 0), widen(tables, 7)
    for reference, other in ((narrow, wide), (wide, narrow), (tables, wide), (wide, tables)):
        report = compare.compare_exact(reference, other, 2)
        assert report["capture_fields_identical"] and report["capture_fields_identical_by_process_class"]
        assert report["process_class_equated"] == {}


def test_transport_variants_are_one_process_class(tables):
    plain, coupled = transport(tables, "Transportation"), transport(tables, "CoupledTransportation")
    fields = {f"{name}.{field}" for name, table in plain.items() for field in table
              if capture.is_process_field(field) and field != "creator"}
    assert {"tracks.stopProcess", "tracks.end_process", "steps.post_process", "classifications.state_process"} <= fields
    for reference, other in ((plain, coupled), (coupled, plain), (widen(plain, 0), widen(coupled, 3))):
        report = compare.compare_exact(reference, other, 2)
        assert not report["capture_fields_identical"] and report["capture_fields_identical_by_process_class"]
        assert report["process_classes"] == {"CoupledTransportation": "Transportation"}
        assert set(report["process_class_equated"]) == fields
        assert report["process_class_equated"]["steps.post_process"] == len(plain["steps"]["event"])
    assert compare.compare_exact(coupled, coupled, 2)["capture_fields_identical"]


def test_transport_class_applies_to_process_fields_only(tables):
    tables["events"]["geometryTag"][:] = "Transportation"
    candidate = clone(tables)
    candidate["events"]["geometryTag"][:] = "CoupledTransportation"
    audit(candidate, 2)
    with pytest.raises(ValueError, match=r"events\.geometryTag: exact field mismatch"):
        compare.compare_exact(tables, candidate, 2)


@pytest.mark.parametrize("value", ["eIoni", "Transportation ", "CoupledTransportation2"])
def test_other_process_names_still_differ(tables, value):
    reference, candidate = widen(transport(tables, "Transportation"), 0), widen(transport(tables, value), 2)
    audit(candidate, 2)
    with pytest.raises(ValueError, match="exact field mismatch"):
        compare.compare_exact(reference, candidate, 2)


def test_string_storage_kind_still_checked(tables):
    candidate = clone(tables)
    candidate["events"]["geometryTag"] = np.full(2, 7, dtype=np.int32)
    with pytest.raises(ValueError):
        compare.compare_exact(tables, candidate, 2)


def test_distribution_diagnostic_preserves_empty_outcomes(tables):
    values = compare.observables(tables)
    np.testing.assert_array_equal(values["component_deposit_MeV"], [0, 3])
    report = compare.compare(tables, tables, 2)
    assert not report["geometry_equivalence_established"] and not report["bank_admissible"]
    assert report["metrics"]["component_deposit_MeV"]["difference"] == 0
    assert report["metrics"]["component_deposit_MeV"]["reference_mean"] == 1.5
    assert report["metrics"]["component_deposit_MeV"]["reference_mean_se"] == pytest.approx(1.5)


def test_comparison_rejects_partial_or_different_physics(tables):
    candidate = clone(tables)
    candidate["events"]["complete"][0] = False
    with pytest.raises(ValueError, match="complete"):
        compare.compare(tables, candidate, 2)
    candidate["events"]["complete"][0] = True
    candidate["events"]["physicsTag"][:] = "other"
    with pytest.raises(ValueError, match="physicsTag"):
        compare.compare(tables, candidate, 2)


def test_comparison_aggregates_by_full_event_identity(tables):
    expected = compare.observables(tables)
    for name in capture.TABLES:
        tables[name] = {field: value[::-1].copy() for field, value in tables[name].items()}
    actual = compare.observables(tables)
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key][::-1])


def test_optional_field_on_one_side_is_reported(tables):
    candidate = clone(tables)
    candidate["events"]["newerCount"] = np.zeros(2, dtype=np.int64)
    with pytest.raises(ValueError, match="events: fieldset mismatch"):
        compare.compare_exact(tables, candidate, 2)
    report = compare.compare_exact(tables, candidate, 2, optional_fields={"events": ("newerCount",)})
    assert report["optional_fields_on_one_side"] == {"events.newerCount": "candidate"}
    candidate["events"]["extra"] = np.zeros(2)
    with pytest.raises(ValueError, match="events: fieldset mismatch"):
        compare.compare_exact(tables, candidate, 2, optional_fields={"events": ("newerCount",)})


def test_audit_hook_runs_on_both_sides(tables):
    seen = []

    def hook(t, n):
        seen.append(n)
        return {"hooked": True}

    assert compare.compare_exact(tables, tables, 2, audit=hook)["audits"] == [{"hooked": True}] * 2
    assert compare.compare(tables, tables, 2, audit=hook)["audits"] == [{"hooked": True}] * 2
    assert seen == [2, 2, 2, 2]


def test_custom_process_classes(tables):
    plain, other = transport(tables, "Transportation"), transport(tables, "MyTransport")
    with pytest.raises(ValueError, match="exact field mismatch"):
        compare.compare_exact(plain, other, 2)
    report = compare.compare_exact(plain, other, 2, process_classes={"MyTransport": "Transportation"})
    assert report["capture_fields_identical_by_process_class"] and not report["capture_fields_identical"]
    assert report["process_classes"] == {"MyTransport": "Transportation"}


def test_compare_links(tables):
    a, b = make_links(tables), make_links(tables)
    assert compare.compare_links(a, b)["links_compared"]
    assert compare.compare_links(None, b) == {"links_compared": False, "reference_links": False,
                                              "candidate_links": True}
    b["links"]["creatorStep"][2] = 0
    with pytest.raises(ValueError, match="links.creatorStep"):
        compare.compare_links(a, b)


def test_compare_links_matches_rows_by_event_identity(tables):
    a, b = make_links(tables), make_links(tables)
    for name in ("links", "manifest"):
        b[name] = {field: value[::-1].copy() for field, value in b[name].items()}
    assert compare.compare_links(a, b)["links_compared"]
    assert compare.compare_links(a, b, names=("links",))["manifest_hash"] == ""
    b["links"]["creatorStep"][0] = 7
    with pytest.raises(ValueError, match="links.creatorStep"):
        compare.compare_links(a, b)


def test_cli(tmp_path, tables, capsys):
    import json

    import uproot

    from hepsimlib.capture.__main__ import main
    reference, candidate, output = (tmp_path / n for n in ("reference.root", "candidate.root", "exact.json"))
    for path in (reference, candidate):
        with uproot.recreate(path) as root:
            for name, table in tables.items():
                root.mktree("capture/" + name, table)
    argv = ["compare", str(reference), str(candidate), "--exact", "--expected-events", "2", "--output", str(output)]
    assert main(argv) == 0
    result = json.loads(output.read_text())
    assert result["capture_fields_identical"] and result["links_compared"] is False
    assert result["reference"] == "reference.root"
    assert json.loads(capsys.readouterr().out)["excluded_fields"] == ["events.cpuTime", "events.realTime"]
    with pytest.raises(ValueError, match="output must differ"):
        main(["compare", str(reference), str(candidate), "--expected-events", "2", "--output", str(reference)])
    output.unlink()
    assert main(["compare", str(reference), str(candidate), "--expected-events", "2", "--output", str(output)]) == 0
    assert json.loads(output.read_text())["metrics"]["component_deposit_MeV"]["difference"] == 0
