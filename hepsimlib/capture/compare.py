"""Reference-versus-candidate capture diagnostics (schema 1); never a geometry- or physics-equivalence certificate.

Ported from the Mu2e fast simulation (mu2e-fastsim core/mu2efastsim/capture_compare.py).

    observables     one value per event (deposit, track/step counts, first exits, neutral tracks, ...)
    compare         audit both fixed-state fixtures, then per-observable means, standard errors and a KS statistic
    compare_exact   audit both, then every stored field by identity (timings excluded; process names by class)
    compare_links   the links and manifest tables exactly, when both captures have them

``audit`` is the audit each capture passes first: a callable (tables, expected_events) -> report, by default the
generic strict audit (hepsimlib.capture.audit.audit). A framework with its own event fields passes its own (for
example the generic audit with its framework checks) and names the fields only newer recorders write in
``optional_fields`` ({table: (field, ...)}): such a field present on one side only is reported, not a mismatch.
"""
from __future__ import annotations

import numpy as np

from .audit import audit as _generic_audit, same
from .tables import EVENT, LINKS, PROCESS_CLASSES, TABLES, frame, is_process_field, match, process_class, require, \
    unique, vectors

INCIDENT = "lx ly lz lpx lpy lpz energy kinetic mass charge time properTime weight".split()
EXCLUDED = ("events.cpuTime", "events.realTime")


def _audit(audit):
    return _generic_audit if audit is None else audit


def observables(tables):
    """Aggregate one value per independent event, retaining zero-response trials."""
    e, t, s = (tables[name] for name in ("events", "tracks", "steps"))
    events = unique(e, EVENT, "event").assign(_event=np.arange(len(e["event"])))
    tr = match(frame(t, EVENT), events, EVENT, "track")["_event"].to_numpy()
    sr = match(frame(s, EVENT), events, EVENT, "step")["_event"].to_numpy()
    count = len(events)
    return {
        "component_deposit_MeV": np.bincount(sr, weights=s["deposit"] * s["preInside"], minlength=count),
        "tracks": e["nTracks"], "steps": e["nSteps"],
        "first_exits": np.bincount(tr, weights=t["reason"] == 2, minlength=count),
        "neutral_tracks": np.bincount(tr, weights=t["begin_charge"] == 0, minlength=count),
        "zero_deposit_steps": np.bincount(sr, weights=s["deposit"] == 0, minlength=count),
        "at_rest_steps": np.bincount(sr, weights=s["post_stepStatus"] == 2, minlength=count),
    }


def compare(reference, candidate, expected_events, *, audit=None):
    """Audit both fixed-state fixtures first; report differences without a pass/fail physics decision."""
    from scipy.stats import ks_2samp
    audit = _audit(audit)
    audits = [audit(tables, expected_events) for tables in (reference, candidate)]
    require(expected_events > 1, "comparison needs at least two events")
    re, ce = reference["events"], candidate["events"]
    for key in ("physicsTag", "halfSize"):
        require(np.all(re[key] == re[key][0]) and np.all(ce[key] == re[key][0]), f"different fixture {key}")
    rt, ct = reference["tracks"], candidate["tracks"]
    rp, cp = rt["parent"] == 0, ct["parent"] == 0
    require(np.all(rt["pdg"][rp] == rt["pdg"][rp][0]) and
            np.all(ct["pdg"][cp] == rt["pdg"][rp][0]), "different primary species")
    rs = vectors(rt, "entrance_", INCIDENT)[rp]
    cs = vectors(ct, "entrance_", INCIDENT)[cp]
    same(rs, rs[0], "reference fixed local entrance", 1e-7)
    same(cs, rs[0], "candidate fixed local entrance", 1e-7)
    metrics = {}
    ro, co = observables(reference), observables(candidate)
    for key in ro:
        a, b = ro[key], co[key]
        se_a, se_b = float(np.std(a, ddof=1) / np.sqrt(len(a))), float(np.std(b, ddof=1) / np.sqrt(len(b)))
        delta, se = float(np.mean(b) - np.mean(a)), float(np.hypot(se_a, se_b))
        ks = ks_2samp(a, b, method="asymp")
        metrics[key] = {"reference_mean": float(np.mean(a)), "candidate_mean": float(np.mean(b)),
                        "reference_mean_se": se_a, "candidate_mean_se": se_b,
                        "difference": delta, "difference_se": se,
                        "difference_over_se": delta / se if se else None,
                        "ks_statistic": float(ks.statistic), "ks_pvalue_diagnostic": float(ks.pvalue)}
    return {"diagnostic_only": True, "bank_admissible": False, "geometry_equivalence_established": False,
            "seed_independence_verified_by_tables": False, "audits": audits,
            "note": "Small samples; no equivalence margins or multiplicity correction. KS p-values with ties are approximate. "
                    "Physics labels/box dimensions are checked, not complete material/physics manifest equality.",
            "local_incident_fields": INCIDENT,
            "max_candidate_local_entrance_difference": np.max(np.abs(cs - rs[0]), axis=0).tolist(),
            "metrics": metrics}


def _strings(values):
    """True for fixed-width unicode arrays and object arrays holding only str values."""
    return values.dtype.kind == "U" or (values.dtype.kind == "O" and all(isinstance(v, str) for v in values.ravel()))


def compare_exact(reference, candidate, expected_events, *, audit=None, optional_fields=None, names=TABLES,
                  process_classes=None, excluded=EXCLUDED):
    """Audit and compare every stored capture field by identity, excluding timing values only.

    String fields compare by value whatever their storage width; process-name fields compare by process class
    (``process_classes``, by default PROCESS_CLASSES).
    """
    audit = _audit(audit)
    optional_fields = {} if optional_fields is None else optional_fields
    classes = PROCESS_CLASSES if process_classes is None else process_classes
    excluded = list(excluded)
    audits = [audit(tables, expected_events) for tables in (reference, candidate)]
    equated, one_sided = {}, {}
    for name in names:
        a, b = reference[name], candidate[name]
        optional = set(optional_fields.get(name, ()))
        require(set(a) - optional == set(b) - optional, f"{name}: fieldset mismatch")
        for field in sorted((set(a) ^ set(b)) & optional):
            one_sided[f"{name}.{field}"] = "reference" if field in a else "candidate"
        a = {field: value for field, value in a.items() if field in b}
        keys = EVENT if name == "events" else [*EVENT, "index"]
        left = unique(a, keys, name)
        right = unique(b, keys, name).assign(_candidate_row=np.arange(len(b["event"])))
        require(len(left) == len(right), f"{name}: row census mismatch")
        rows = match(left, right, keys, name)["_candidate_row"].to_numpy()
        for field in sorted(a):
            label = f"{name}.{field}"
            try:
                av, bv = np.asarray(a[field]), np.asarray(b[field])
            except ValueError as exc:
                raise ValueError(f"{label}: malformed array") from exc
            require(av.ndim > 0 and bv.ndim > 0 and
                    len(av) == len(left) and len(bv) == len(right), f"{label}: malformed rows")
            require(av.shape == bv.shape, f"{label}: shape mismatch")
            strings = _strings(av) and _strings(bv)
            require(strings or av.dtype == bv.dtype, f"{label}: dtype mismatch")
            if label in excluded:
                continue
            if not strings:
                require(np.array_equal(av, bv[rows]), f"{label}: exact field mismatch")
                continue
            av, bv = av.astype(str).astype(object), bv[rows].astype(str).astype(object)
            if is_process_field(field):
                raw = int(np.count_nonzero(av != bv))
                av, bv = process_class(av, classes), process_class(bv, classes)
                if raw:
                    equated[label] = raw
            require(np.array_equal(av, bv), f"{label}: exact field mismatch")
    return {"diagnostic_only": True, "bank_admissible": False, "capture_fields_identical": not equated,
            "capture_fields_identical_by_process_class": True,
            "process_classes": dict(classes), "process_class_equated": equated,
            "excluded_fields": excluded, "optional_fields_on_one_side": one_sided, "audits": audits,
            "geometry_equivalence_established": False, "statistical_equivalence_established": False,
            "note": "Exact stored capture-field diagnostic only; no geometry or statistical equivalence established. "
                    "Timing values are excluded from equality, not from the audits. Strings compare by value, "
                    "not storage width; process-name fields compare by process class (process_classes)."}


def _key_order(table):
    """Row order by event identity, then track (links) or event alone (manifest): captures that hold the same rows
    with the events in another order compare equal, as compare_exact joins on event identity."""
    keys = [k for k in (*EVENT, "track") if k in table]
    if not keys or not len(np.asarray(table[keys[0]])):
        return slice(None)
    return np.lexsort([np.asarray(table[k]) for k in reversed(keys)])


def compare_links(reference, candidate, *, names=LINKS):
    """Compare links and manifest tables exactly when both captures have them; report which side lacks them.

    Rows are matched by event identity (and track), not by storage order."""
    if reference is None or candidate is None:
        return {"links_compared": False, "reference_links": reference is not None,
                "candidate_links": candidate is not None}
    for name in names:
        a, b = reference[name], candidate[name]
        require(set(a) == set(b), f"{name}: fieldset mismatch")
        oa, ob = _key_order(a), _key_order(b)
        for field in sorted(a):
            av, bv = np.asarray(a[field]), np.asarray(b[field])
            require(av.shape == bv.shape, f"{name}.{field}: shape mismatch")
            require(isinstance(oa, slice) or len(av) == len(oa), f"{name}.{field}: row count differs from the keys")
            av, bv = av[oa], bv[ob]
            if _strings(av) and _strings(bv):
                av, bv = av.astype(str), bv.astype(str)
            require(av.dtype == bv.dtype or (_strings(av) and _strings(bv)), f"{name}.{field}: dtype mismatch")
            require(np.array_equal(av, bv), f"{name}.{field}: exact field mismatch")
    manifest = reference.get("manifest") if "manifest" in names else None
    return {"links_compared": True, "reference_links": True, "candidate_links": True,
            "manifest_hash": str(manifest["manifestHash"][0]) if manifest is not None and len(manifest["event"])
            else ""}


__all__ = ["INCIDENT", "EXCLUDED", "PROCESS_CLASSES", "observables", "compare", "compare_exact", "compare_links"]
