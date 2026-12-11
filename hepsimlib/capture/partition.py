"""Neighbour-partition check: one recorded component beside an unrecorded touching neighbour; diagnostic only.

Ported from the Mu2e fast simulation (mu2e-fastsim core/mu2efastsim/capture_partition.py).

A capture of one component that touches a neighbour volume on one face must record nothing inside the neighbour, and
every crossing into the neighbour must be a first exit on the shared face of the component's envelope. The energy
accounting (hepsimlib.capture.accounting, which audits with links first) runs before the partition check;
``accounting`` replaces it with a framework's own (a callable (tables, links, expected_events) -> report).

Volume membership is read from the step placements. The default, :func:`placement_contains`, expects touchable-path
placements (``/<volume id>:<copy>/...`` from the world down), as written by a recorder that places the neighbour
beside the component; ``contains`` replaces it (a callable (placements, volume_ids) -> bool per row). hepsimlib's own
recorder places only the component envelope in its world and writes bare volume names, so it cannot record a
neighbour, and its captures are refused here rather than passed.
"""
from __future__ import annotations

import numpy as np

from .tables import EVENT, frame, match, require, unique, vectors

__all__ = ["FACES", "placement_contains", "report"]

FACES = {f"{sign}{axis}": (index, 1. if sign == "+" else -1.) for index, axis in enumerate("xyz") for sign in "+-"}


def placement_contains(placements, volume_ids):
    """True where a touchable-path placement passes through the given per-row volume ID."""
    return np.array([f"/{vid}:" in str(path) for path, vid in zip(placements, volume_ids)], dtype=bool)


_component = placement_contains   # the name of the original module


def report(tables, links, expected_events, *, neighbour="NeighbourEnvelope", face="+x", atol=1e-7, accounting=None,
           contains=None):
    """Accounting plus partition: nothing recorded in the neighbour, and every crossing into it on the shared face."""
    require(face in FACES, f"face must be one of {sorted(FACES)}")
    if accounting is None:
        from .accounting import report as accounting
    accounted = accounting(tables, links, expected_events)
    if contains is None:
        contains = placement_contains
        placements = np.concatenate([np.asarray(tables["steps"][f], dtype=object)
                                     for f in ("pre_placement", "post_placement")])
        require(not len(placements) or any("/" in str(p) and ":" in str(p) for p in placements),
                "placements are not touchable paths (/<volume id>:<copy>/...); pass contains= for this recorder")
    e, s, v = (tables[name] for name in ("events", "steps", "volumes"))
    events = unique(e, EVENT, "event").assign(_event=np.arange(len(e["event"])))
    ve = match(frame(v, EVENT), events, EVENT, "volume")["_event"].to_numpy()
    nb = v["name"] == neighbour
    require(np.array_equal(np.bincount(ve[nb], minlength=len(events)), np.ones(len(events), int)),
            "expected one neighbour envelope per event")
    env = v["name"] == e["envelope"][ve]
    require(np.array_equal(np.bincount(ve[env], minlength=len(events)), np.ones(len(events), int)),
            "expected one component envelope per event")
    env_id, nb_id = np.zeros(len(events), np.int64), np.zeros(len(events), np.int64)
    env_id[ve[env]], nb_id[ve[nb]] = v["id"][env], v["id"][nb]
    se = match(frame(s, EVENT), events, EVENT, "step")["_event"].to_numpy()
    pre_in_neighbour = contains(s["pre_placement"], nb_id[se])
    post_in_neighbour = contains(s["post_placement"], nb_id[se])
    pre_in_component = contains(s["pre_placement"], env_id[se])
    inside = s["preInside"].astype(bool)
    require(not pre_in_neighbour.any(), "recorded step starts in the neighbour")
    require(np.array_equal(pre_in_component, inside), "inside flag disagrees with the component subtree")
    into = post_in_neighbour
    require(np.all(~into | s["firstExit"].astype(bool)), "crossing into the neighbour is not a first exit")
    axis, sign = FACES[face]
    half = e["halfSize"][se]
    local = vectors(s, "post_l", "xyz")
    on_face = np.abs(local[:, axis] - sign * half[:, axis]) <= atol
    require(np.all(on_face[into]), "crossing into the neighbour is off the shared face")
    exits = s["firstExit"].astype(bool)
    return {"diagnostic_only": True, "bank_admissible": False, "partition_passed": True,
            "neighbour": neighbour, "face": face, "accounting": accounted,
            "first_exits": int(exits.sum()), "first_exits_into_neighbour": int(into.sum()),
            "first_exits_elsewhere": int((exits & ~into).sum()),
            "steps_starting_in_neighbour": int(pre_in_neighbour.sum()),
            "component_deposit_MeV": float(np.sum(s["deposit"][inside]))}
