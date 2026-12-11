"""Audited capture geometry inventory and primary traversal diagnostics, never a physics bank.

Ported from the Mu2e fast simulation (mu2e-fastsim core/mu2efastsim/capture_inventory.py).

    inventory     the volume rows, collapsed only when every event recorded the identical full inventory
    volume_names  resolve event-local volume IDs of state columns to volume names and materials
    report        audit, then the inventory, every primary entrance and every primary step

``audit`` is the audit the capture passes first (a callable (tables, expected_events) -> report), by default the
generic strict audit (hepsimlib.capture.audit.audit).
"""
from __future__ import annotations

import numpy as np

from .audit import audit as _generic_audit
from .tables import EVENT, FIELDS, STATE, TRACK, frame, require

GEOMETRY = "id copy name logical motherLogical material density solid".split()
TRANSFORMS = {"translation": 3, "rotation": 9}


def inventory(volumes, expected_events):
    """Collapse only identical full inventories; transforms are relative to each placement's mother."""
    data = frame(volumes, GEOMETRY)
    for field, width in TRANSFORMS.items():
        values = np.asarray(volumes[field])
        require(values.shape == (len(data), width), f"invalid volume {field} shape")
        for axis in range(width):
            data[f"{field}_{axis}"] = values[:, axis]
    # Every full placement row must occur once per audited event, including matching multiplicities.
    require(data.groupby(list(data.columns), dropna=False).size().eq(expected_events).all(),
            "multiple geometry inventories: cannot collapse events with nonidentical full inventories")
    data = data.drop_duplicates().sort_values("id")
    for field, width in TRANSFORMS.items():
        columns = [f"{field}_{axis}" for axis in range(width)]
        data[field] = data[columns].to_numpy().tolist()
        data = data.drop(columns=columns)
    return data.to_dict("records")


def volume_names(states, volumes, prefixes):
    """Resolve event-local volume IDs without float identity conversion; -1 has no volume."""
    for prefix in prefixes:
        lookup = frame(volumes, [*EVENT, "id", "name", "material"]).rename(columns={
            "id": prefix + "volume", "name": prefix + "volume_name", "material": prefix + "volume_material"})
        states = states.merge(lookup, on=[*EVENT, prefix + "volume"], how="left",
                              validate="many_to_one", indicator=True)
        require((states[prefix + "volume"].eq(-1) | states["_merge"].eq("both")).all(),
                "unmatched state volume identity")
        states = states.drop(columns="_merge")
        for field in ("volume_name", "volume_material"):
            column = prefix + field
            states[column] = states[column].astype(object).where(states[column].notna(), None)
    return states


def report(tables, expected_events, *, audit=None):
    """Audit first, then retain every primary entrance and step, including approach/zero deposit."""
    audited = (_generic_audit if audit is None else audit)(tables, expected_events)
    geometry = inventory(tables["volumes"], expected_events)
    tracks = frame(tables["tracks"], [*EVENT, *FIELDS["tracks"].split(), *("entrance_" + field for field in STATE)])
    primaries = tracks.loc[tracks["parent"].eq(0)].sort_values(TRACK)
    steps = frame(tables["steps"], [*EVENT, *FIELDS["steps"].split(),
                                    *(prefix + field for prefix in ("pre_", "post_") for field in STATE)])
    steps = steps.merge(primaries[TRACK], on=TRACK, how="inner", validate="many_to_one")
    steps = steps.sort_values([*TRACK, "number"])
    return {"diagnostic_only": True, "bank_admissible": False, "audit": audited,
            "geometry_transform_convention": "placement-local to mother: translation in mm, rotation row-major",
            "geometry_density_unit": "g/cm^3", "geometry_inventory": geometry,
            "primary_entrances": volume_names(primaries, tables["volumes"], ("entrance_",)).to_dict("records"),
            "primary_steps": volume_names(steps, tables["volumes"], ("pre_", "post_")).to_dict("records")}
