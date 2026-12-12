"""Component captures: read, audit, energy-account and convert recorder output to banks (docs/recorder.md).

    tables      the schema-1 capture tables, reading (uproot) and helpers
    audit       the strict audit (audit, check_links)
    accounting  per-step and per-event energy accounting (report)
    bank        captures to a hepsimlib.component bank (convert, library_from_captures)
    compare     reference-versus-candidate diagnostics (observables, compare, compare_exact, compare_links)
    partition   neighbour-partition check of a component beside an unrecorded touching neighbour (report)
    inventory   geometry inventory and primary traversal diagnostics (inventory, volume_names, report)
    ancestry    particle genealogy in any track table: parent rows, top ancestors, the root's children

Needs the optional dependencies of the ``capture`` extra (pandas; uproot and awkward to read files).

    python -m hepsimlib.capture audit FILE --expected-events N --output audit.json
    python -m hepsimlib.capture account FILE --expected-events N --output accounting.json [--require-closure]
    python -m hepsimlib.capture bank FILE... --expected-events N --output bank.npz [--configuration NAME]
    python -m hepsimlib.capture compare REF CAND --expected-events N --output compare.json [--exact]
    python -m hepsimlib.capture partition FILE --expected-events N --face +x --output partition.json
    python -m hepsimlib.capture inventory FILE --expected-events N --output inventory.json
"""
