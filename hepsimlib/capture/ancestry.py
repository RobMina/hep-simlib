"""Particle genealogy in track tables: parent rows and ancestor walks, vectorised over every row at once.

A track table has one row per particle, identified by its event columns (``tables.EVENT``: run, subrun, event) and a
track key unique within the event, and a parent key that names another row of the same event. A parent that is not
in the table (0 or -1 for a primary, or a particle that was not kept) makes the row a **root**.

    parent_rows(frame, event_cols, track, parent)   int64 row of each row's parent, -1 for a root
    root_rows(par, max_depth)                       row of each row's top ancestor (itself for a root); -1 where the
                                                    chain does not reach a root within max_depth parent steps
    root_child_rows(par, max_depth)                 row of the ancestor whose parent is a root (itself for a root's
                                                    child, and for a root)

The walks repeat one parent lookup over all rows, bounded by ``max_depth`` (the deepest chain; a cycle never ends,
so it stops there). Needs pandas (the ``capture`` extra) for the lookup; the walks themselves are NumPy
operations.
"""
import numpy as np
import pandas as pd

MAX_DEPTH = 1000


def parent_rows(frame, event_cols, track="track", parent="parent"):
    """Row index (int64, positional) of each row's parent in ``frame``: the row of the same event (``event_cols``)
    whose ``track`` equals this row's ``parent``; -1 where there is none. Duplicate (event, track) keys are refused
    (pandas raises ValueError)."""
    keys = list(event_cols)
    lut = pd.Series(np.arange(len(frame)), index=pd.MultiIndex.from_frame(frame[keys + [track]]))
    par = lut.reindex(pd.MultiIndex.from_frame(frame[keys + [parent]])).to_numpy()
    return np.where(np.isnan(par), -1, par).astype(np.int64)


def root_rows(par, max_depth=MAX_DEPTH):
    """Row of each row's top ancestor, following ``par`` (from :func:`parent_rows`) up to ``max_depth`` steps; a root
    is its own top ancestor. -1 where the walk has not reached a root after ``max_depth`` steps (a cycle, or a chain
    deeper than that)."""
    par = np.asarray(par, dtype=np.int64)
    cur = np.arange(len(par))
    for _ in range(max_depth):
        nxt = par[cur]
        step = nxt >= 0
        if not step.any():
            break
        cur = np.where(step, nxt, cur)
    return np.where(par[cur] < 0, cur, -1)


def root_child_rows(par, max_depth=MAX_DEPTH):
    """Row of each row's ancestor whose parent is a root, following ``par`` (from :func:`parent_rows`) up to
    ``max_depth`` steps: the row itself for a root's child, and for a root (test ``par < 0`` to tell roots apart).
    A chain that has not ended after ``max_depth`` steps keeps the row it reached."""
    par = np.asarray(par, dtype=np.int64)
    cur = np.arange(len(par))
    for _ in range(max_depth):
        pc = par[cur]
        go = (pc >= 0) & (np.where(pc >= 0, par[np.maximum(pc, 0)], -1) >= 0)
        if not go.any():
            break
        cur = np.where(go, pc, cur)
    return cur
