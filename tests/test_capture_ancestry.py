"""hepsimlib.capture.ancestry: parent rows are found within the event only, a parent not in the table makes a root,
and the walks reach the top ancestor and the root's child through deep chains, with cycles bounded by max_depth."""
import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from hepsimlib.capture import ancestry as A  # noqa: E402
from hepsimlib.capture.tables import EVENT  # noqa: E402


def table(rows):
    return pd.DataFrame(rows, columns=[*EVENT, "track", "parent", "pdg"])


# two events with the same track numbers; rows deliberately not in parent-first order
ROWS = [
    (1, 0, 1, 3, 2, 11),     # 0: event 1, grandchild of 1
    (1, 0, 1, 1, 0, 13),     # 1: event 1, primary (parent 0 is not a track)
    (1, 0, 1, 2, 1, 22),     # 2: event 1, child of 1
    (1, 0, 2, 2, 1, 11),     # 3: event 2, child of 1 (row 5), not of event 1's track 1
    (1, 0, 2, 7, 9, 2112),   # 4: event 2, parent 9 not kept: a root
    (1, 0, 2, 1, -1, 211),   # 5: event 2, primary
    (1, 0, 2, 8, 7, 22),     # 6: event 2, child of the orphan
]


def test_parent_rows_within_the_event():
    par = A.parent_rows(table(ROWS), EVENT)
    assert par.dtype == np.int64
    assert par.tolist() == [2, -1, 1, 5, -1, -1, 4]


def test_parent_rows_column_names_and_empty_walks():
    t = table(ROWS).rename(columns={"track": "key", "parent": "mother", "run": "r"})
    par = A.parent_rows(t, ["r", "subrun", "event"], track="key", parent="mother")
    assert par.tolist() == [2, -1, 1, 5, -1, -1, 4]
    empty = np.zeros(0, np.int64)
    assert len(A.root_rows(empty)) == 0 and len(A.root_child_rows(empty)) == 0


def test_duplicate_keys_refused():
    with pytest.raises(ValueError):
        A.parent_rows(table(ROWS + [ROWS[0]]), EVENT)


def test_root_and_root_child_rows():
    par = A.parent_rows(table(ROWS), EVENT)
    assert A.root_rows(par).tolist() == [1, 1, 1, 5, 4, 5, 4]
    assert A.root_child_rows(par).tolist() == [2, 1, 2, 3, 4, 5, 6]


def test_deep_chain_and_depth_bound():
    n = 1500
    par = np.arange(-1, n - 1, dtype=np.int64)          # row i's parent is row i - 1; row 0 is the root
    assert (A.root_rows(par, max_depth=n) == 0).all()
    assert (A.root_child_rows(par, max_depth=n)[1:] == 1).all()
    top = A.root_rows(par, max_depth=10)                  # rows deeper than 10 steps do not reach the root
    assert (top[:11] == 0).all() and (top[11:] == -1).all()
    rc = A.root_child_rows(par, max_depth=10)             # stops where it got: row i - 10 for deep rows
    assert rc[0] == 0 and (rc[1:12] == 1).all() and (rc[12:] == np.arange(12, n) - 10).all()


def test_cycle_is_bounded():
    par = np.array([1, 0, -1, 2], dtype=np.int64)         # rows 0 and 1 are each other's parent
    assert A.root_rows(par, max_depth=50).tolist() == [-1, -1, 2, 2]
    rc = A.root_child_rows(par, max_depth=50)
    assert rc[2:].tolist() == [2, 3] and set(rc[:2]) <= {0, 1}
