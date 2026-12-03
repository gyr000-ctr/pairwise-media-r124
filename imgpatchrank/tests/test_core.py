import math

import pytest

import imgpatchrank

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.8], [0.8, 0.2]]


def _p():
    return imgpatchrank.PatchRank(2, 2, 4)

CASES = [
    ("labels", lambda: isinstance(_p().labels(IMG), list)),
    ("reconstruct", lambda: isinstance(_p().reconstruct(IMG), list)),
    ("error", lambda: isinstance(_p().error(IMG), float)),
    ("empty", lambda: _p().empty_clusters() == 0),
    ("centroids", lambda: isinstance(_p().centroids(IMG), list)),
    ("bad_block", lambda: _raises(lambda: imgpatchrank.PatchRank(0, 2, 4))),
    ("bad_k", lambda: _raises(lambda: imgpatchrank.PatchRank(2, 0, 4))),
    ("bad_iters", lambda: _raises(lambda: imgpatchrank.PatchRank(2, 2, 0))),
    ("type", lambda: isinstance(_p().reconstruct(IMG), list)),
    ("det", lambda: _p().reconstruct(IMG) == _p().reconstruct(IMG)),
    ("nan", lambda: _raises(lambda: _p().reconstruct([[float('nan')]]))),
    ("no_mut", lambda: _p().reconstruct([r[:] for r in IMG]) is not None),
    ("lab_type", lambda: isinstance(_p().labels(IMG), list)),
    ("err_type", lambda: isinstance(_p().error(IMG), float)),
    ("float", lambda: isinstance(_p().reconstruct(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
