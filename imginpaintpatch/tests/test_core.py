import math

import pytest

import imginpaintpatch

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.4], [0.6, 0.8]]
M = [[0, 1], [0, 0]]


def _i():
    return imginpaintpatch.InpaintPatch(1)

CASES = [
    ("order", lambda: isinstance(_i().order(IMG, M), list)),
    ("apply", lambda: isinstance(_i().apply(IMG, M), list)),
    ("outside", lambda: abs(_i().apply(IMG, M)[0][0] - 0.2) < 1e-12),
    ("conf", lambda: isinstance(_i().confidence(IMG, M), list)),
    ("full", lambda: isinstance(_i().apply(IMG, [[1, 1], [1, 1]]), list)),
    ("bad_block", lambda: _raises(lambda: imginpaintpatch.InpaintPatch(0))),
    ("bad_mask", lambda: _raises(lambda: _i().apply(IMG, []))),
    ("bad_shape", lambda: _raises(lambda: _i().apply(IMG, [[0]]))),
    ("type", lambda: isinstance(_i().apply(IMG, M), list)),
    ("det", lambda: _i().apply(IMG, M) == _i().apply(IMG, M)),
    ("nan", lambda: _raises(lambda: _i().apply([[float('nan')]], [[0]]))),
    ("no_mut", lambda: _i().apply([r[:] for r in IMG], [r[:] for r in M]) is not None),
    ("ord_type", lambda: isinstance(_i().order(IMG, M), list)),
    ("cf_type", lambda: isinstance(_i().confidence(IMG, M), list)),
    ("float", lambda: isinstance(_i().apply(IMG, M)[0][1], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
