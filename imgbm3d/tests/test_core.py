import math

import pytest

import imgbm3d

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.5, 0.5], [0.5, 0.5]]


def _b():
    return imgbm3d.Bm3d(2, 4, 0.1)

CASES = [
    ("similar", lambda: isinstance(_b().similar(IMG, 0, 0), list)),
    ("denoise", lambda: isinstance(_b().denoise(IMG), list)),
    ("weights", lambda: abs(sum(_b().weights(IMG, 0, 0)) - 1.0) < 1e-12),
    ("flat", lambda: all(abs(v - 0.5) < 1e-6 for row in _b().denoise(IMG) for v in row)),
    ("groups", lambda: isinstance(_b().groups(IMG), list)),
    ("bad_block", lambda: _raises(lambda: imgbm3d.Bm3d(0, 4, 0.1))),
    ("bad_sim", lambda: _raises(lambda: imgbm3d.Bm3d(2, 0, 0.1))),
    ("bad_thresh", lambda: _raises(lambda: imgbm3d.Bm3d(2, 4, -1.0))),
    ("type", lambda: isinstance(_b().denoise(IMG), list)),
    ("det", lambda: _b().denoise(IMG) == _b().denoise(IMG)),
    ("nan", lambda: _raises(lambda: _b().denoise([[float('nan')]]))),
    ("no_mut", lambda: _b().denoise([r[:] for r in IMG]) is not None),
    ("w_type", lambda: isinstance(_b().weights(IMG, 0, 0), list)),
    ("grp_type", lambda: isinstance(_b().groups(IMG), list)),
    ("float", lambda: isinstance(_b().denoise(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
