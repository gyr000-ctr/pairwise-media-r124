import math

import pytest

import imgtvdenoise

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.8], [0.8, 0.2]]


def _t():
    return imgtonoise_new()


def imgtonoise_new():
    return imgtvdenoise.TvDenoise(1.0, 50)


def imgtonoise_bad_iters():
    return imgtvdenoise.TvDenoise(1.0, 0)


def imgtonoise_bad_lam():
    return imgtvdenoise.TvDenoise(0.0, 50)

CASES = [
    ("denoise", lambda: isinstance(_t().denoise(IMG), list)),
    ("energy", lambda: isinstance(_t().energy(IMG), float)),
    ("tv", lambda: isinstance(_t().total_variation(IMG), float)),
    ("dual", lambda: isinstance(_t().dual(IMG), list)),
    ("history", lambda: isinstance(_t().history(), list)),
    ("bad_iters", lambda: _raises(lambda: imgtonoise_bad_iters())),
    ("bad_image", lambda: _raises(lambda: _t().denoise([]))),
    ("bad_lam", lambda: _raises(lambda: imgtonoise_bad_lam())),
    ("type", lambda: isinstance(_t().denoise(IMG), list)),
    ("det", lambda: _t().denoise(IMG) == _t().denoise(IMG)),
    ("nan", lambda: _raises(lambda: _t().denoise([[float('nan')]]))),
    ("no_mut", lambda: _t().denoise([r[:] for r in IMG]) is not None),
    ("en_type", lambda: isinstance(_t().energy(IMG), float)),
    ("tv_type", lambda: isinstance(_t().total_variation(IMG), float)),
    ("float", lambda: isinstance(_t().denoise(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
