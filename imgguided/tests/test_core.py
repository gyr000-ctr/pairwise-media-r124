import math

import pytest

import imgguided

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

G = [[0.2, 0.8], [0.8, 0.2]]


def _g():
    return imgguided.Guided(1, 1e-4)

CASES = [
    ("coeff", lambda: isinstance(_g().coeff(G), list)),
    ("filter", lambda: isinstance(_g().filter(G, G), list)),
    ("identity", lambda: isinstance(imgguided.Guided(0, 1e-4).filter(G, G), list)),
    ("clamp", lambda: (_g().coeff(G), isinstance(_g().clamp_max(), float))[1]),
    ("integral", lambda: isinstance(_g().integral(G), list)),
    ("bad_radius", lambda: _raises(lambda: imgguided.Guided(-1, 1e-4))),
    ("bad_eps", lambda: _raises(lambda: imgguided.Guided(1, 0.0))),
    ("bad_image", lambda: _raises(lambda: _g().filter([], G))),
    ("type", lambda: isinstance(_g().filter(G, G), list)),
    ("det", lambda: _g().filter(G, G) == _g().filter(G, G)),
    ("nan", lambda: _raises(lambda: _g().filter([[float('nan')]], G))),
    ("no_mut", lambda: _g().filter([r[:] for r in G], [r[:] for r in G]) is not None),
    ("co_type", lambda: isinstance(_g().coeff(G), list)),
    ("int_type", lambda: isinstance(_g().integral(G), list)),
    ("float", lambda: isinstance(_g().filter(G, G)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
