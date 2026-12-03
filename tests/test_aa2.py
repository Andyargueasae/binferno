import numpy as np
import pytest

from binferno.features.aa2 import ALPHABET, aa2_counts, aa2_features


def idx(a, b):
    return 20 * ALPHABET.index(a) + ALPHABET.index(b)


def test_order_and_protein_boundaries():
    c = aa2_counts(["AK", "GA", "ak"])
    assert c.sum() == 3
    assert c[idx("A", "K")] == 2
    assert c[idx("G", "A")] == 1
    assert c[idx("K", "G")] == 0


def test_invalid_residues_do_not_bridge():
    c = aa2_counts(["AXK", "A*K", "A-K", "AKG"])
    assert c.sum() == 2
    assert c[idx("A", "K")] == 1
    assert c[idx("K", "G")] == 1


@pytest.mark.parametrize("mode", ["frequency", "enrichment"])
def test_missing(mode):
    x, n = aa2_features(aa2_counts(["", "A", "X"]), mode)
    assert x.shape == (400,)
    assert x.dtype == np.float32
    assert n == 0
    assert not x.any()


def test_frequency_and_enrichment():
    c = aa2_counts(["AK"] * 100)
    f, n = aa2_features(c)
    assert n == 100
    assert f[idx("A", "K")] == 1
    assert np.isclose(f.sum(), 1)
    r, _ = aa2_features(c, "enrichment", 10)
    s, _ = aa2_features(c, "enrichment", 10000)
    assert np.isfinite(r).all()
    assert np.linalg.norm(s) < np.linalg.norm(r)


def test_invalid_counts():
    with pytest.raises(ValueError):
        aa2_features(np.zeros(20))
    with pytest.raises(ValueError):
        aa2_features(np.zeros(400), alpha=0)
