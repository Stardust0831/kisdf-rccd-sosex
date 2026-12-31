"""Validate fitting against explicit complex orbital products."""

import numpy as np
import pytest

from kisdf_rccd import isdf


def data(mesh):
    rng = np.random.default_rng(179)
    nk = np.prod(mesh)

    def orbitals(bands):
        shape = (nk, 31, bands)
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    return orbitals(2), orbitals(3), -rng.random((nk, 2)), rng.random((nk, 3))


@pytest.mark.parametrize("weighted", [False, True])
def test_fit_matches_transition_lstsq(weighted):
    mesh = (1, 3, 2)
    o, v, eo, ev = data(mesh)
    ids = np.array([1, 7, 19, 4, 28])
    ka = isdf.shift(mesh, np.arange(len(o)), 3)
    pairs = np.einsum("kri,kra->rkia", o.conj(), v[ka])
    if weighted:
        pairs /= np.sqrt(ev[ka, None, :] - eo[:, :, None])
    a = pairs.reshape(len(pairs), -1)
    expected = np.linalg.lstsq(a[ids].T, a.T, rcond=None)[0].T
    z = isdf.fit(o, v, ids, ka, np, energies=(eo, ev) if weighted else None)
    np.testing.assert_allclose(z, expected, atol=1e-12, rtol=0)


def test_duplicated_points_and_zero_gap():
    mesh = (1, 1, 2)
    o, v, eo, ev = data(mesh)
    ka = np.array([1, 0])
    ids = [5, 5, 0]
    z = isdf.fit(o, v, ids, ka, np, energies=(eo, ev))
    np.testing.assert_allclose(z[5], [0.5, 0.5, 0], rtol=0, atol=1e-12)
    ev[1, 0] = eo[0, 0]
    with pytest.raises(ValueError, match="gaps"):
        isdf.fit(o, v, ids, ka, np, energies=(eo, ev))


def test_fft_grams_complex_transfers():
    mesh = (2, 1, 3)
    o, v, _, _ = data(mesh)
    ids = np.array([1, 7, 19, 4, 28])
    indices = np.array([4, 0, 2])
    grams = isdf._fft_grams(mesh, o, v, ids, indices, np)
    for q, gram in zip(indices, grams, strict=True):
        ka = isdf.shift(mesh, np.arange(len(o)), q)
        a = np.einsum("kri,kra->rkia", o.conj(), v[ka]).reshape(31, -1)
        np.testing.assert_allclose(gram, a @ a[ids].conj().T, atol=1e-12, rtol=1e-13)
