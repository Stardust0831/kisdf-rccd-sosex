"""Independent checks for deterministic point selection, compression and EOS."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg.lapack import dpstrf

from kisdf_rccd.compressed import singular_factors, truncate, woodbury
from kisdf_rccd.eos import HA_A3_GPA, exact_exchange, fit_eos, infinite_mesh
from kisdf_rccd.isdf import band_energies, select


def test_zero_padding_does_not_set_frequency_scale():
    mf = SimpleNamespace(
        mo_energy=[[0.0, 1.0, 2.0, 1e30]],
        mo_occ=[[2, 0, 0, 0]],
        mo_coeff=np.eye(4)[None, :3],
    )
    d = band_energies(mf)[0, 1:]
    u = np.array([[1.0], [0.5], [0.0]])
    e, f = woodbury(d, u)
    ref, g = woodbury(d[:2], u[:2])
    assert abs(e - ref) < 1e-14
    np.testing.assert_allclose((f @ f.T)[:2, :2], g @ g.T, rtol=0, atol=1e-14)


@pytest.mark.parametrize("weighted", [False, True])
def test_all_grid_pivots(weighted):
    rng = np.random.default_rng(42)
    o = rng.normal(size=(3, 41, 2)) + 1j * rng.normal(size=(3, 41, 2))
    v = rng.normal(size=(3, 41, 4)) + 1j * rng.normal(size=(3, 41, 4))
    eo, ev = -rng.random((3, 2)), rng.random((3, 4))
    x = o.transpose(1, 0, 2).reshape(41, -1)
    y = v.transpose(1, 0, 2).reshape(41, -1)
    pairs = x.conj()[:, :, None] * y[:, None, :]
    if weighted:
        pairs /= np.sqrt(ev.ravel() - eo.ravel()[:, None])
    a = pairs.reshape(41, -1)
    _, piv, _, _ = dpstrf((a @ a.conj().T).real)
    energies = (eo, ev) if weighted else None
    ids = select(o, v, 20, energies=energies)
    np.testing.assert_array_equal(ids, piv[:20] - 1)
    np.testing.assert_array_equal(ids[:10], select(o, v, 10, energies=energies))


def test_singular_truncation():
    rng = np.random.default_rng(25)
    f = rng.normal(size=(25, 9)) + 1j * rng.normal(size=(25, 9))
    f *= np.geomspace(1, 1e-5, 9)
    z, sigma = singular_factors(f)
    u, s, _ = np.linalg.svd(f, full_matrices=False)
    for tol in (0.0, 1e-2, 3e-3, 1e-3, 1e-4):
        g = truncate(z, sigma, tol)
        keep = s >= tol * s[0]
        exact = u[:, keep] * s[keep]
        assert g.shape == exact.shape
        np.testing.assert_allclose(
            g @ g.conj().T, exact @ exact.conj().T, atol=1e-13, rtol=0
        )


def test_finite_size_and_birch_murnaghan():
    nk = np.array([8, 27, 64])
    ref = np.array([-0.31, 0.09])
    e = ref + np.array([0.75, -0.12]) / nk[:, None]
    np.testing.assert_allclose(infinite_mesh(nk, e), ref, atol=1e-15, rtol=0)
    with pytest.raises(ValueError):
        infinite_mesh([8, 8], e[:2])
    a0, b0 = 5.43, 98.0
    a = np.linspace(5.25, 5.6, 5)
    strain = (a0 / a) ** 2 - 1
    energy = -8 + (9 / 16) * (a0**3 / 4) * (b0 / HA_A3_GPA) * (
        2 * strain**2 + 0.3 * strain**3
    )
    ae, be, err = fit_eos(a, energy)
    assert abs(ae - a0) < 1e-11 and abs(be - b0) < 1e-8
    assert max(abs(err)) < 1e-13
    with pytest.raises(ValueError, match="bracketed"):
        fit_eos(a, a ** (-2))


@pytest.mark.slow
def test_exx_ewald_and_pbe_energy(tmp_path):
    from pyscf.pbc import scf

    from kisdf_rccd.systems import orbitals

    mf = orbitals("LiH", "szv", 2, tmp_path)
    hf = scf.KRHF(mf.cell, mf.kpts, exxdiv="ewald")
    dm = mf.make_rdm1()
    e = mf.e_tot - mf.scf_summary["exc"] + exact_exchange(mf, (2,) * 3)
    assert abs(e - hf.energy_tot(dm=dm)) < 1e-8
