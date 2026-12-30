"""Rebuild the three figures and print BM3 fits from the public CSV files."""

from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial import Polynomial

from kisdf_rccd.eos import fit_eos, infinite_mesh

ROOT = Path(__file__).resolve().parent
MEV = 13605.693122994  # Hartree per two-atom primitive cell to meV per atom
COLORS = ["#116c85", "#c35025", "#48398e"]


def read(name):
    return np.genfromtxt(
        ROOT / name, delimiter=",", names=True, dtype=None, encoding="utf8"
    )


def panels(title, labels):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    fig.suptitle(title, fontsize=15, weight="bold")
    for ax, label in zip(axes, labels):
        ax.set_title(label, pad=12, fontsize=12)
        ax.grid(axis="y", alpha=0.24)
        ax.spines[["right", "top"]].set_visible(False)
    return fig, axes


def save(fig, name):
    fig.savefig(ROOT / name, dpi=160, metadata={"Software": None})
    plt.close(fig)


def convergence():
    data = read("convergence.csv")
    si = data[(data["system"] == "Si") & (data["n"] == 4)]
    fig, axes = panels("Silicon  ·  DZVP  ·  4³ mesh", ["dRPA", "SOSEX"])
    for i, label in enumerate(["OV Gram", "Inverse gap"]):
        rows = np.sort(si[si["inverse_gap"] == i], order="points")
        p = rows["points"]
        ticks = [f"{a} to {b}" for a, b in pairwise(p)]
        for ax, key in zip(axes, ["drpa_Ha", "sosex_Ha"]):
            y = np.abs(np.diff(rows[key])) * MEV
            ax.plot(ticks, y, ["o-", "s--"][i], color=COLORS[i], label=label, lw=2)
    for ax in axes:
        ax.set(
            yscale="log",
            xlabel="Interpolation points",
            ylabel="Absolute change (meV / atom)",
        )
        ax.axhline(1, color="#778286", ls=":", lw=1.5)
        ax.legend(frameon=False)
    save(fig, "convergence.png")


def sosex():
    data = read("sosex.csv")
    fig, axes = panels(
        "SOSEX on V100  ·  Si DZVP  ·  208 points", ["Error vs rank", "Speed vs error"]
    )
    for i, n in enumerate([3, 4]):
        rows = data[data["n"] == n]
        full = rows[rows["threshold"] == 0][0]
        rows = rows[rows["mean_rank"] < full["mean_rank"]]
        rank = rows["mean_rank"]
        err = np.abs(rows["sosex_Ha"] - full["sosex_Ha"]) * MEV
        speed = rows["two_fft_s"] / (rows["one_fft_s"] + rows["svd_s"])
        for ax, x, y in [(axes[0], rank, err), (axes[1], err, speed)]:
            ax.plot(x, y, ["o-", "s--"][i], color=COLORS[i], label=f"{n}³ mesh", lw=2)
        if n == 4:
            for x, y, threshold in zip(rank, err, rows["threshold"]):
                axes[0].annotate(
                    f"{threshold:.0%}",
                    (x, y),
                    xytext=(7, 4),
                    textcoords="offset points",
                    color=COLORS[i],
                )
    axes[0].set(
        yscale="log",
        xlim=(55, 216),
        xlabel="Mean retained rank",
        ylabel="Absolute error (meV / atom)",
    )
    axes[1].set(
        xscale="log",
        xlabel="Absolute error (meV / atom)",
        ylabel="Speedup over two FFTs, incl. SVD",
    )
    for ax in axes:
        ax.legend(frameon=False)
    save(fig, "sosex.png")


def eos():
    data = read("si_eos.csv")
    a = np.unique(data["lattice_A"])
    volumes = a**3 / 4
    grid = np.linspace(a.min(), a.max(), 250)
    totals = []
    for n in (3, 4, 5):
        rows = np.sort(data[data["n"] == n], order="lattice_A")
        np.testing.assert_array_equal(a, rows["lattice_A"])
        rpa = rows["reference_Ha"] + rows["drpa_Ha"]
        totals.append([rows["pbe_Ha"], rpa, rpa + rows["sosex_Ha"]])
    totals = np.asarray(totals)
    fig, axes = panels(
        "Diamond silicon  ·  DZVP  ·  BM3", ["5³ mesh", "4³ and 5³ extrapolation"]
    )
    for ax, meshes in [(None, [3, 4]), (axes[0], [5]), (axes[1], [4, 5])]:
        values = totals[np.asarray(meshes) - 3].reshape(len(meshes), -1)
        energy = (
            values[0]
            if len(meshes) == 1
            else infinite_mesh(np.asarray(meshes) ** 3, values)
        )
        for color, label, y in zip(
            COLORS, ["PBE", "EXX + dRPA", "EXX + dRPA + SOSEX"], energy.reshape(3, -1)
        ):
            a0, b0, residual = fit_eos(a, y)
            print(
                meshes,
                label,
                f"{a0:.5f} Å, {b0:.2f} GPa, max residual {max(abs(residual)) * MEV:.4f} meV/atom",
            )
            if ax is None:
                continue
            curve = Polynomial.fit(volumes ** (-2 / 3), y, 3)
            base = curve((a0**3 / 4) ** (-2 / 3))
            ax.plot(
                grid,
                (curve((grid**3 / 4) ** (-2 / 3)) - base) * MEV,
                color=color,
                label=label,
                lw=2,
            )
            ax.scatter(a, (y - base) * MEV, color=color, edgecolors="white", zorder=3)
            ax.scatter(a0, 0, marker="x", color=color, zorder=4)
    for ax in axes:
        ax.set(
            xlabel="Lattice constant (Å)",
            ylabel="Energy from minimum (meV / atom)",
            ylim=(-4, None),
        )
        ax.legend(frameon=False, loc="upper center", fontsize=9)
    save(fig, "si_eos.png")


if __name__ == "__main__":
    convergence()
    sosex()
    eos()
