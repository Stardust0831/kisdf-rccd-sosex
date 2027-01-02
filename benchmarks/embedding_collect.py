"""Collect completed BNO sweeps, O2 dissociation and signed-error curves."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pyscf.data.nist import HARTREE2EV

from benchmarks.open_molecules import save

COLORS = ("#5b6670", "#18806e", "#ca4921", "#254fb2")


def read(path, count):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != count:
        raise ValueError(f"Incomplete sweep in {path.name}")
    return rows


def oxygen(molecules):
    data = {(r["orbitals"], r["system"], r["threshold"]): r for r in molecules}
    for (orb, name, t), o in data.items():
        if name != "O":
            continue
        dimer = data[orb, "O2", t]
        out = {"orbitals": orb, "threshold": t}
        for field in ("dRPA", "dRPA_SOSEX", "embed_dRPA", "embed_SOSEX", "CCSD_T"):
            out[field] = (2 * float(o[field]) - float(dimer[field])) * HARTREE2EV
        yield out


def plot(groups, solids, path):
    keys = (
        ("cluster_meV_atom", "embed_dRPA_meV_atom", "embed_SOSEX_meV_atom")
        if solids
        else ("dRPA", "dRPA_SOSEX", "embed_dRPA", "embed_SOSEX")
    )
    labels = ["Cluster only"] if solids else ["dRPA", "dRPA + SOSEX"]
    labels += ["CCSD(T) in dRPA", "CCSD(T) in dRPA + SOSEX"]
    fig, axes = plt.subplots(2, 2 if solids else 3, figsize=(10 if solids else 13, 6.4))
    for ax, (title, rows) in zip(axes.flat, groups, strict=True):
        for i, key in enumerate(keys):
            y = np.array([float(r[key]) for r in rows])
            if not solids:
                y = 1000 * (y - float(rows[0]["CCSD_T"]))
            ax.plot(
                y,
                marker="o",
                label=labels[i],
                color=COLORS[i - len(keys)],
                ms=4,
                lw=2,
                linestyle="--" if not solids and i < 2 else "-",
            )
        ax.set_title(title, loc="left", fontsize=12, weight="bold")
        xticks = [r["threshold"] for r in rows]
        ticks = [
            "Full"
            if s == "0.0"
            else s
            if s == "DMET"
            else f"{float(s):.0e}".replace("e-0", "e-")
            for s in xticks
        ]
        ax.set_xticks(range(len(rows)), ticks, fontsize=9)
        ax.axhline(0, color="#475661", lw=0.8)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=6)
    fig.subplots_adjust(
        hspace=0.42, wspace=0.24, top=0.87, left=0.09, right=0.98, bottom=0.13
    )
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="upper center",
        ncols=len(keys),
        frameon=False,
    )
    fig.supylabel(
        "Error vs KCCSD (meV/atom)" if solids else "Error vs CCSD(T) (mHa)", fontsize=11
    )
    fig.supxlabel("BNO occupation threshold", fontsize=11)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def collect(source, out):
    molecules = [read(source / f"molecule-{i:02d}.csv", 6) for i in range(14)]
    for sweep in molecules:
        last = sweep[-1]
        if (
            max(
                abs(float(last[k]) - float(last["CCSD_T"]))
                for k in ("embed_dRPA", "embed_SOSEX")
            )
            > 1e-12
        ):
            raise ValueError("Failed full-space molecular limit")
    solids = [
        read(source / f"periodic-{name}-{n}.csv", 4)
        for n in (2, 3)
        for name in ("LiH", "Si", "BN", "SiC")
    ]
    flat = [r for group in molecules for r in group]
    save(out / "embedding_molecules.csv", flat)
    save(out / "embedding_oxygen.csv", list(oxygen(flat)))
    save(out / "embedding_periodic.csv", [r for group in solids for r in group])
    controls = [
        read(source / f"limit-{group[0]['system']}.csv", 1)[0] for group in solids[:4]
    ]
    save(out / "embedding_limits.csv", controls)
    titles = [
        "H6   1.4 Å",
        "C2H6   2.0 Å",
        "O2   HF",
        "O2   PBE",
        "H2O   PBE",
        "OH   PBE",
    ]
    plot(
        list(zip(titles, [molecules[i] for i in (9, 12, 2, 3, 5, 7)], strict=True)),
        False,
        out / "embedding_molecules.png",
    )
    plot(
        [(s[0]["system"], s) for s in solids[:4]], True, out / "embedding_periodic.png"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("benchmarks"))
    args = parser.parse_args()
    collect(args.source, args.out)
