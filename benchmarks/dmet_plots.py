"""Collect periodic embedding CSVs and regenerate the two benchmark figures."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from .plot import ROOT, read, save


def collect(source, pattern, name, count):
    rows = []
    for src in sorted(source.glob(pattern)):
        with src.open() as f:
            rows.extend(csv.DictReader(f))
    if len(rows) != count or any(r.keys() != rows[0].keys() for r in rows):
        raise ValueError(f"Incomplete {pattern} data")
    if name == "dmet_gamma":
        rows.sort(key=lambda r: int(r["atoms"]))
    with (ROOT / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def style(ax):
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(labelsize=9)


def convergence():
    data = read("dmet.csv")
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharex="col", sharey="row")
    fig.subplots_adjust(
        left=0.10, right=0.98, top=0.86, bottom=0.09, hspace=0.23, wspace=0.13
    )
    fig.suptitle(
        "Embedding errors against FFTDF at fixed total HF potential",
        weight="bold",
        fontsize=15,
    )
    for col, material in enumerate(("Si", "LiH", "BN")):
        axes[0, col].set_title(material, weight="bold")
        for row, (key, ylabel) in enumerate(
            (
                ("eri_max_ha", "Max ERI error (Ha)"),
                ("mp2_mev_atom", "|MP2 error| (meV/atom)"),
                ("ccsd_mev_atom", "|CCSD error| (meV/atom)"),
            )
        ):
            ax = axes[row, col]
            style(ax)
            for n, color in ((2, "#116c85"), (3, "#c35025")):
                for weighted, line, marker in ((False, "-", "o"), (True, "--", "s")):
                    values = data[
                        (data["material"] == material)
                        & (data["n"] == n)
                        & (data["weighted_fit"] == weighted)
                    ]
                    fit = "weighted" if weighted else "uniform"
                    ax.semilogy(
                        values["p"],
                        abs(values[key]),
                        ls=line,
                        marker=marker,
                        ms=5,
                        color=color,
                        label=f"{n}³   {fit}",
                        mfc="white" if weighted else color,
                    )
            ax.set_xticks(values["p"])
            if not col:
                ax.set_ylabel(ylabel, fontsize=10)
            if row == 2:
                ax.set_xlabel("Interpolation points")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.951),
        ncol=4,
        frameon=False,
    )
    save(fig, "dmet_convergence.png")


def precision():
    data = read("dmet_precision.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    fig.subplots_adjust(left=0.09, right=0.98, wspace=0.27, bottom=0.15, top=0.76)
    fig.suptitle(
        "V100   /   32 embedded orbitals   /   1,024 pair columns",
        weight="bold",
        fontsize=14,
    )
    palettes = (
        ("fp64", "FP64", "#344c60"),
        ("fp32", "FP32", "#09826f"),
        ("tc1", "FP16 × 1", "#b5472a"),
        ("tc2", "FP16 × 2", "#8064ae"),
        ("tc3", "FP16 × 3", "#c58816"),
    )
    for mode, label, color in palettes:
        a = data[data["mode"] == mode]
        line = {"marker": "o", "color": color, "lw": 2}
        if mode == "tc2":
            line.update(marker="s", ms=8)
        if mode == "tc3":
            line.update(ls="--", ms=4)
        axes[0].plot(a["p"], a["ms"], **line, label=label)
        if mode != "fp64":
            axes[1].semilogy(a["p"], abs(a["ccsd_mev_atom"]), **line)
    for ax, y in zip(
        axes,
        ("Two GEMMs including casts (ms)", "|CCSD shift vs FP64| (meV/atom)"),
        strict=True,
    ):
        style(ax)
        ax.set_xticks([256, 512, 1024])
        ax.set_xlabel("Interpolation points")
        ax.set_ylabel(y)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.90),
        ncol=5,
        frameon=False,
    )
    save(fig, "dmet_precision.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    src = parser.parse_args().collect
    if src:
        collect(src, "dmet-*.csv", "dmet", 52)
        collect(src, "matched-*.csv", "dmet_charge", 18)
        collect(src, "super-*.csv", "dmet_gamma", 4)
        collect(src, "precision.csv", "dmet_precision", 15)
    convergence()
    precision()
