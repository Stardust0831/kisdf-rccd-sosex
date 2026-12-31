"""Assemble the frozen-core and optical-limit tables from individual runs."""

import argparse
import csv
from pathlib import Path

import numpy as np

from kisdf_rccd.eos import fit_eos, infinite_mesh

from .long_wavelength import MATERIALS, VOLUMES

MEV = 27211.386 / 2
STAGES = ("bare", "drpa", "exx+drpa", "all")


def collect(directory, pattern, count):
    rows = []
    for path in sorted(directory.glob(pattern)):
        with path.open() as stream:
            rows.extend(csv.DictReader(stream))
    if len(rows) != count:
        raise ValueError(f"Expected {count} rows for {pattern}, got {len(rows)}")
    return rows


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def components(row, stage):
    ex, rest, d, s = (float(row[k + "_ha"]) for k in ("exx", "rest", "drpa", "sosex"))
    if stage != "bare":
        d += float(row["delta_drpa_ha"])
    if stage in ("exx+drpa", "all"):
        ex += float(row["delta_exx_ha"])
    if stage == "all":
        s += float(row["delta_t_ha"]) + float(row["delta_k_ha"])
    return [ex, rest, d, s, ex + rest + d + s]


def summarize(rows):
    predictions, fits = [], []
    for stage in STAGES:
        data = {
            (
                r["material"],
                int(r["p"]),
                int(r["n"]),
                float(r["lattice_A"]),
            ): components(r, stage)
            for r in rows
        }
        if len(data) != len(rows):
            raise ValueError("Repeated measurement")
        for name, p in [("Si", 156), ("Si", 312)] + [(m, 156) for m in MATERIALS]:
            si = name == "Si"
            n = np.arange(2, 6 if si else 5)
            a = 5.44 if si else next(key[-1] for key in data if key[0] == name)
            e = np.array([data[name, p, i, a] for i in n])
            ratio = (n[-1] ** -3.0 - n[-2] ** -3.0) / (n[-2] ** -3.0 - n[-3] ** -3.0)
            error = (e[-2] + ratio * (e[-2] - e[-3]) - e[-1]) * MEV
            predictions.append(
                {
                    "material": name,
                    "p": p,
                    "stage": stage,
                    "target_n": n[-1],
                    **dict(
                        zip(
                            ("exx", "rest", "drpa", "sosex", "total"),
                            error,
                            strict=True,
                        )
                    ),
                    "last_change": (e[-1, -1] - e[-2, -1]) * MEV,
                    "infinite_ha": infinite_mesh(n[-2:] ** 3, e[-2:, -1]),
                }
            )
            if not si:
                continue
            energy = np.array([[data[name, p, i, v][-1] for v in VOLUMES] for i in n])
            for label, curve in [
                *zip(map(str, n), energy, strict=True),
                ("345", infinite_mesh(n[1:] ** 3, energy[1:])),
                ("45", infinite_mesh(n[2:] ** 3, energy[2:])),
            ]:
                try:
                    lattice, bulk, residual = fit_eos(VOLUMES, curve)
                except ValueError as exc:
                    if "No minimum bracketed" not in str(exc):
                        raise
                    lattice = bulk = max_error = None
                else:
                    max_error = abs(residual).max() * MEV
                fits.append(
                    {
                        "p": p,
                        "stage": stage,
                        "mesh": label,
                        "a0_A": lattice,
                        "b0_GPa": bulk,
                        "max_error_meV_atom": max_error,
                        "bracketed": lattice is not None,
                    }
                )
    return predictions, fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, default=Path("benchmarks"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    energies = collect(args.directory, "*/energies-*.csv", 52)
    predictions, fits = summarize(energies)
    save(args.output / "q0.csv", energies)
    save(args.output / "q0_predictions.csv", predictions)
    save(args.output / "q0_eos.csv", fits)
    save(args.output / "q0_steps.csv", collect(args.directory, "*/steps.csv", 18))
    save(args.output / "frozen.csv", collect(args.directory, "core-*.csv", 66))


if __name__ == "__main__":
    main()
