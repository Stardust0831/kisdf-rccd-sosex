"""Compare with a separate 'git archive --prefix=baseline/ f018c4e kisdf_rccd'."""

import argparse
from pathlib import Path

import cupy as cp
import numpy as np
from baseline.kisdf_rccd import convolution as ref_conv
from baseline.kisdf_rccd import scan as ref_scan
from baseline.kisdf_rccd import sosex as ref_sosex

from kisdf_rccd import convolution, scan, sosex
from kisdf_rccd.systems import orbitals


def arrays(mf, xp, weighted, driver, conv, exchange, **opts):
    core = {"frozen": opts["frozen"]} if "frozen" in opts else {}
    fit = driver.Factors.build(mf, (2,) * 3, 32, xp, weighted_fit=weighted, **core)
    for key in ("eo", "ev", "o", "v", "kernel"):
        yield getattr(fit, key)
    times = conv.shared_taus(fit, 2)
    z = conv.solve_cores(fit, times)
    yield z
    yield exchange.prepare(fit, z, times).shells()
    energy = driver.correlation(mf, 2, 4, False, xp, weighted_fit=weighted, **opts)
    yield np.array([[r["d"], r["dt"], r["cuts"][0.0]["x"]] for r in energy["rows"]])


def compare(mf, xp):
    for weighted in (False, True):
        baseline = list(arrays(mf, xp, weighted, ref_scan, ref_conv, ref_sosex))
        for frozen in (0, None):
            result = arrays(
                mf, xp, weighted, scan, convolution, sosex, frozen=frozen, q0=False
            )
            for index, (old, new) in enumerate(zip(baseline, result, strict=True)):
                if (
                    old.shape != new.shape
                    or old.dtype != new.dtype
                    or old.tobytes() != new.tobytes()
                ):
                    raise AssertionError((xp.__name__, weighted, frozen, index))
            print("identical", xp.__name__, weighted, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    path = parser.parse_args().directory
    path.mkdir(exist_ok=True)
    mf = orbitals("Si", "dzvp", 2, path)
    for xp in (np, cp):
        compare(mf, xp)
