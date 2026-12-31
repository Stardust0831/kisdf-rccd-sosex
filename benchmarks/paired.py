"""Benchmark one frozen fit with this tree and a pristine baseline package.

Extract the baseline via git archive --prefix=baseline/ 421b333 kisdf_rccd
in the benchmark directory. Both runs use one GPU in one process.
"""

import argparse
import ast
import inspect
import operator
import types
from collections import defaultdict
from pathlib import Path

import cupy as cp
import cupyx

from kisdf_rccd import convolution, sosex
from kisdf_rccd.bench import Peak, now
from kisdf_rccd.isdf import Factors
from kisdf_rccd.systems import orbitals

from .cuda_galerkin import save
from .laplace import solve


class Events(ast.NodeTransformer):
    """Bracket just fft.fftn and @ on the active stream in a separate pass."""

    def __init__(self):
        self.pairs = defaultdict(list)

    def record(self, name, function, *args, **kwargs):
        a, b = cp.cuda.Event(), cp.cuda.Event()
        a.record()
        result = function(*args, **kwargs)
        b.record()
        self.pairs[name].append((a, b))
        return result

    def times(self):
        cp.cuda.get_current_stream().synchronize()
        return {
            name: sum(cp.cuda.get_elapsed_time(a, b) for a, b in pairs) / 1000
            for name, pairs in self.pairs.items()
        }

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.MatMult):
            return ast.Call(
                ast.Name("_record", ast.Load()),
                [
                    ast.Constant("gemm"),
                    ast.Name("_matmul", ast.Load()),
                    node.left,
                    node.right,
                ],
                [],
            )
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "fftn":
            node.args[:0] = [ast.Constant("fft"), node.func]
            node.func = ast.Name("_record", ast.Load())
        return node

    def instrument(self, module):
        source = self.visit(ast.parse(inspect.getsource(module)))
        copy = types.ModuleType(module.__name__)
        copy.__dict__.update(vars(module), _matmul=operator.matmul, _record=self.record)
        # Recompile the already imported local module, with event brackets.
        exec(  # noqa: S102
            compile(ast.fix_missing_locations(source), module.__file__, "exec"),
            vars(copy),
        )
        return copy


def clear():
    cp.fft.config.get_plan_cache().clear()
    cp.get_default_memory_pool().free_all_blocks()


def benchmark(module, x, taus, precision):
    kw = {"bounds": "gram", "fft_precision": precision}
    clear()
    start = now()
    z, d, _ = solve(x, taus)
    ex = module.prepare(x, z, taus, **kw)
    gram = ex.bounds()
    ready = now()
    terms = ex.shells()
    stop = now()
    effective = getattr(ex, "fft_precision", precision)
    print(module.__name__, precision, stop - start, terms)
    del ex
    triangle = module.prepare(x, z, taus, bounds=True).bounds()
    del z

    clear()
    profile = Events()
    measured = profile.instrument(module)
    with Peak() as pool:
        z, _, _ = solve(x, taus)
        ex = measured.prepare(x, z, taus, **kw)
        ex.bounds()
        profile.pairs.clear()
        ex.shells()
        times = profile.times()
    stats = {
        "effective_precision": effective,
        "total_s": stop - start,
        "shells_s": stop - ready,
        "fft_s": times["fft"],
        "gemm_s": times["gemm"],
        "pool_mib": pool.peak / 2**20,
        "drpa_ha": d,
        "sosex_ha": float(terms.sum()),
        "fft_calls": len(profile.pairs["fft"]),
    }
    return stats, terms.get(), gram.get(), triangle.get()


def run(args):
    from baseline.kisdf_rccd import sosex as original

    args.directory.mkdir(exist_ok=True)
    args.output.mkdir(exist_ok=True)
    mf = orbitals(args.material, "dzvp", args.n, args.directory)
    x = Factors.build(mf, (args.n,) * 3, args.p, cp, weighted_fit=args.weighted_fit)
    taus = convolution.shared_taus(x, 2)
    # Compile kernels for both paths before timing, then clear plan caches.
    z, _, _ = solve(x, taus)
    for precision in args.precision:
        for mod in (original, sosex):
            ex = mod.prepare(x, z, taus, bounds="gram", fft_precision=precision)
            ex.bounds()
            ex.shells(0)
            del ex
    del z
    for precision in args.precision:
        key = f"{args.material}-{args.n}-{args.p}-{precision}-{int(args.weighted_fit)}"
        path = args.output / f"pair-{key}.csv"
        if path.exists():
            continue
        old, a, g, t = benchmark(original, x, taus, precision)
        new, b, h, u = benchmark(sosex, x, taus, precision)
        error = abs(b.sum() - a.sum())
        row = dict(
            material=args.material,
            n=args.n,
            p=x.o.shape[1],
            weighted_fit=args.weighted_fit,
            precision=precision,
            **{f"base_{k}": v for k, v in old.items()},
            **new,
            speedup=old["total_s"] / new["total_s"],
            abs_delta_ha=error,
            abs_delta_mev_atom=error * 13605.693,
            shell_delta_ha=max(abs(b - a)),
            gram_delta_ha=max(abs(h - g)),
            triangle_delta_ha=max(abs(u - t)),
            base_shells_ha=" ".join(map(str, a)),
            shells_ha=" ".join(map(str, b)),
        )
        print(row)
        save(path.with_suffix(".part"), [row])
        path.with_suffix(".part").replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material")
    parser.add_argument("n", type=int)
    parser.add_argument("p", type=int)
    parser.add_argument("--weighted-fit", action="store_true")
    parser.add_argument(
        "--precision", nargs="+", choices=("fp64", "fp32"), default=["fp64", "fp32"]
    )
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    with cupyx.errstate(linalg="raise"):
        run(parser.parse_args())
