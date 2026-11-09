"""Generate databases of wreathed orthosymplectic (B-type) star quivers.

For a T_rho^sigma[SO(2r+1)] tail with fundamental dimension N = 2r + 1 and Lie
algebra rank r, sigma is a B-partition of N (governing the flavor symmetries)
and rho is a C-partition of N - 1 = 2r (parametrizing the Langlands dual
USp(2r) and governing the gauge ranks). Keeping sigma = [1^N] fixed to the full
B-partition preserves the maximal SO(2r+1) flavor node on each leg so all T
tails can be gauged at a common central SO(2r+1) node. This script enumerates
T-tuples of C-partitions rho^(i) of N - 1 = 2r while keeping sigma = [1^N]
full, extracts all closed subgroups Gamma subset Aut(Q) for each good star
quiver Q, and evaluates the wreathed Coulomb branch Hilbert series and its
Z_2-reduced plethystic logarithm.
"""

import argparse
import contextlib
import gc
import itertools
import json
import os
import signal
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import sympy as sp
from tqdm import tqdm

from mqtools import get_partitions, omega_z2_replace, star_quiver
from mqtools.hilbert_series.branches.coulomb.utils import _clear_coulomb_caches


def init_worker() -> None:
    """Ignore `SIGINT` in workers so the parent process handles interrupts."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def process_wreathing(
    args: tuple[list[list[int]], list[list[tuple[int, ...]]], int, bool],
) -> dict[str, Any]:
    """Evaluate the wreathed Coulomb branch Hilbert series for one subgroup.

    Args:
        args (tuple[list[list[int]], list[list[tuple[int, ...]]], int, bool]):
            4-tuple `(tail_config, subgroup_cycles, max_order, refine)`
            specifying the `C`-partitions `rho^(i)` of `2r = N - 1` (with
            `sigma = [1^N]` kept as the full `B`-partition), permutation
            cycles of `Gamma`, monopole truncation order, and discrete
            `Z_2` refinement flag.

    Returns:
        dict[str, Any]: Dictionary containing the partition list, quaternionic
        moduli space dimensions `dim_H(M_C)` and `dim_H(M_H)`, subgroup order
        `|Gamma|`, cycle list, identified global and manifest symmetry
        algebras, and serialized Hilbert series and plethystic logarithm
        expansions (or an `"error"` diagnostic key on failure).
    """
    tail_config, subgroup_cycles, max_order, refine = args

    try:
        q = star_quiver(list(tail_config), central_node_type="SO_odd")
    except (ValueError, TypeError, KeyError) as exc:
        return {"error": f"Failed to merge partitions {tail_config}: {exc}"}

    try:
        algebra_str = ""
        manifest_algebra_str = ""

        if refine:
            hs_ref = q.wreathed_hs(
                order=max_order,
                group=subgroup_cycles,
                refined=True,
                double_charge=True,
            )
            hs = hs_ref.unrefine()
        else:
            hs_ref = None
            hs = q.wreathed_hs(
                order=max_order,
                group=subgroup_cycles,
                refined=False,
                double_charge=True,
            )

        if hs[0] != 1:
            return {
                "secretly_bad": True,
                "error": (
                    "Quiver is secretly bad (flat directions at t^0). Skipping."
                ),
            }

        pl_val = hs.pl(order=2 * max_order)
        pl_ref = (
            omega_z2_replace(hs_ref.pl(order=2 * max_order))
            if hs_ref is not None
            else None
        )
        with contextlib.suppress(
            ValueError, TypeError, KeyError, ArithmeticError
        ):
            target_hs = hs_ref if hs_ref is not None else hs
            match = target_hs.identify_algebra(
                nodes=q, orthosymplectic=True, use_pl=True, power=2
            )
            if isinstance(match, dict):
                algebra_str = str(match.algebra)
                manifest_algebra_str = str(match.manifest_algebra)

        return {
            "partitions": tail_config,
            "dim_CB": q.dim_cb(),
            "dim_HB": q.dim_hb(),
            "wreathing_group_order": len(subgroup_cycles),
            "wreathing_group": subgroup_cycles,
            "algebra": algebra_str,
            "manifest_algebra": manifest_algebra_str,
            "hs": str(hs),
            "pl": str(pl_val),
            "hs_refined": str(hs_ref) if hs_ref is not None else "",
            "pl_refined": str(pl_ref) if pl_ref is not None else "",
        }
    except (ValueError, TypeError, KeyError, ArithmeticError, MemoryError) as e:
        if isinstance(e, ValueError) and (
            "must start with 1 (the constant term)" in str(e)
        ):
            return {
                "secretly_bad": True,
                "error": (
                    "Quiver is secretly bad (flat directions at t^0). Skipping."
                ),
            }
        return {
            "error": (
                f"Failed to compute HS for {tail_config} with subgroup size "
                f"{len(subgroup_cycles)}: {e}"
            )
        }
    finally:
        _clear_coulomb_caches()
        sp.core.cache.clear_cache()
        gc.collect()


def main() -> None:
    """Parse command-line arguments and execute parallel database generation."""

    def sigterm_handler(_signum: int, _frame: Any) -> None:
        """Convert `SIGTERM` into `KeyboardInterrupt` for clean shutdown.

        Args:
            _signum (int): Signal number.
            _frame (Any): Current stack frame.

        Raises:
            KeyboardInterrupt: Always raised to trigger worker cleanup.
        """
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, sigterm_handler)

    parser = argparse.ArgumentParser(
        description=(
            "Generate Wreathed B-type Star Quiver Database "
            "(central SO(2r+1) node with T_rho[SO(2r+1)] tails, N = 2r + 1)"
        )
    )
    size_group = parser.add_mutually_exclusive_group(required=True)
    size_group.add_argument(
        "--N",
        type=int,
        nargs="+",
        help=(
            "List of odd fundamental vector dimensions N = 2r + 1 of SO(2r+1) "
            "(e.g. --N 3 5 7 for SO(3), SO(5), SO(7))"
        ),
    )
    size_group.add_argument(
        "--rank",
        "-r",
        type=int,
        nargs="+",
        help=(
            "List of Lie algebra ranks r of B_r = so(2r+1), automatically "
            "setting N = 2r + 1 (e.g. --rank 1 2 3 for SO(3), SO(5), SO(7))"
        ),
    )
    parser.add_argument(
        "--T",
        type=int,
        nargs="+",
        required=True,
        help="List of number of tails",
    )
    parser.add_argument(
        "--max_order", type=int, default=8, help="Maximum order for t expansion"
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="databases/",
        help="Output directory path",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count(),
        help="Number of parallel workers",
    )
    parser.add_argument(
        "--only_full",
        action="store_true",
        help=(
            "Only consider the full partition rho = [1...1] for all tails "
            "(sigma is always kept as the full partition [1...1])"
        ),
    )
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Compute refined Hilbert Series and PL",
    )
    args = parser.parse_args()

    if args.rank is not None:
        for r in args.rank:
            if r < 1:
                parser.error(
                    f"Invalid --rank {r} for B_r = so(2r+1): rank r must be "
                    "a positive integer >= 1."
                )
        n_values = [2 * r + 1 for r in args.rank]
    else:
        for n in args.N:
            if n < 3 or n % 2 == 0:
                parser.error(
                    f"Invalid --N {n} for B-type SO(2r+1): --N specifies the "
                    "odd fundamental vector dimension N = 2r + 1 >= 3 "
                    "(e.g. --N 3 5 7), or pass the Lie algebra rank r via "
                    "--rank (e.g. --rank 1 2 3)."
                )
        n_values = list(args.N)

    os.makedirs(args.out_dir, exist_ok=True)

    executor: ProcessPoolExecutor | None = None
    interrupted = False
    try:
        for n in n_values:
            r_rank = (n - 1) // 2
            for t_tails in args.T:
                output_file = os.path.join(
                    args.out_dir,
                    f"B_star_N{n}_T{t_tails}_O{2 * args.max_order}.json",
                )
                print(
                    f"\nProcessing B_{r_rank} = SO({n}) star quivers: "
                    f"fundamental dim N={n}, rank r={r_rank}, T={t_tails}",
                    flush=True,
                )

                partitions = get_partitions(n - 1, algebra="C")
                print(
                    f"Found {len(partitions)} C-type rho partitions of "
                    f"{n - 1} = 2*{r_rank} for T_rho[SO({n})] "
                    f"(keeping sigma=[1^{n}] full)",
                    flush=True,
                )

                if args.only_full:
                    full_partition = [1] * (n - 1)
                    tail_configs = [tuple([full_partition] * t_tails)]
                    print(
                        "Restricted to only full partitions. "
                        "Found 1 unique combination.",
                        flush=True,
                    )
                else:
                    tail_configs = list(
                        itertools.combinations_with_replacement(
                            partitions, t_tails
                        )
                    )
                    print(
                        f"Found {len(tail_configs)} unique combinations "
                        f"of {t_tails} tails.",
                        flush=True,
                    )

                tasks_to_run = []
                for config in tqdm(
                    tail_configs,
                    desc="Validating quivers and extracting subgroups",
                ):
                    try:
                        q = star_quiver(
                            list(config), central_node_type="SO_odd"
                        )
                    except (ValueError, TypeError, KeyError):
                        continue

                    if q.classify_quiver() == "Bad":
                        continue

                    for subgroup in q.get_subgroups():
                        tasks_to_run.append(
                            (
                                list(config),
                                list(subgroup),
                                args.max_order,
                                args.refine,
                            )
                        )

                tasks_to_run.sort(key=lambda item: len(item[1]))
                print(
                    f"Total wreathing tasks to compute: {len(tasks_to_run)}",
                    flush=True,
                )
                if not tasks_to_run:
                    print(
                        "No tasks for this combination. Skipping.", flush=True
                    )
                    continue

                print(
                    f"Computing HS for B_{r_rank} = SO({n}) "
                    f"(N={n}, r={r_rank}), T={t_tails}...",
                    flush=True,
                )
                results = []
                executor = ProcessPoolExecutor(
                    max_workers=args.workers,
                    initializer=init_worker,
                )
                try:
                    future_to_task = {
                        executor.submit(process_wreathing, task): task
                        for task in tasks_to_run
                    }

                    for future in tqdm(
                        as_completed(future_to_task),
                        total=len(tasks_to_run),
                        desc="Computing HS",
                    ):
                        future_to_task.pop(future, None)
                        res = future.result()
                        if "secretly_bad" in res:
                            print(f"Warning: {res['error']}", flush=True)
                        elif "error" in res:
                            print(
                                f"Error in worker: {res['error']}",
                                flush=True,
                            )
                        else:
                            results.append(res)
                finally:
                    if not interrupted and executor is not None:
                        executor.shutdown(wait=True)
                        executor = None

                print(f"Sorting database for N={n}, T={t_tails}...", flush=True)
                results.sort(
                    key=lambda x: (
                        -x["dim_CB"],
                        x["partitions"],
                        x["wreathing_group_order"],
                    )
                )

                print(
                    f"Saving final database ({len(results)} records) to "
                    f"{output_file}...",
                    flush=True,
                )
                payload = json.dumps(results, indent=2)
                tmp_file = f"{output_file}.tmp.{os.getpid()}"
                with open(tmp_file, "w", encoding="utf-8") as f:
                    f.write(payload)
                os.replace(tmp_file, output_file)
                print("Done with current combination!", flush=True)

    except KeyboardInterrupt:
        interrupted = True
        print(
            "\nInterrupted by user! Terminating workers forcefully...",
            flush=True,
        )
        try:
            procs = list((getattr(executor, "_processes", None) or {}).values())
            for p in procs:
                with contextlib.suppress(OSError):
                    if p.pid is not None:
                        os.kill(p.pid, signal.SIGKILL)
            if executor is not None:
                with contextlib.suppress(Exception):
                    executor.shutdown(wait=False, cancel_futures=True)
        finally:
            os._exit(130)
    finally:
        if not interrupted and executor is not None:
            executor.shutdown(wait=True)


if __name__ == "__main__":
    main()
