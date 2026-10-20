r"""Generate databases of wreathed orthosymplectic ($B$-type) star quivers.

For a $T^{\sigma}_{\rho}[\text{SO}(2r+1)]$ tail with $N = 2r+1$, $\sigma$ is a
$B$-partition of $N$ (governing the flavor symmetries) and $\rho$ is a
$C$-partition of $N - 1 = 2r$ (parametrizing the Langlands dual
$\text{USp}(2r)$ and governing the gauge ranks). Keeping $\sigma = [1^N]$
fixed to the full $B$-partition preserves the maximal $\text{SO}(2r+1)$ flavor
node on each leg so all $T$ tails can be gauged at a common central
$\text{SO}(2r+1)$ node. This script enumerates $T$-tuples of $C$-partitions
$\rho^{(i)}$ of $N - 1 = 2r$ while keeping $\sigma = [1^N]$ full, extracts all
closed subgroups $\Gamma \subset \text{Aut}(\mathcal{Q})$ for each good star
quiver $\mathcal{Q}$, and evaluates the wreathed Coulomb branch Hilbert series
and its $\mathbb{Z}_2$-reduced plethystic logarithm.
"""

import argparse
import contextlib
import itertools
import json
import os
import signal
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

from tqdm import tqdm

from mqtools import get_partitions, omega_z2_replace, star_quiver


def init_worker() -> None:
    """Ignore `SIGINT` in workers so the parent process handles interrupts."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def process_wreathing(
    args: tuple[list[list[int]], list[list[tuple[int, ...]]], int, bool],
) -> dict[str, Any]:
    r"""Evaluate the wreathed Coulomb branch Hilbert series for one subgroup.

    Args:
        args (tuple[list[list[int]], list[list[tuple[int, ...]]], int, bool]):
            4-tuple `(tail_config, subgroup_cycles, max_order, refine)`
            specifying the $C$-partitions $\rho^{(i)}$ of $2r = N - 1$ (with
            $\sigma = [1^N]$ kept as the full $B$-partition), permutation
            cycles of $\Gamma$, monopole truncation order, and discrete
            $\mathbb{Z}_2$ refinement flag.

    Returns:
        dict[str, Any]: Dictionary containing the partition list, quaternionic
        moduli space dimensions $\dim_{\mathbb{H}}\mathcal{M}_C$ and
        $\dim_{\mathbb{H}}\mathcal{M}_H$, subgroup order $|\Gamma|$, cycle
        list, and serialized Hilbert series and plethystic logarithm expansions
        (or an `"error"` diagnostic key on failure).
    """
    tail_config, subgroup_cycles, max_order, refine = args

    try:
        q = star_quiver(list(tail_config), central_node_type="SO_odd")
    except (ValueError, TypeError, KeyError) as exc:
        return {"error": f"Failed to merge partitions {tail_config}: {exc}"}

    try:
        if refine:
            hs_ref = q.wreathed_hs(
                order=max_order,
                group=subgroup_cycles,
                refined=True,
                double_charge=True,
            )
            hs = hs_ref
        else:
            hs_ref = None
            hs = q.wreathed_hs(
                order=max_order,
                group=subgroup_cycles,
                refined=False,
                double_charge=True,
            )

        pl_val = omega_z2_replace(hs.pl(order=2 * max_order))
        pl_ref = pl_val if hs_ref is not None else None

        return {
            "partitions": tail_config,
            "dim_CB": q.dim_cb(),
            "dim_HB": q.dim_hb(),
            "wreathing_group_order": len(subgroup_cycles),
            "wreathing_group": subgroup_cycles,
            "hs": str(hs.collect()),
            "pl": str(pl_val.collect()),
            "hs_refined": str(hs_ref.collect()) if hs_ref is not None else "",
            "pl_refined": str(pl_ref.collect()) if pl_ref is not None else "",
        }
    except (ValueError, TypeError, KeyError, ArithmeticError, MemoryError) as e:
        if isinstance(e, ValueError) and (
            "must start with 1 (the constant term)" in str(e)
        ):
            return {
                "secretly_bad": True,
                "error": (
                    "Quiver is secretly bad (flat directions at t^0). "
                    "Skipping."
                ),
            }
        return {
            "error": (
                f"Failed to compute HS for {tail_config} with subgroup size "
                f"{len(subgroup_cycles)}: {e}"
            )
        }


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
        description="Generate Wreathed B-type Star Quiver Database"
    )
    parser.add_argument(
        "--N",
        type=int,
        nargs="+",
        required=True,
        help="List of N parameters (defining dimension 2r+1 of SO(2r+1))",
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

    os.makedirs(args.out_dir, exist_ok=True)

    executor = ProcessPoolExecutor(
        max_workers=args.workers, initializer=init_worker
    )

    try:
        for n in args.N:
            for t_tails in args.T:
                output_file = os.path.join(
                    args.out_dir,
                    f"B_star_N{n}_T{t_tails}_O{2 * args.max_order}.json",
                )
                print(f"\nProcessing N={n}, T={t_tails}")

                partitions = get_partitions(n - 1, algebra="C")
                print(
                    f"Found {len(partitions)} C-type rho partitions of "
                    f"{n - 1} for T_rho[SO({n})] (keeping sigma=[1^{n}] full)"
                )

                if args.only_full:
                    full_partition = [1] * (n - 1)
                    tail_configs = [tuple([full_partition] * t_tails)]
                    print(
                        "Restricted to only full partitions. "
                        "Found 1 unique combination."
                    )
                else:
                    tail_configs = list(
                        itertools.combinations_with_replacement(
                            partitions, t_tails
                        )
                    )
                    print(
                        f"Found {len(tail_configs)} unique combinations "
                        f"of {t_tails} tails."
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

                    if q.classify_quiver() != "Good":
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

                print(f"Total wreathing tasks to compute: {len(tasks_to_run)}")
                if not tasks_to_run:
                    print("No tasks for this combination. Skipping.")
                    continue

                print(f"Computing HS for N={n}, T={t_tails}...")
                results = []
                future_to_task = {
                    executor.submit(process_wreathing, task): task
                    for task in tasks_to_run
                }

                for future in tqdm(
                    as_completed(future_to_task),
                    total=len(tasks_to_run),
                    desc="Computing HS",
                ):
                    res = future.result()
                    if "secretly_bad" in res:
                        print(f"Warning: {res['error']}")
                    elif "error" in res:
                        print(f"Error in worker: {res['error']}")
                    else:
                        results.append(res)

                print(f"Sorting database for N={n}, T={t_tails}...")
                results.sort(
                    key=lambda x: (
                        -x["dim_CB"],
                        x["partitions"],
                        x["wreathing_group_order"],
                    )
                )

                print(f"Saving final database to {output_file}...")
                with open(output_file, "w") as f:
                    json.dump(results, f, indent=2)
                print("Done with current combination!")

    except KeyboardInterrupt:
        print("\nInterrupted by user! Terminating workers forcefully...")
        executor.shutdown(wait=False, cancel_futures=True)
        for p in executor._processes.values():
            with contextlib.suppress(OSError):
                os.kill(p.pid, signal.SIGKILL)
        os._exit(130)
    finally:
        executor.shutdown(wait=True)


if __name__ == "__main__":
    main()
