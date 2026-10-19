"""
Script: generate_B_star_wreathed_db.py
Description:
    Generates a database of B-type star-shaped quivers with a central node SO(2N+1) and T tails.
    For each unique combination of partitions (tails), computes all possible wreathing
    subgroups and computes the wreathed Coulomb Branch Hilbert Series.

Usage:
    python generate_B_star_wreathed_db.py --N 3 5 --T 3 --max_order 8 --out_dir databases/
"""

import argparse
import json
import os
import itertools
import signal
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import sympy as sp
from tqdm import tqdm

from mqtools.generation.search import get_partitions
from mqtools.generation.merging import TRhoSigmaMerger
from mqtools.analysis import (
    get_symmetries,
    generate_subgroup,
    find_all_subgroups,
)
from mqtools.hilbert_series.branches.coulomb import (
    hilbert_series_coulomb_branch_wreathed,
)
from mqtools.hilbert_series.utils.plethystics import pl
from mqtools.hilbert_series.utils.utils import (
    collect_expansion,
    omega_z2_replace,
)


def init_worker():
    """Ignore SIGINT in workers so the parent can handle it cleanly."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def process_wreathing(args):
    """Worker function to process a single quiver and subgroup combination."""
    tail_config, subgroup_cycles, max_order, refine = args

    try:
        # Reconstruct the quiver in the worker process
        q = TRhoSigmaMerger.merge(list(tail_config), central_node_type="SO_odd")
    except Exception as e:
        return {"error": f"Failed to merge partitions {tail_config}: {e}"}

    t = sp.Symbol("t")
    w = sp.Symbol("w")

    try:
        if refine:
            hs_ref_result = hilbert_series_coulomb_branch_wreathed(
                q,
                group=subgroup_cycles,
                order=max_order,
                as_list=False,
                double_charge=True,
                refined=True,
            )

            if isinstance(hs_ref_result, tuple):
                hs_ref = hs_ref_result[0] + w * hs_ref_result[1]
            else:
                hs_ref = hs_ref_result

            hs_ref = sp.series(hs_ref, t, 0, 2 * max_order + 1).removeO()
            pl_ref = pl(hs_ref, variables=[t], order=2 * max_order)

            if w in hs_ref.free_symbols or isinstance(hs_ref_result, tuple):
                pl_ref = omega_z2_replace(pl_ref, w)

            fugacities = hs_ref.free_symbols - {t, w}
            hs = (
                hs_ref.subs({f: 1 for f in fugacities})
                if fugacities
                else hs_ref
            )
        else:
            hs_result = hilbert_series_coulomb_branch_wreathed(
                q,
                group=subgroup_cycles,
                order=max_order,
                as_list=False,
                double_charge=True,
                refined=False,
            )

            if isinstance(hs_result, tuple):
                hs = hs_result[0] + w * hs_result[1]
            else:
                hs = hs_result

            hs = sp.series(hs, t, 0, 2 * max_order + 1).removeO()

        try:
            pl_val = pl(hs, variables=[t], order=2 * max_order)
        except ValueError as ve:
            if "must start with 1 (the constant term)" in str(ve):
                return {
                    "secretly_bad": True,
                    "error": (
                        "Quiver is secretly bad (flat directions at t^0). "
                        "Skipping."
                    ),
                }
            raise

        if w in hs.free_symbols:
            pl_val = omega_z2_replace(pl_val, w)

        result = {
            "partitions": tail_config,
            "dim_CB": q.dim_cb(),
            "dim_HB": q.dim_hb(),
            "wreathing_group_order": len(subgroup_cycles),
            "wreathing_group": subgroup_cycles,
            "hs": str(collect_expansion(hs, t)),
            "pl": str(collect_expansion(pl_val, t)),
            "hs_refined": str(collect_expansion(hs_ref, t)) if refine else "",
            "pl_refined": str(collect_expansion(pl_ref, t)) if refine else "",
        }

        return result
    except Exception as e:
        return {
            "error": f"Failed to compute HS for {tail_config} with subgroup size {len(subgroup_cycles)}: {e}"
        }


def main():
    def sigterm_handler(signum, frame):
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
        help="List of N parameters (where N is the defining representation dimension 2r+1)",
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
        help="Only consider the full partition [1...1] for all tails",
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
                    f"Found {len(partitions)} C-type partitions of {n - 1} for SO({n})"
                )

                if args.only_full:
                    full_partition = [1] * (n - 1)
                    tail_configs = [tuple([full_partition] * t_tails)]
                    print(
                        f"Restricted to only full partitions. Found 1 unique combination."
                    )
                else:
                    tail_configs = list(
                        itertools.combinations_with_replacement(
                            partitions, t_tails
                        )
                    )
                    print(
                        f"Found {len(tail_configs)} unique combinations of {t_tails} tails."
                    )

                tasks_to_run = []
                for config in tqdm(
                    tail_configs,
                    desc="Validating quivers and extracting subgroups",
                ):
                    try:
                        q = TRhoSigmaMerger.merge(
                            list(config), central_node_type="SO_odd"
                        )
                    except Exception:
                        continue

                    if q.classify_quiver() != "Good":
                        continue

                    generators = get_symmetries(q)
                    nodes = list(q.graph.nodes())
                    full_group = generate_subgroup(generators, nodes)
                    all_subgroups = find_all_subgroups(full_group, nodes)

                    for subgroup in all_subgroups:
                        tasks_to_run.append(
                            (
                                list(config),
                                subgroup,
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
            try:
                os.kill(p.pid, signal.SIGKILL)
            except Exception:
                pass
        os._exit(130)
    finally:
        executor.shutdown(wait=True)


if __name__ == "__main__":
    main()
