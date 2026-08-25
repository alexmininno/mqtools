"""
Script: generate_D_star_wreathed_db.py
Description:
    Generates a database of D-type star-shaped quivers with a central node SO_even(2N) and T tails.
    For each unique combination of partitions (tails), computes all possible wreathing
    subgroups and computes the wreathed Coulomb Branch Hilbert Series.

Usage:
    python generate_D_star_wreathed_db.py --N 4 --T 3 --max_order 8 --output databases/D_star_wreathed_N4_T3.json
"""

import argparse
import json
import os
import itertools
from concurrent.futures import ProcessPoolExecutor, as_completed
import sympy as sp
from tqdm import tqdm

from mqtools.generation.search import get_partitions
from mqtools.generation.merging import TRhoSigmaMerger
from mqtools.analysis import get_symmetries, generate_subgroup, find_all_subgroups
from mqtools.hilbert_series.branches.coulomb_sub import hilbert_series_wreathed_coulomb
from mqtools.hilbert_series.utils.plethystics import PL
from mqtools.hilbert_series.utils.utils import omega_Z2_replace


def get_subgroup_hash(subgroup_cycles):
    """
    Creates a unique hashable string representation for a subgroup to track resumed progress.
    subgroup_cycles is a List[List[Tuple[int, ...]]]
    """
    elements = []
    for elem in subgroup_cycles:
        # Sort the cycles within the element
        sorted_elem = tuple(sorted(elem))
        elements.append(sorted_elem)
    # Sort the elements to uniquely identify the set (the subgroup)
    return str(sorted(elements))


def process_wreathing(args):
    """
    Worker function to process a single quiver and subgroup combination.
    """
    tail_config, subgroup_cycles, max_order = args

    try:
        # Reconstruct the quiver in the worker process
        q = TRhoSigmaMerger.merge(list(tail_config), central_node_type="SO_even")
    except Exception as e:
        return {"error": f"Failed to merge partitions {tail_config}: {e}"}

    t = sp.Symbol("t")
    w = sp.Symbol("w")

    try:
        # Compute Hilbert series as a polynomial (as_list=False)
        hs_result = hilbert_series_wreathed_coulomb(
            q,
            group=subgroup_cycles,
            order=max_order,
            as_list=False,
            double_charge=True,
            recursive_dp=False,
        )

        if isinstance(hs_result, tuple):
            hs = hs_result[0] + w * hs_result[1]
        else:
            hs = hs_result

        # Truncate to 2 * max_order (because double_charge=True gives reliable terms up to 2M)
        hs = sp.series(hs, t, 0, 2 * max_order).removeO()

        # Compute Plethystic Logarithm
        pl = PL(hs, vars_or_order=[t], order=2 * max_order - 1)
        
        if isinstance(hs_result, tuple):
            pl = omega_Z2_replace(pl, w)

        return {
            "partitions": tail_config,
            "dim_CB": q.dimCB(),
            "dim_HB": q.dimHB(),
            "wreathing_group_order": len(subgroup_cycles),
            "wreathing_group": subgroup_cycles,
            "hilbert_series": str(sp.expand(hs)),
            "pl": str(sp.expand(pl)),
        }
    except Exception as e:
        return {
            "error": f"Failed to compute HS for {tail_config} with subgroup size {len(subgroup_cycles)}: {e}"
        }


def main():
    parser = argparse.ArgumentParser(
        description="Generate Wreathed D-type Star Quiver Database"
    )
    parser.add_argument("--N", type=int, required=True, help="Parameter N (2N is the central node rank)")
    parser.add_argument("--T", type=int, required=True, help="Number of tails")
    parser.add_argument(
        "--max_order", type=int, default=8, help="Maximum order for t expansion"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="databases/D_wreathed_star_db.json",
        help="Output JSON file path",
    )
    parser.add_argument(
        "--workers", type=int, default=os.cpu_count(), help="Number of parallel workers"
    )
    parser.add_argument(
        "--only_full", action="store_true", help="Only consider the full partition [1...1] for all tails"
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    # 1. Load existing results for resuming
    existing_results = []
    processed_hashes = set()

    if os.path.exists(args.output):
        print(f"Loading existing database from {args.output} to resume...")
        try:
            with open(args.output, "r") as f:
                existing_results = json.load(f)

            for res in existing_results:
                part_tuple = tuple(tuple(p) for p in res["partitions"])
                sg_hash = get_subgroup_hash(res["wreathing_group"])
                processed_hashes.add((part_tuple, sg_hash))
            print(f"Loaded {len(existing_results)} existing configurations.")
        except Exception as e:
            print(f"Warning: Failed to load existing database: {e}")
            existing_results = []

    # 2. Get all D-type partitions (even parts have even multiplicity)
    partitions = get_partitions(args.N, ptype="D")
    print(f"Found {len(partitions)} D-type partitions for N={args.N}")

    if args.only_full:
        full_partition = [1] * args.N
        tail_configs = [tuple([full_partition] * args.T)]
        print(f"Restricted to only full partitions. Found 1 unique combination.")
    else:
        # 3. Generate all combinations of T tails
        tail_configs = list(itertools.combinations_with_replacement(partitions, args.T))
        print(f"Found {len(tail_configs)} unique combinations of {args.T} tails.")

    # 4. Prepare tasks
    tasks_to_run = []

    print("Preparing tasks and computing symmetries...")
    for config in tqdm(
        tail_configs, desc="Validating quivers and extracting subgroups"
    ):
        try:
            q = TRhoSigmaMerger.merge(list(config), central_node_type="SO_even")
        except Exception:
            continue

        if q.classify_quiver() != "Good":
            continue

        # Get symmetries
        generators = get_symmetries(q)
        nodes = list(q.graph.nodes())
        full_group = generate_subgroup(generators, nodes)

        # Get all possible subgroups
        all_subgroups = find_all_subgroups(full_group, nodes)

        part_tuple = tuple(tuple(p) for p in config)

        for subgroup in all_subgroups:
            sg_hash = get_subgroup_hash(subgroup)
            if (part_tuple, sg_hash) not in processed_hashes:
                tasks_to_run.append((list(config), subgroup, args.max_order))

    print(f"Total wreathing tasks to compute: {len(tasks_to_run)}")

    if not tasks_to_run:
        print("No new tasks to run. Exiting.")
        return

    # 5. Execute in parallel and save incrementally
    print(f"Starting parallel computation with {args.workers} workers...")

    executor = ProcessPoolExecutor(max_workers=args.workers)
    try:
        future_to_task = {
            executor.submit(process_wreathing, task): task for task in tasks_to_run
        }

        SAVE_INTERVAL = max(1, len(tasks_to_run) // 20)
        completions = 0

        for future in tqdm(
            as_completed(future_to_task), total=len(tasks_to_run), desc="Computing HS"
        ):
            res = future.result()
            if "error" in res:
                print(f"Error in worker: {res['error']}")
            else:
                existing_results.append(res)
                completions += 1

                if completions % SAVE_INTERVAL == 0:
                    with open(args.output, "w") as f:
                        json.dump(existing_results, f, indent=2)

        print(f"Saving final database to {args.output}...")
        with open(args.output, "w") as f:
            json.dump(existing_results, f, indent=2)

        print("Done!")
    except KeyboardInterrupt:
        print("\nInterrupted by user! Shutting down workers and saving progress...")
        executor.shutdown(wait=False, cancel_futures=True)
        with open(args.output, "w") as f:
            json.dump(existing_results, f, indent=2)
        os._exit(130)


if __name__ == "__main__":
    main()
