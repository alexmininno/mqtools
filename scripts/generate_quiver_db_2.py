import argparse
import itertools
import json
import multiprocessing
import os
import shutil
import tempfile
import networkx as nx
from typing import List, Tuple, Dict, Any
from tqdm import tqdm

import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from mqtools import QuiverNode, Quiver
from mqtools.hilbert_series.branches.coulomb import hilbert_series_coulomb
from mqtools.hilbert_series.branches.higgs import hilbert_series_higgs
from mqtools.hilbert_series.utils.plethystics import plethystic_logarithm_list
import sympy as sp


def generate_connected_graphs(n_nodes: int, max_edges: int) -> List[nx.Graph]:
    """Generates all connected unlabeled multigraphs with up to max_edges between any pair of nodes."""
    if n_nodes == 1:
        g = nx.Graph()
        g.add_node(0)
        return [g]

    # Number of possible edges in a simple graph
    num_pairs = n_nodes * (n_nodes - 1) // 2

    # All possible weight assignments for the complete graph
    # Weights go from 0 to max_edges
    weight_combinations = itertools.product(range(max_edges + 1), repeat=num_pairs)

    valid_graphs = []
    seen_hashes = set()

    for weights in weight_combinations:
        g = nx.Graph()
        g.add_nodes_from(range(n_nodes))

        edge_idx = 0
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                w = weights[edge_idx]
                if w > 0:
                    g.add_edge(i, j, weight=w)
                edge_idx += 1

        if nx.is_connected(g):
            # We use weisfeiler_lehman_graph_hash to filter isomorphic topologies
            h = nx.weisfeiler_lehman_graph_hash(g, edge_attr="weight")
            if h not in seen_hashes:
                seen_hashes.add(h)
                valid_graphs.append(g)

    return valid_graphs


def check_isomorphism(q1: Quiver, q2: Quiver) -> bool:
    """Checks if two Quivers are isomorphic, respecting node ranks and edge weights."""

    def node_match(n1, n2):
        return n1["data"].rank == n2["data"].rank

    em = nx.algorithms.isomorphism.categorical_edge_match(["weight"], [1])
    return nx.is_isomorphic(q1.graph, q2.graph, node_match=node_match, edge_match=em)


def process_quiver_task(task_data: dict) -> Dict[str, Any]:
    ranks = task_data["ranks"]
    edges = task_data["edges"]
    adj = task_data["adj"]
    max_order = task_data["max_order"]

    nodes = [QuiverNode(rank=r) for r in ranks]
    q = Quiver(nodes, edges)

    cb_dim = task_data.get("dimCB", q.dimCB())
    hb_dim = task_data.get("dimHB", q.dimHB())

    hs_coeffs = hilbert_series_coulomb(
        q,
        max_flux=max_order,
        gauge_fix=True,
        order=max_order,
        as_list=True,
        num_cpus=task_data.get("num_cpus", 1),
        force_dfs=task_data.get("force_dfs", False),
    )

    hs_higgs_coeffs = hilbert_series_higgs(
        q,
        order=max_order,
        as_list=True,
    )

    # Compute PL exactly over the length of the list
    try:
        pl_coeffs = [int(p) for p in plethystic_logarithm_list(hs_coeffs)]
        pl_higgs_coeffs = [int(p) for p in plethystic_logarithm_list(hs_higgs_coeffs)]
    except Exception as e:
        if task_data.get("strict_hs", False):
            print(f"\n[CRASH] Quiver failed (Strict Mode)! Ranks: {ranks}")
            print(f"Adjacency: {adj}")
            print(f"HS Coeffs: {hs_coeffs}")
            raise e
        else:
            print(
                f"\n[WARNING] Quiver skipped (HS doesn't start with 1). Ranks: {ranks} | Adj: {adj}"
            )
            return None

    hs_coeffs = [int(h) for h in hs_coeffs]
    hs_higgs_coeffs = [int(h) for h in hs_higgs_coeffs]

    return {
        "ranks": list(ranks),
        "adjacency_matrix": adj,
        "dimCB": cb_dim,
        "dimHB": hb_dim,
        "HS_coulomb": hs_coeffs,
        "HS_higgs": hs_higgs_coeffs,
        "PL_coulomb": pl_coeffs,
        "PL_higgs": pl_higgs_coeffs,
    }


def generate_quiver_tasks_for_n(
    n: int,
    max_rank: int,
    max_edges: int,
    max_order: int,
    strict_hs: bool,
    num_cpus: int,
    force_dfs: bool,
) -> List[dict]:
    """Generates all unique valid quiver tasks for a specific number of nodes."""
    print(f"Generating topologies for {n} nodes...")
    topologies = generate_connected_graphs(n, max_edges)

    n_node_quivers = {}
    tasks = []

    for topo in topologies:
        rank_combinations = itertools.product(range(1, max_rank + 1), repeat=n)
        for ranks in rank_combinations:
            nodes = [QuiverNode(rank=r) for r in ranks]

            edges = []
            for u, v, data in topo.edges(data=True):
                edges.append((u, v, data["weight"]))

            q = Quiver(nodes, edges)
            q.compute_excess()

            if q.classify_quiver() == "Good" and not q.is_scaled_affine():
                cb_dim = q.dimCB()
                hb_dim = q.dimHB()
                invariant_key = (cb_dim, hb_dim, tuple(sorted(ranks)))

                is_isomorphic = False
                if invariant_key in n_node_quivers:
                    for existing_q in n_node_quivers[invariant_key]:
                        if check_isomorphism(q, existing_q):
                            is_isomorphic = True
                            break

                if not is_isomorphic:
                    if invariant_key not in n_node_quivers:
                        n_node_quivers[invariant_key] = []
                    n_node_quivers[invariant_key].append(q)

                    adj = [[0] * n for _ in range(n)]
                    for u, v, data in topo.edges(data=True):
                        adj[u][v] = data["weight"]
                        adj[v][u] = data["weight"]

                    tasks.append(
                        {
                            "ranks": ranks,
                            "edges": edges,
                            "adj": adj,
                            "max_order": max_order,
                            "dimCB": cb_dim,
                            "dimHB": hb_dim,
                            "strict_hs": strict_hs,
                            "num_cpus": num_cpus,
                            "force_dfs": force_dfs,
                        }
                    )

    # Sort tasks for this node count
    tasks.sort(key=lambda t: (t["dimCB"], t["dimHB"], tuple(sorted(t["ranks"]))))
    return tasks


def generate_quiver_db(
    max_nodes: int,
    max_rank: int,
    max_edges: int,
    max_order: int,
    output_path: str,
    strict_hs: bool = False,
    num_cpus: int = None,
    parallelize_hs: bool = False,
    force_dfs: bool = False,
) -> int:
    temp_fd, temp_path = tempfile.mkstemp(suffix=".json")
    print(f"Incremental results being saved to: {temp_path}")

    import gc

    total_processed = 0

    try:
        with os.fdopen(temp_fd, "w") as f_temp:
            f_temp.write("[\n")
            first = True

            # 0. Set pool size (1 if nested parallel, else num_cpus)
            pool_procs = 1 if parallelize_hs else num_cpus
            with multiprocessing.Pool(processes=pool_procs, maxtasksperchild=1) as pool:
                for n in range(1, max_nodes + 1):
                    # 1. Generate tasks for this n nodes ONLY
                    tasks = generate_quiver_tasks_for_n(
                        n,
                        max_rank,
                        max_edges,
                        max_order,
                        strict_hs,
                        num_cpus if parallelize_hs else 1,
                        force_dfs,
                    )

                    if not tasks:
                        gc.collect()
                        continue

                    if parallelize_hs:
                        print(
                            f"--- Computing n={n} quivers sequentially (Internal Parallelism: {num_cpus} CPUs) ---"
                        )
                    else:
                        print(
                            f"--- Computing n={n} quivers in parallel ({num_cpus} processes) ---"
                        )

                    print(f"Processing {len(tasks)} unique quivers...")

                    # 2. Process tasks for this n nodes
                    if parallelize_hs:
                        # Serial loop over quivers, parallel HS within each
                        for t in tqdm(tasks, desc=f"HS & PL (n={n})", leave=False):
                            result = process_quiver_task(t)
                            if result is None:
                                continue
                            if not first:
                                f_temp.write(",\n")
                            json.dump(result, f_temp, indent=4)
                            f_temp.flush()
                            first = False
                            total_processed += 1
                    else:
                        # Parallel across quivers
                        for result in tqdm(
                            pool.imap(process_quiver_task, tasks, chunksize=2),
                            total=len(tasks),
                            desc=f"HS & PL (n={n})",
                            leave=False,
                        ):
                            if result is None:
                                continue

                            if not first:
                                f_temp.write(",\n")
                            json.dump(result, f_temp, indent=4)
                            f_temp.flush()
                            first = False
                            total_processed += 1

                    # 3. Aggressive cleanup after each node count
                    del tasks
                    gc.collect()

            f_temp.write("\n]")

        shutil.move(temp_path, output_path)
        return total_processed
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise e


def main():
    parser = argparse.ArgumentParser(
        description="Generate a database of valid (Good and connected) quivers with CB/HB HS and PL."
    )
    parser.add_argument(
        "--max_nodes",
        type=int,
        required=True,
        help="Maximum number of nodes in a quiver",
    )
    parser.add_argument(
        "--max_rank", type=int, required=True, help="Maximum rank of each node"
    )
    parser.add_argument(
        "--max_edges",
        type=int,
        required=True,
        help="Maximum number of edges between each pair of nodes",
    )
    parser.add_argument(
        "--max_order",
        type=int,
        default=10,
        help="Maximum order of expansion for the Coulomb/Higgs branch HS and PL",
    )
    parser.add_argument(
        "--num_cpus",
        type=int,
        default=None,
        help="Number of CPUs to use for parallel HS computation (default: all available)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="quiver_db_2.json",
        help="Output file path (default: quiver_db_2.json)",
    )
    parser.add_argument(
        "--strict_hs",
        action="store_true",
        help="Raise an error and crash if the HS does not start with 1 (otherwise silently skips invalid graphs)",
    )
    parser.add_argument(
        "--parallelize_hs",
        action="store_true",
        help="Parallelize within the HS computation (sequential quiver processing)",
    )
    parser.add_argument(
        "--force_dfs",
        action="store_true",
        help="Force the use of DFS for all HS computations",
    )

    args = parser.parse_args()

    print(
        f"Generating quivers with up to {args.max_nodes} nodes, "
        f"max rank {args.max_rank}, max edges {args.max_edges}, "
        f"and HS order {args.max_order}..."
    )
    num_found = generate_quiver_db(
        args.max_nodes,
        args.max_rank,
        args.max_edges,
        args.max_order,
        args.output,
        strict_hs=args.strict_hs,
        num_cpus=args.num_cpus,
        parallelize_hs=args.parallelize_hs,
        force_dfs=args.force_dfs,
    )

    print(f"Found and saved {num_found} unique good connected quivers to {args.output}")


if __name__ == "__main__":
    main()
