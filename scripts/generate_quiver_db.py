import argparse
import itertools
import json
import multiprocessing
import os
import shutil
import subprocess
import tempfile
import networkx as nx
import pynauty
from typing import List, Tuple, Dict, Any
from tqdm import tqdm

import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from mqtools import QuiverNode, Quiver
from mqtools.hilbert_series.branches.coulomb import (
    hilbert_series_coulomb,
    estimate_hs_complexity,
)
from mqtools.hilbert_series.branches.higgs import hilbert_series_higgs
from mqtools.hilbert_series.utils.plethystics import plethystic_logarithm_list
import sympy as sp
import shutil


def checkpoint_results(temp_path: str, output_path: str):
    """Saves the current progress from the temporary file to the output path as valid JSON."""
    if not os.path.exists(temp_path):
        return

    # We want to keep the temp file open and unchanged, so we work on a copy.
    # The temp file is in format: [ \n result1, \n result2, \n ... (no closing bracket)
    checkpoint_path = output_path + ".tmp"
    try:
        shutil.copy2(temp_path, checkpoint_path)
        with open(checkpoint_path, "a") as f:
            f.write("\n]")
    # Atomic move to the final output path
        os.replace(checkpoint_path, output_path)
    except Exception as e:
        print(f"\n[WARNING] Failed to save checkpoint to {output_path}: {e}")
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)


# ---------------------------------------------------------------------------
# Nauty-based connected multigraph generation
# ---------------------------------------------------------------------------

def _adj_to_nauty(adj, n):
    """Encode a weighted adjacency matrix as a vertex-colored simple pynauty.Graph.

    Since pynauty only supports simple graphs, each weighted edge (i, j) with
    weight w is represented by w auxiliary "subdivision" vertices, each connected
    to both i and j.  A vertex coloring partitions original nodes from auxiliary
    nodes so that automorphisms respect the distinction.
    """
    edge_info = []
    aux_count = 0
    for i in range(n):
        for j in range(i + 1, n):
            w = adj[i][j]
            if w > 0:
                edge_info.append((i, j, w))
                aux_count += w

    total = n + aux_count
    g = pynauty.Graph(total)

    aux_idx = n
    aux_set = set()
    for i, j, w in edge_info:
        for _ in range(w):
            g.connect_vertex(aux_idx, [i, j])
            aux_set.add(aux_idx)
            aux_idx += 1

    coloring = [set(range(n))]
    if aux_set:
        coloring.append(aux_set)
    g.set_vertex_coloring(coloring)
    return g


def _get_simple_connected_topologies(n_nodes):
    """Return all non-isomorphic connected simple graphs on *n_nodes* vertices.

    Uses nauty's ``geng -c -q`` (canonical augmentation — never produces
    duplicates).  Falls back to ``nx.graph_atlas_g()`` for n ≤ 7 if geng is
    not found.
    """
    geng_path = shutil.which("geng")

    if geng_path is not None:
        result = subprocess.run(
            [geng_path, "-c", "-q", str(n_nodes)],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0 and result.stdout.strip():
            return [
                nx.from_graph6_bytes(line.encode())
                for line in result.stdout.strip().split("\n")
                if line
            ]

    # Fallback: NetworkX graph atlas (covers n ≤ 7)
    if n_nodes <= 7:
        from networkx.generators.atlas import graph_atlas_g

        return [
            g
            for g in graph_atlas_g()
            if len(g) == n_nodes and nx.is_connected(g)
        ]

    raise RuntimeError(
        f"Cannot enumerate simple connected graphs for n={n_nodes}: "
        "'geng' binary not found and NetworkX atlas only covers n ≤ 7.  "
        "Install nauty (conda install -c conda-forge nauty)."
    )


def generate_connected_graphs(
    n_nodes: int, max_edges: int, pool=None
) -> List[nx.Graph]:
    """Generate all non-isomorphic connected multigraphs on *n_nodes* vertices.

    Each pair of nodes may be connected by 0 to *max_edges* edges.

    Algorithm (two-step):
      1. Enumerate all non-isomorphic connected *simple* topologies using
         nauty's ``geng`` (canonical augmentation — no duplicates generated).
      2. For each simple topology with E edges, iterate over weight
         assignments (1 … max_edges)^E and deduplicate using exact canonical
         certificates from ``pynauty.certificate()``.

    This replaces the previous brute-force approach that iterated over
    (max_edges+1)^(N(N-1)/2) weight vectors and used the heuristic
    Weisfeiler–Lehman hash for deduplication.
    """
    if n_nodes == 1:
        g = nx.Graph()
        g.add_node(0)
        return [g]

    # Step 1 — non-isomorphic connected simple topologies
    simple_topologies = _get_simple_connected_topologies(n_nodes)

    # Step 2 — assign edge weights and deduplicate with exact certificates
    seen_certs = set()
    valid_graphs = []

    for topo in simple_topologies:
        edges = list(topo.edges())
        num_edges = len(edges)

        for weights in itertools.product(range(1, max_edges + 1), repeat=num_edges):
            # Build adjacency matrix (lightweight — no nx.Graph yet)
            adj = [[0] * n_nodes for _ in range(n_nodes)]
            for (ei, ej), w in zip(edges, weights):
                adj[ei][ej] = w
                adj[ej][ei] = w

            # Exact canonical certificate via pynauty
            ng = _adj_to_nauty(adj, n_nodes)
            cert = pynauty.certificate(ng)
            if cert in seen_certs:
                continue
            seen_certs.add(cert)

            # Only create the nx.Graph for accepted candidates
            g = nx.Graph()
            g.add_nodes_from(range(n_nodes))
            for (ei, ej), w in zip(edges, weights):
                g.add_edge(ei, ej, weight=w)
            valid_graphs.append(g)

    return valid_graphs


def check_isomorphism(q1: Quiver, q2: Quiver) -> bool:
    """Checks if two Quivers are isomorphic, respecting node ranks and edge weights."""

    def node_match(n1, n2):
        return n1["data"].rank == n2["data"].rank and getattr(
            n1["data"], "is_flavor", False
        ) == getattr(n2["data"], "is_flavor", False)

    em = nx.algorithms.isomorphism.categorical_edge_match(["weight"], [1])
    return nx.is_isomorphic(q1.graph, q2.graph, node_match=node_match, edge_match=em)


def process_quiver_task(task_data: dict) -> Dict[str, Any]:
    configs = task_data.get("configs", [(r, False) for r in task_data.get("ranks", [])])
    edges = task_data["edges"]
    adj = task_data["adj"]
    max_order = task_data["max_order"]
    compute_higgs = task_data.get("compute_higgs", False)

    nodes = [QuiverNode(rank=c[0], is_flavor=c[1]) for c in configs]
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

    # Classification: Good, Ugly, Bad
    classification = q.classify_quiver()

    if compute_higgs:
        try:
            hs_higgs_coeffs = hilbert_series_higgs(
                q,
                order=max_order,
                mem_limit=task_data.get("mem_limit", 0.0),
                max_terms=task_data.get("max_terms", 10_000_000),
                refined=False,
                as_list=True,
                verbose=False,
            )
        except MemoryError as me:
            if task_data.get("strict_hs", False):
                raise me
            print(
                f"\n[HB HS] MemoryError on quiver {configs} — "
                "too many intermediate terms; skipping HB HS."
            )
            hs_higgs_coeffs = []
    else:
        hs_higgs_coeffs = []

    if compute_higgs:
        try:
            pl_higgs = [int(p) for p in plethystic_logarithm_list(hs_higgs_coeffs)]
        except Exception as e:
            if task_data.get("strict_hs", False):
                raise e
            else:
                pl_higgs = []
    else:
        pl_higgs = []

    # Compute PL exactly over the length of the list
    try:
        pl_coeffs = [int(p) for p in plethystic_logarithm_list(hs_coeffs)]
    except Exception as e:
        if task_data.get("strict_hs", False):
            print(f"\nCRASH on Quiver! Ranks: {configs}")
            print(f"Adjacency: {adj}")
            print(f"HS Coeffs: {hs_coeffs}")
            raise e
        else:
            print(
                f"\n[WARNING] Quiver skipped (HS doesn't start with 1). Ranks: {configs} | Adj: {adj}"
            )
            return None

    hs_coeffs = [int(h) for h in hs_coeffs]

    return {
        "ranks": [[c[0], c[1]] for c in configs],
        "adjacency_matrix": adj,
        "classification": classification,
        "dimCB": cb_dim,
        "dimHB": hb_dim,
        "HS_coulomb": hs_coeffs,
        "HS_higgs": hs_higgs_coeffs,
        "PL_coulomb": pl_coeffs,
        "PL_higgs": pl_higgs,
    }


def _process_single_topology(args):
    (
        topo,
        n,
        max_rank,
        max_order,
        strict_hs,
        num_cpus,
        force_dfs,
        with_flavors,
        compute_higgs,
        mem_limit,
        max_terms,
        include_ugly,
    ) = args
    n_node_quivers = {}
    tasks = []

    if with_flavors:
        possible_configs = []
        for r in range(1, max_rank + 1):
            possible_configs.append((r, False))
            possible_configs.append((r, True))
    else:
        possible_configs = [(r, False) for r in range(1, max_rank + 1)]

    combinations = itertools.product(possible_configs, repeat=n)
    for configs in combinations:
        if with_flavors:
            valid = True
            for u, v, data in topo.edges(data=True):
                if configs[u][1] and configs[v][1] and data["weight"] > 0:
                    valid = False
                    break
            if not valid:
                continue

            if all(c[1] for c in configs):
                continue

        sorted_configs = tuple(sorted(configs))

        nodes = [QuiverNode(rank=c[0], is_flavor=c[1]) for c in configs]
        edges = []
        for u, v, data in topo.edges(data=True):
            edges.append((u, v, data["weight"]))

        q = Quiver(nodes, edges)
        q.compute_excess()

        classification = q.classify_quiver()
        if (
            classification == "Good" or (include_ugly and classification == "Ugly")
        ) and not q.is_scaled_affine():
            cb_dim = q.dimCB()
            hb_dim = q.dimHB()
            invariant_key = (cb_dim, hb_dim, sorted_configs)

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
                        "configs": configs,
                        "ranks": [c[0] for c in configs],
                        "edges": edges,
                        "adj": adj,
                        "max_order": max_order,
                        "dimCB": cb_dim,
                        "dimHB": hb_dim,
                        "strict_hs": strict_hs,
                        "num_cpus": num_cpus,
                        "force_dfs": force_dfs,
                        "compute_higgs": compute_higgs,
                        "mem_limit": mem_limit,
                        "max_terms": max_terms,
                        "with_flavors": with_flavors,
                        "is_complex": estimate_hs_complexity(
                            q, max_order, force_dfs, gauge_fix=True
                        ),
                        "include_ugly": include_ugly,
                    }
                )
    return tasks


def generate_quiver_tasks_for_n(
    n: int,
    max_rank: int,
    max_edges: int,
    max_order: int,
    strict_hs: bool,
    num_cpus: int,
    force_dfs: bool,
    with_flavors: bool,
    compute_higgs: bool,
    mem_limit: float,
    max_terms: int,
    include_ugly: bool = False,
    pool=None,
) -> List[dict]:
    """Generates all unique valid quiver tasks for a specific number of nodes."""
    print(f"Generating topologies for {n} nodes...")
    topologies = generate_connected_graphs(n, max_edges, pool=pool)

    tasks = []
    topo_args = [
        (
            topo,
            n,
            max_rank,
            max_order,
            strict_hs,
            num_cpus,
            force_dfs,
            with_flavors,
            compute_higgs,
            mem_limit,
            max_terms,
            include_ugly,
        )
        for topo in topologies
    ]

    if pool is not None:
        results = pool.map(_process_single_topology, topo_args)
    else:
        results = map(_process_single_topology, topo_args)

    for res_tasks in results:
        tasks.extend(res_tasks)

    # Sort tasks for this node count
    tasks.sort(key=lambda t: (t["dimCB"], t["dimHB"], tuple(sorted(t["configs"]))))
    return tasks


def generate_quiver_db(
    nodes: List[int],
    max_rank: int,
    max_edges: int,
    max_order: int,
    output_path: str,
    strict_hs: bool = False,
    num_cpus: int = None,
    parallelize_hs: bool = False,
    force_dfs: bool = False,
    with_flavors: bool = False,
    compute_higgs: bool = False,
    mem_limit: float = 0.0,
    max_terms: int = 10_000_000,
    include_ugly: bool = False,
) -> int:
    if num_cpus is None:
        num_cpus = multiprocessing.cpu_count()

    temp_fd, temp_path = tempfile.mkstemp(suffix=".json")
    print(f"Incremental results being saved to: {temp_path}")

    import gc

    total_processed = 0

    try:
        with os.fdopen(temp_fd, "w") as f_temp:
            f_temp.write("[\n")
            first = True

            with multiprocessing.Pool(
                processes=num_cpus
            ) as gen_pool, multiprocessing.Pool(
                processes=num_cpus, maxtasksperchild=1
            ) as pool:
                for n in nodes:
                    tasks = generate_quiver_tasks_for_n(
                        n,
                        max_rank,
                        max_edges,
                        max_order,
                        strict_hs,
                        num_cpus,
                        force_dfs,
                        with_flavors,
                        compute_higgs,
                        mem_limit,
                        max_terms,
                        include_ugly=include_ugly,
                        pool=gen_pool,
                    )

                    if not tasks:
                        gc.collect()
                        continue

                    simple_tasks = [t for t in tasks if not t["is_complex"]]
                    complex_tasks = [t for t in tasks if t["is_complex"]]

                    print(
                        f"Processing n={n} quivers: {len(simple_tasks)} simple, {len(complex_tasks)} complex"
                    )

                    if simple_tasks:
                        for t in simple_tasks:
                            t["num_cpus"] = 1
                        for result in tqdm(
                            pool.imap(process_quiver_task, simple_tasks, chunksize=2),
                            total=len(simple_tasks),
                            desc=f"HS & PL (n={n}, Simple)",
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

                    if complex_tasks:
                        for t in tqdm(
                            complex_tasks, desc=f"HS & PL (n={n}, Complex)", leave=False
                        ):
                            t["num_cpus"] = num_cpus
                            result = process_quiver_task(t)
                            if result is None:
                                continue
                            if not first:
                                f_temp.write(",\n")
                            json.dump(result, f_temp, indent=4)
                            f_temp.flush()
                            first = False
                            total_processed += 1

                    del tasks
                    del simple_tasks
                    del complex_tasks
                    gc.collect()

                    # Checkpoint after each node count batch
                    f_temp.flush()
                    checkpoint_results(temp_path, output_path)
                    if total_processed > 0:
                        print(
                            f"Checkpoint saved to {output_path} ({total_processed} quivers total)"
                        )

            f_temp.write("\n]")

        shutil.move(temp_path, output_path)
        return total_processed
    except Exception as e:
        print(f"\n[CRASH] Exception occurred! Attempting final checkpoint...")
        checkpoint_results(temp_path, output_path)
        print(f"Partial results preserved in: {output_path}")
        print(f"Original temporary file remains at: {temp_path}")
        raise e


def main():
    parser = argparse.ArgumentParser(
        description="Generate a database of valid (Good and connected) quivers."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--max_nodes",
        type=int,
        help="Maximum number of nodes in a quiver (1 to N)",
    )
    group.add_argument(
        "--nodes",
        type=int,
        nargs="+",
        help="Specific node counts to generate quivers for",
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
        help="Maximum order of expansion for the Coulomb branch HS and PL",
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
        default="quiver_db.json",
        help="Output file path (default: quiver_db.json)",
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
    parser.add_argument(
        "--higgs",
        action="store_true",
        help="Include Higgs Branch Hilbert Series computation using higgs.py",
    )
    parser.add_argument(
        "--with_flavors",
        action="store_true",
        help="Attribute every node optionally as flavor flag (connected nodes cannot both be flavors)",
    )
    parser.add_argument(
        "--mem_limit",
        type=float,
        default=0.0,
        help="Minimum free system RAM in GB (set to 0 to disable check)",
    )
    parser.add_argument(
        "--max_terms",
        type=int,
        default=None,
        help="Hard cap on total term count in PolySeries (default: 10M, or 0 if mem_limit is 0.0)",
    )
    parser.add_argument(
        "--ugly",
        action="store_true",
        help="Include 'Ugly' quivers in the database (otherwise only 'Good' ones)",
    )

    args = parser.parse_args()

    # If mem_limit is 0.0 and max_terms is not explicitly given, disable it (max_terms=0)
    if args.max_terms is None:
        if args.mem_limit == 0.0:
            args.max_terms = 0
        else:
            args.max_terms = 10_000_000

    if args.nodes:
        nodes_list = sorted(args.nodes)
        print(f"Generating quivers for specific nodes {nodes_list}, ")
    else:
        nodes_list = list(range(1, args.max_nodes + 1))
        print(f"Generating quivers with up to {args.max_nodes} nodes, ")

    print(
        f"max rank {args.max_rank}, max edges {args.max_edges}, "
        f"and HS order {args.max_order}..."
    )
    num_found = generate_quiver_db(
        nodes_list,
        args.max_rank,
        args.max_edges,
        args.max_order,
        args.output,
        strict_hs=args.strict_hs,
        num_cpus=args.num_cpus,
        parallelize_hs=args.parallelize_hs,
        force_dfs=args.force_dfs,
        with_flavors=args.with_flavors,
        compute_higgs=args.higgs,
        mem_limit=args.mem_limit,
        max_terms=args.max_terms,
        include_ugly=args.ugly,
    )

    quiver_type_str = "good and ugly" if args.ugly else "good"
    print(f"Found and saved {num_found} unique {quiver_type_str} connected quivers to {args.output}")


if __name__ == "__main__":
    main()
