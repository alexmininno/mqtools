import argparse
import itertools
import json
import multiprocessing
import networkx as nx
from typing import List, Tuple, Dict, Any
from tqdm import tqdm

from mqtools import QuiverNode, Quiver
from mqtools.hilbert_series import hilbert_series_coulomb, PL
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

    t = sp.Symbol("t")
    # Compute unrefined Coulomb branch HS
    hs_expr = hilbert_series_coulomb(
        q, max_flux=max_order, t=t, gauge_fix=True, order=max_order
    )
    # The HS series can mix integer AND half-integer powers of t.
    # We extract only the integer-power coefficients, then reconstruct
    # a clean polynomial to pass to PL (so PL isn't corrupted by
    # half-integer cross terms).
    hs_raw = hs_expr.series(t, 0, max_order + 1).removeO()
    hs_coeffs = [int(hs_raw.coeff(t, i)) for i in range(max_order + 1)]
    # Rebuild clean integer-power polynomial
    hs_int = sum(hs_coeffs[i] * t**i for i in range(max_order + 1))

    pl_series = PL(hs_int, t, order=max_order)
    pl_coeffs = [int(pl_series.coeff(t, i)) for i in range(max_order + 1)]
    return {
        "ranks": list(ranks),
        "adjacency_matrix": adj,
        "dimCB": cb_dim,
        "dimHB": hb_dim,
        "HS_coulomb": hs_coeffs,
        "PL_coulomb": pl_coeffs,
    }


def generate_quiver_db(
    max_nodes: int,
    max_rank: int,
    max_edges: int,
    max_order: int,
    output_path: str,
    num_cpus: int = None,
) -> int:
    tasks = []

    for n in range(1, max_nodes + 1):
        print(f"Generating topologies for {n} nodes...")
        # 1. Generate all connected topologies for n nodes
        topologies = generate_connected_graphs(n, max_edges)

        # 2. Generate all possible rank assignments
        rank_combinations = itertools.product(range(1, max_rank + 1), repeat=n)

        n_node_quivers = {}

        for topo in topologies:
            # We must iterate over rank_combinations for each topology.
            # Convert itertools.product to list to allow multiple iteration
            rank_list = list(itertools.product(range(1, max_rank + 1), repeat=n))
            for ranks in rank_list:
                nodes = [QuiverNode(rank=r) for r in ranks]

                # Extract edges with weights
                edges = []
                for u, v, data in topo.edges(data=True):
                    edges.append((u, v, data["weight"]))

                q = Quiver(nodes, edges)
                q.compute_excess()

                # Check if it is a "Good" quiver and not a scaled affine Dynkin diagram
                if q.classify_quiver() == "Good" and not q.is_scaled_affine():
                    cb_dim = q.dimCB()
                    hb_dim = q.dimHB()
                    invariant_key = (cb_dim, hb_dim, tuple(sorted(ranks)))

                    # Check isomorphism against already found valid n-node quivers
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

                        # Create adjacency matrix representation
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
                            }
                        )

    print(f"Found {len(tasks)} unique good connected quivers to process.")

    # Sort tasks by (dimCB, dimHB, ranks) before processing to ensure final order
    tasks.sort(key=lambda t: (t["dimCB"], t["dimHB"], tuple(sorted(t["ranks"]))))

    # Process tasks in parallel using multiprocessing Pool
    # We use a progress bar with tqdm and stream results to JSON
    count = 0
    if len(tasks) > 0:
        with open(output_path, "w") as f:
            f.write("[\n")
            with multiprocessing.Pool(processes=num_cpus) as pool:
                for i, result in enumerate(
                    tqdm(
                        pool.imap(process_quiver_task, tasks),
                        total=len(tasks),
                        desc="Computing HS & PL",
                    )
                ):
                    json_str = json.dumps(result, indent=4)
                    # Add comma if not the first element
                    if i > 0:
                        f.write(",\n")
                    # Indentation for the array
                    indented_json = "\n".join(
                        "    " + line for line in json_str.splitlines()
                    )
                    f.write(indented_json)
                    count += 1
            f.write("\n]")

    return count


def main():
    parser = argparse.ArgumentParser(
        description="Generate a database of valid (Good and connected) quivers."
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
        num_cpus=args.num_cpus,
    )

    print(f"Found and saved {num_found} unique good connected quivers to {args.output}")


if __name__ == "__main__":
    main()
