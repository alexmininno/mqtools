import argparse
import itertools
import json
import os
import multiprocessing
import networkx as nx
import numpy as np
from typing import List, Dict, Any
import pynauty as nauty
import time
from tqdm import tqdm

import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from mqtools import QuiverNode, Quiver
from mqtools.hilbert_series.branches.coulomb import hilbert_series_coulomb
from mqtools.hilbert_series.branches.higgs import hilbert_series_higgs
from mqtools.hilbert_series.utils.plethystics import plethystic_logarithm_list


class EfficientGenerator:
    def __init__(
        self,
        max_rank: int,
        max_weight: int,
        max_order: int = 10,
        num_cpus: int = None,
        strict_hs: bool = False,
    ):
        self.max_rank = max_rank
        self.max_weight = max_weight
        self.max_order = max_order
        self.num_cpus = num_cpus or multiprocessing.cpu_count()
        self.strict_hs = strict_hs
        self.results = []
        self.total_visited = 0

    def get_certificate(self, adj, ranks):
        """Uses pynauty to get a canonical certificate including weights and ranks."""
        n = len(adj)
        unique_ranks = sorted(list(set(ranks)))
        rank_to_color = {r: i for i, r in enumerate(unique_ranks)}

        extra_nodes = []
        edges = []
        for i in range(n):
            for j in range(i + 1, n):
                w = adj[i, j]
                if w == 1:
                    edges.append((i, j))
                elif w == 2:
                    m = n + len(extra_nodes)
                    extra_nodes.append(m)
                    edges.append((i, m))
                    edges.append((j, m))

        total_nodes = n + len(extra_nodes)
        g = nauty.Graph(total_nodes)
        for u, v in edges:
            g.connect_vertex(u, [v])

        coloring = [set() for _ in range(len(unique_ranks) + 1)]
        for i, r in enumerate(ranks):
            coloring[rank_to_color[r]].add(i)
        for en in extra_nodes:
            coloring[-1].add(en)

        g.set_vertex_coloring([s for s in coloring if s])
        return nauty.certificate(g)

    def generate_all(self, node_counts: List[int]):
        all_quivers = []
        for n in node_counts:
            print(f"\n--- Generating for Nodes: {n} ---")
            for ranks in itertools.product(range(1, self.max_rank + 1), repeat=n):
                if list(ranks) != sorted(list(ranks), reverse=True):
                    continue

                group_ranges = []
                for _, group in itertools.groupby(ranks):
                    start = len(list(itertools.chain(*group_ranges)))
                    group_ranges.append(range(start, start + len(list(group))))

                perm_groups = [itertools.permutations(r) for r in group_ranges]
                flattened_perms = []
                for p_tuple in itertools.product(*perm_groups):
                    flat_p = [0] * n
                    for group_idx, r_range in enumerate(group_ranges):
                        for i, old_idx in enumerate(r_range):
                            flat_p[old_idx] = p_tuple[group_idx][i]
                    flattened_perms.append(flat_p)

                seen_certs = set()
                adj = np.zeros((n, n), dtype=int)
                self._backtrack(
                    n, ranks, adj, 0, 1, flattened_perms, seen_certs, all_quivers
                )

        print(
            f"\nFound {len(all_quivers)} candidate quivers. Starting HS computation..."
        )
        self.results = self._process_parallel(all_quivers)

    def _backtrack(self, n, ranks, adj, r, c, contenders, seen_certs, quivers_out):
        self.total_visited += 1

        if r == n - 1:
            if not self.is_connected(adj):
                return

            # Check for scaled affine diagrams (often excluded in these DBs)
            # nodes = [QuiverNode(rank=adj_r) for adj_r in ranks]
            # edges = []
            # ... (omitting for brevity unless specifically needed, but v2 did it)

            cert = self.get_certificate(adj, ranks)
            if cert in seen_certs:
                return
            seen_certs.add(cert)

            quivers_out.append(
                {"ranks": [int(rx) for rx in ranks], "adj": adj.tolist()}
            )
            return

        if c < n - 1:
            next_r, next_c = r, c + 1
        else:
            excess = -2 * ranks[r]
            for j in range(n):
                if j != r:
                    excess += adj[r, j] * ranks[j]

            if excess < 0:
                return

            next_r, next_c = r + 1, r + 2

        for w in range(self.max_weight + 1):
            adj[r, c] = adj[c, r] = w

            new_contenders = []
            keep_branch = True
            for sigma in contenders:
                si, sj = sigma[r], sigma[c]
                if si > sj:
                    si, sj = sj, si

                if (si, sj) > (r, c):
                    new_contenders.append(sigma)
                    continue

                val_perm = adj[si, sj]
                if w > val_perm:
                    continue
                elif w < val_perm:
                    keep_branch = False
                    break
                else:
                    new_contenders.append(sigma)

            if keep_branch:
                self._backtrack(
                    n,
                    ranks,
                    adj,
                    next_r,
                    next_c,
                    new_contenders,
                    seen_certs,
                    quivers_out,
                )

    def is_connected(self, adj):
        n = len(adj)
        if n <= 1:
            return True
        visited = 0
        stack = [0]
        visited |= 1 << 0
        count = 1
        while stack:
            u = stack.pop()
            for v in range(n):
                if adj[u, v] > 0 and not (visited & (1 << v)):
                    visited |= 1 << v
                    stack.append(v)
                    count += 1
        return count == n

    def _process_parallel(self, quivers):
        tasks = []
        for q_data in quivers:
            tasks.append(
                {
                    "ranks": q_data["ranks"],
                    "adj": q_data["adj"],
                    "max_order": self.max_order,
                    "strict_hs": self.strict_hs,
                    "force_dfs": getattr(self, "force_dfs", False),
                }
            )

        results = []
        with multiprocessing.Pool(processes=self.num_cpus) as pool:
            for res in tqdm(
                pool.imap(compute_hs_worker, tasks),
                total=len(tasks),
                desc="Computing HS/PL",
            ):
                if res is not None:
                    results.append(res)
        return results


def compute_hs_worker(task):
    ranks = task["ranks"]
    adj = task["adj"]
    max_order = task["max_order"]

    n = len(ranks)
    nodes = [QuiverNode(rank=r) for r in ranks]
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i][j] > 0:
                edges.append((i, j, adj[i][j]))

    q = Quiver(nodes, edges)
    q.compute_excess()

    # Check physical properties again just to be safe and get dims
    if q.classify_quiver() != "Good":
        return None

    # Exclude scaled affine if they are problematic or redundant
    if q.is_scaled_affine():
        return None

    try:
        hs_coulomb = hilbert_series_coulomb(
            q,
            max_flux=max_order,
            order=max_order,
            as_list=True,
            gauge_fix=True,
            force_dfs=task.get("force_dfs", False),
        )
        hs_higgs = hilbert_series_higgs(q, order=max_order, as_list=True)

        pl_coulomb = [int(p) for p in plethystic_logarithm_list(hs_coulomb)]
        pl_higgs = [int(p) for p in plethystic_logarithm_list(hs_higgs)]

        return {
            "ranks": ranks,
            "adjacency_matrix": adj,
            "dimCB": q.dimCB(),
            "dimHB": q.dimHB(),
            "HS_coulomb": [int(h) for h in hs_coulomb],
            "HS_higgs": [int(h) for h in hs_higgs],
            "PL_coulomb": pl_coulomb,
            "PL_higgs": pl_higgs,
        }
    except Exception as e:
        if task["strict_hs"]:
            raise e
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Efficient quiver generation with HS computation."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--max_nodes", type=int, help="Max nodes (1 to N)")
    group.add_argument("--nodes", type=int, nargs="+", help="Specific node counts")

    parser.add_argument("--max_rank", type=int, default=2)
    parser.add_argument("--max_edges", type=int, default=2)
    parser.add_argument("--max_order", type=int, default=10)
    parser.add_argument("--output", type=str, default="quiver_db_v3.json")
    parser.add_argument("--num_cpus", type=int, default=None)
    parser.add_argument("--strict_hs", action="store_true")
    parser.add_argument("--force_dfs", action="store_true")
    args = parser.parse_args()

    if args.nodes:
        node_counts = sorted(args.nodes)
    else:
        node_counts = list(range(1, args.max_nodes + 1))

    start_time = time.time()
    gen = EfficientGenerator(
        max_rank=args.max_rank,
        max_weight=args.max_edges,
        max_order=args.max_order,
        num_cpus=args.num_cpus,
        strict_hs=args.strict_hs,
    )
    gen.force_dfs = args.force_dfs
    gen.generate_all(node_counts)
    end_time = time.time()

    print(f"\nTotal time: {end_time - start_time:.2f} seconds.")
    print(f"Total Good quivers saved: {len(gen.results)}")

    with open(args.output, "w") as f:
        json.dump(gen.results, f, indent=4)


if __name__ == "__main__":
    main()
