"""Generate databases of connected unitary quivers and their Hilbert series.

Enumerates non-isomorphic connected multigraph topologies on `n <= 7` vertices
from the NetworkX graph atlas, assigns gauge and optional flavor ranks
`r_i in {1, ..., r_max}` and edge multiplicities `w_ij in {1, ..., w_max}`,
filters by the Gaiotto--Witten balance criterion, and evaluates the Coulomb and
optional Higgs branch Hilbert series alongside their plethystic logarithms.
"""

import argparse
import contextlib
import itertools
import json
import multiprocessing
import os
import shutil
import signal
import tempfile
from typing import Any

import networkx as nx
from tqdm import tqdm

from mqtools import Quiver, QuiverNode, estimate_hs_complexity, pl


def init_worker() -> None:
    """Ignore `SIGINT` in worker processes so the parent coordinates exit."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _kill_pool(pool: Any) -> None:
    """Immediately send `SIGKILL` to all worker processes in a `Pool`.

    Args:
        pool (Any): Active `multiprocessing.pool.Pool` instance, or `None`.
    """
    if pool is None:
        return
    procs = list(getattr(pool, "_pool", None) or [])
    for p in procs:
        with contextlib.suppress(OSError):
            if p is not None and p.pid and p.is_alive():
                os.kill(p.pid, signal.SIGKILL)
    with contextlib.suppress(OSError, ValueError):
        pool.terminate()


def checkpoint_results(temp_path: str, output_path: str) -> None:
    """Write an atomic JSON snapshot from the incremental temporary file.

    Args:
        temp_path (str): Path to the open temporary JSON stream file.
        output_path (str): Destination JSON file path for the snapshot.
    """
    if not os.path.exists(temp_path):
        return

    checkpoint_path = output_path + f".tmp.{os.getpid()}"
    try:
        shutil.copy2(temp_path, checkpoint_path)
        with open(checkpoint_path, "a") as f:
            f.write("\n]")
        os.replace(checkpoint_path, output_path)
    except OSError as exc:
        print(f"\n[WARNING] Failed to save checkpoint to {output_path}: {exc}")
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)


def _get_simple_connected_topologies(n_nodes: int) -> list[nx.Graph]:
    """Return all non-isomorphic connected simple graphs on `n_nodes` vertices.

    Args:
        n_nodes (int): Number of vertices (`1 <= n <= 7`).

    Returns:
        list[nx.Graph]: Connected simple graphs from the NetworkX graph atlas.

    Raises:
        RuntimeError: If `n_nodes > 7`, exceeding the NetworkX graph atlas.
    """
    if n_nodes <= 7:
        from networkx.generators.atlas import graph_atlas_g

        return [
            g
            for g in graph_atlas_g()
            if len(g) == n_nodes and nx.is_connected(g)
        ]

    raise RuntimeError(
        f"Cannot enumerate simple connected graphs for n={n_nodes}: "
        "NetworkX atlas only covers n <= 7."
    )


def generate_connected_graphs(
    n_nodes: int,
    max_edges: int,
) -> list[nx.Graph]:
    """Generate all non-isomorphic connected multigraphs on `n_nodes` vertices.

    Each pair of adjacent vertices in a connected simple topology is assigned
    an integer edge weight `w_ij in {1, ..., w_max}` and deduplicated via
    Weisfeiler--Lehman hashing followed by exact VF2 isomorphism testing.

    Args:
        n_nodes (int): Number of vertices in each graph.
        max_edges (int): Maximum edge multiplicity `w_max` per edge.

    Returns:
        list[nx.Graph]: Non-isomorphic connected edge-weighted graphs.
    """
    if n_nodes == 1:
        g = nx.Graph()
        g.add_node(0)
        return [g]

    simple_topologies = _get_simple_connected_topologies(n_nodes)
    seen_certs: dict[str, list[nx.Graph]] = {}
    valid_graphs: list[nx.Graph] = []

    for topo in simple_topologies:
        edges = list(topo.edges())
        num_edges = len(edges)

        for weights in itertools.product(
            range(1, max_edges + 1), repeat=num_edges
        ):
            g = nx.Graph()
            g.add_nodes_from(range(n_nodes))
            for (ei, ej), w in zip(edges, weights, strict=False):
                g.add_edge(ei, ej, weight=w)

            h = nx.weisfeiler_lehman_graph_hash(g, edge_attr="weight")
            if h in seen_certs:
                is_iso = any(
                    nx.is_isomorphic(
                        g,
                        existing_g,
                        edge_match=lambda e1, e2: e1["weight"] == e2["weight"],
                    )
                    for existing_g in seen_certs[h]
                )
                if is_iso:
                    continue
                seen_certs[h].append(g)
            else:
                seen_certs[h] = [g]

            valid_graphs.append(g)

    return valid_graphs


def process_quiver_task(task_data: dict[str, Any]) -> dict[str, Any] | None:
    """Evaluate Coulomb and optional Higgs branch Hilbert series for one quiver.

    Args:
        task_data (dict[str, Any]): Serialized quiver specification and
            evaluation parameters (`configs`, `edges`, `adj`, `max_order`,
            `compute_higgs`, `with_flavors`, `num_cpus`, `force_dfs`,
            `mem_limit`, `max_terms`, `strict_hs`).

    Returns:
        dict[str, Any] | None: Dictionary of quiver invariants and Hilbert
        series / plethystic logarithm coefficient lists, or `None` if skipped.

    Raises:
        MemoryError: If `strict_hs` is True and Higgs branch evaluation exceeds
            available memory.
        ValueError: If `strict_hs` is True and plethystic logarithm evaluation
            encounters a series whose constant term differs from `1`.
        ArithmeticError: If `strict_hs` is True and series inversion fails.
        TypeError: If `strict_hs` is True and series coefficients have an
            incompatible type.
    """
    configs = task_data.get(
        "configs", [(r, False) for r in task_data.get("ranks", [])]
    )
    edges = task_data["edges"]
    adj = task_data["adj"]
    max_order = task_data["max_order"]
    compute_higgs = task_data.get("compute_higgs", False)

    nodes = [QuiverNode(rank=c[0], is_flavor=c[1]) for c in configs]
    q = Quiver(nodes, edges)

    cb_dim = task_data.get("dimCB", q.dim_cb())
    hb_dim = task_data.get("dimHB", q.dim_hb())

    hs_coeffs = q.coulomb_hs(
        max_flux=max_order,
        decoupling_node=not task_data.get("with_flavors", False),
        order=max_order,
        as_list=True,
        num_cpus=task_data.get("num_cpus", 1),
        force_dfs=task_data.get("force_dfs", False),
    )

    classification = q.classify_quiver()

    if compute_higgs:
        try:
            hs_higgs_coeffs = q.higgs_hs(
                order=max_order,
                max_mem_gb=task_data.get("mem_limit", 0.0),
                max_terms=task_data.get("max_terms", 10_000_000),
                refined=False,
                as_list=True,
                verbose=False,
            )
        except MemoryError:
            if task_data.get("strict_hs", False):
                raise
            print(
                f"\n[HB HS] MemoryError on quiver {configs} — "
                "too many intermediate terms; skipping HB HS."
            )
            hs_higgs_coeffs = []
    else:
        hs_higgs_coeffs = []

    if compute_higgs and hs_higgs_coeffs:
        try:
            pl_higgs_raw = pl(hs_higgs_coeffs, order=max_order, as_list=True)
            pl_higgs = [int(p) for p in pl_higgs_raw]
        except (ValueError, TypeError, ArithmeticError):
            if task_data.get("strict_hs", False):
                raise
            pl_higgs = []
    else:
        pl_higgs = []

    try:
        pl_coeffs_raw = pl(hs_coeffs, order=max_order, as_list=True)
        pl_coeffs = [int(p) for p in pl_coeffs_raw]
    except (ValueError, TypeError, ArithmeticError):
        if task_data.get("strict_hs", False):
            print(f"\nCRASH on Quiver! Ranks: {configs}")
            print(f"Adjacency: {adj}")
            print(f"HS Coeffs: {hs_coeffs}")
            raise
        print(
            f"\n[WARNING] Quiver skipped (HS doesn't start with 1). "
            f"Ranks: {configs} | Adj: {adj}"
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


def _process_single_topology(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    """Enumerate non-isomorphic rank and flavor assignments on one topology.

    Args:
        args (tuple[Any, ...]): 12-tuple `(topo, n, max_rank, max_order,
            strict_hs, num_cpus, force_dfs, with_flavors, compute_higgs,
            mem_limit, max_terms, include_ugly)`.

    Returns:
        list[dict[str, Any]]: Task dictionaries for unique valid quivers built
        on `topo`.
    """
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
    n_node_quivers: dict[tuple[Any, ...], list[Quiver]] = {}
    tasks: list[dict[str, Any]] = []

    if with_flavors:
        possible_configs: list[tuple[int, bool]] = []
        for r in range(1, max_rank + 1):
            possible_configs.append((r, False))
            possible_configs.append((r, True))
    else:
        possible_configs = [(r, False) for r in range(1, max_rank + 1)]

    edges = [(u, v, data["weight"]) for u, v, data in topo.edges(data=True)]
    adj = [[0] * n for _ in range(n)]
    for u, v, data in topo.edges(data=True):
        adj[u][v] = data["weight"]
        adj[v][u] = data["weight"]

    for configs in itertools.product(possible_configs, repeat=n):
        if with_flavors:
            if any(
                configs[u][1] and configs[v][1] and data["weight"] > 0
                for u, v, data in topo.edges(data=True)
            ):
                continue
            if all(c[1] for c in configs):
                continue

        sorted_configs = tuple(sorted(configs))
        nodes = [QuiverNode(rank=c[0], is_flavor=c[1]) for c in configs]
        q = Quiver(nodes, edges)
        q.compute_excess()

        classification = q.classify_quiver()
        if (
            classification == "Good"
            or (include_ugly and classification == "Ugly")
        ) and not q.is_scaled_affine():
            cb_dim = q.dim_cb()
            hb_dim = q.dim_hb()
            invariant_key = (cb_dim, hb_dim, sorted_configs)

            is_iso = False
            if invariant_key in n_node_quivers:
                is_iso = any(
                    q.is_isomorphic(existing_q, include_rebalancing=False)
                    for existing_q in n_node_quivers[invariant_key]
                )

            if not is_iso:
                n_node_quivers.setdefault(invariant_key, []).append(q)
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
                            q,
                            max_order,
                            force_dfs,
                            decoupling_node=not with_flavors,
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
    pool: Any = None,
) -> list[dict[str, Any]]:
    """Construct sorted quiver evaluation tasks for a fixed vertex count `n`.

    Args:
        n (int): Number of vertices in each quiver.
        max_rank (int): Maximum rank `r_max` assigned to each vertex.
        max_edges (int): Maximum edge multiplicity `w_max` between vertices.
        max_order (int): Truncation order for Hilbert series expansions.
        strict_hs (bool): Whether to raise an exception on invalid series.
        num_cpus (int): Number of CPU threads allocated for complex quivers.
        force_dfs (bool): Whether to force DFS evaluation over DP.
        with_flavors (bool): Whether to include flavor vertex assignments.
        compute_higgs (bool): Whether to evaluate Higgs branch Hilbert series.
        mem_limit (float): Minimum free system RAM threshold in GB.
        max_terms (int): Maximum polynomial term count in `PolySeries`.
        include_ugly (bool, optional): Whether to retain ugly quivers alongside
            good quivers. Defaults to False.
        pool (Any, optional): Multiprocessing pool for topology enumeration.
            Defaults to None.

    Returns:
        list[dict[str, Any]]: Sorted list of quiver evaluation task
        dictionaries.
    """
    print(f"Generating topologies for {n} nodes...")
    topologies = generate_connected_graphs(n, max_edges)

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

    tasks: list[dict[str, Any]] = []
    for res_tasks in results:
        tasks.extend(res_tasks)

    tasks.sort(
        key=lambda t: (t["dimCB"], t["dimHB"], tuple(sorted(t["configs"])))
    )
    return tasks


def generate_quiver_db(
    nodes: list[int],
    max_rank: int,
    max_edges: int,
    max_order: int,
    output_path: str,
    strict_hs: bool = False,
    num_cpus: int | None = None,
    parallelize_hs: bool = False,
    force_dfs: bool = False,
    with_flavors: bool = False,
    compute_higgs: bool = False,
    mem_limit: float = 0.0,
    max_terms: int = 10_000_000,
    include_ugly: bool = False,
) -> int:
    """Execute parallel quiver enumeration, HS evaluation, and checkpointing.

    Args:
        nodes (list[int]): Vertex counts to enumerate.
        max_rank (int): Maximum rank `r_max` per vertex.
        max_edges (int): Maximum edge multiplicity `w_max` per edge.
        max_order (int): Maximum `t`-expansion order for Hilbert series.
        output_path (str): Output JSON database file path.
        strict_hs (bool, optional): If True, raise on invalid series instead of
            skipping. Defaults to False.
        num_cpus (int | None, optional): Worker process / thread count.
            Defaults to `multiprocessing.cpu_count()`.
        parallelize_hs (bool, optional): If True, evaluate quivers sequentially
            using `num_cpus` internal threads per Hilbert series computation.
            Defaults to False.
        force_dfs (bool, optional): If True, force DFS monopole evaluation.
            Defaults to False.
        with_flavors (bool, optional): If True, enumerate flavor node
            combinations. Defaults to False.
        compute_higgs (bool, optional): If True, compute Higgs branch Hilbert
            series. Defaults to False.
        mem_limit (float, optional): Minimum free RAM in GB for Higgs branch
            evaluation. Defaults to 0.0.
        max_terms (int, optional): Maximum intermediate terms in `PolySeries`.
            Defaults to 10,000,000.
        include_ugly (bool, optional): If True, include ugly quivers. Defaults
            to False.

    Returns:
        int: Total number of quivers written to `output_path`.
    """
    if num_cpus is None:
        num_cpus = multiprocessing.cpu_count()

    out_dir = os.path.dirname(os.path.abspath(output_path)) or "."
    os.makedirs(out_dir, exist_ok=True)
    temp_fd, temp_path = tempfile.mkstemp(
        prefix=".quiver_db_", suffix=".json", dir=out_dir
    )
    print(f"Incremental results being saved to: {temp_path}")

    total_processed = 0
    completed = False
    interrupted = False
    active_pool: Any = None

    try:
        with os.fdopen(temp_fd, "w") as f_temp:
            f_temp.write("[\n")
            first = True

            try:
                for n in nodes:
                    active_pool = multiprocessing.Pool(
                        processes=num_cpus, initializer=init_worker
                    )
                    try:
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
                            pool=active_pool,
                        )
                    finally:
                        if not interrupted and active_pool is not None:
                            active_pool.close()
                            active_pool.join()
                            active_pool = None

                    if not tasks:
                        continue

                    if parallelize_hs:
                        simple_tasks = []
                        complex_tasks = tasks
                    else:
                        simple_tasks = [t for t in tasks if not t["is_complex"]]
                        complex_tasks = [t for t in tasks if t["is_complex"]]

                    print(
                        f"Processing n={n} quivers: "
                        f"{len(simple_tasks)} simple, "
                        f"{len(complex_tasks)} complex"
                    )

                    if simple_tasks:
                        for t in simple_tasks:
                            t["num_cpus"] = 1
                        active_pool = multiprocessing.Pool(
                            processes=num_cpus,
                            initializer=init_worker,
                            maxtasksperchild=1,
                        )
                        try:
                            for result in tqdm(
                                active_pool.imap(
                                    process_quiver_task,
                                    simple_tasks,
                                    chunksize=2,
                                ),
                                total=len(simple_tasks),
                                desc=f"HS & PL (n={n}, Simple)",
                                leave=False,
                            ):
                                if result is None:
                                    continue
                                if not first:
                                    f_temp.write(",\n")
                                f_temp.write(json.dumps(result, indent=4))
                                first = False
                                total_processed += 1
                        finally:
                            if not interrupted and active_pool is not None:
                                active_pool.close()
                                active_pool.join()
                                active_pool = None

                    if complex_tasks:
                        for t in tqdm(
                            complex_tasks,
                            desc=f"HS & PL (n={n}, Complex)",
                            leave=False,
                        ):
                            t["num_cpus"] = num_cpus
                            result = process_quiver_task(t)
                            if result is None:
                                continue
                            if not first:
                                f_temp.write(",\n")
                            f_temp.write(json.dumps(result, indent=4))
                            first = False
                            total_processed += 1

                    f_temp.flush()
                    checkpoint_results(temp_path, output_path)
                    if total_processed > 0:
                        print(
                            f"Checkpoint saved to {output_path} "
                            f"({total_processed} quivers total)"
                        )
            except KeyboardInterrupt:
                interrupted = True
                print(
                    "\n[Interrupted] Terminating workers and saving "
                    "completed quivers..."
                )
                try:
                    _kill_pool(active_pool)
                    active_pool = None
                    f_temp.flush()
                    if total_processed > 0:
                        checkpoint_results(temp_path, output_path)
                        print(
                            f"Saved {total_processed} completed quivers to "
                            f"{output_path}."
                        )
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                finally:
                    os._exit(130)

            f_temp.write("\n]")

        os.replace(temp_path, output_path)
        completed = True
        return total_processed
    finally:
        if not completed and not interrupted and os.path.exists(temp_path):
            print(
                "\n[CRASH] Exception occurred! Attempting final checkpoint..."
            )
            _kill_pool(active_pool)
            checkpoint_results(temp_path, output_path)
            print(f"Partial results preserved in: {output_path}")
            print(f"Original temporary file remains at: {temp_path}")


def main() -> None:
    """Parse command-line arguments and run the quiver database generator."""
    signal.signal(
        signal.SIGTERM,
        lambda _signum, _frame: (_ for _ in ()).throw(KeyboardInterrupt()),
    )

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
        help="Number of CPUs to use for parallel HS computation",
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
        help="Raise an error if the HS does not start with 1",
    )
    parser.add_argument(
        "--parallelize_hs",
        action="store_true",
        help="Parallelize within the HS computation",
    )
    parser.add_argument(
        "--force_dfs",
        action="store_true",
        help="Force the use of DFS for all HS computations",
    )
    parser.add_argument(
        "--higgs",
        action="store_true",
        help="Include Higgs Branch Hilbert Series computation",
    )
    parser.add_argument(
        "--with_flavors",
        action="store_true",
        help="Include flavor node assignments (adjacent flavors disallowed)",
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
        help="Hard cap on total term count in PolySeries",
    )
    parser.add_argument(
        "--ugly",
        action="store_true",
        help="Include 'Ugly' quivers in the database alongside 'Good' ones",
    )

    args = parser.parse_args()

    if args.max_terms is None:
        args.max_terms = 0 if args.mem_limit == 0.0 else 10_000_000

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
    print(
        f"Found and saved {num_found} unique {quiver_type_str} "
        f"connected quivers to {args.output}"
    )


if __name__ == "__main__":
    main()
