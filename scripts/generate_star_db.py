"""Generate deformation databases of `E_8`-type unitary star-shaped quivers.

Seeds a layer-wise breadth-first search (BFS) from `T[SU(N)]` star quivers in
`E8QuiverDatabase` partitioned by Higgs branch dimension `dim_H M_H`. Explores
quiver deformations in parallel using `DiskQueue` and `expand_batch`, tunneling
through non-star intermediate quivers to link isolated star-shaped descendants
back to their star ancestors.
"""

import argparse
import contextlib
import os
import signal
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
from tqdm import tqdm

from mqtools import (
    DiskQueue,
    E8QuiverDatabase,
    Quiver,
    expand_batch,
    get_quiver_id,
    load_database_graph,
    save_database_graph,
    star_quiver,
)


MIN_CENTRAL_NODE_N = 8
MAX_CENTRAL_NODE_N = 8
MAX_HB_DIM = 100
OUTPUT_DIR = "databases/raw"
MAX_WORKERS = os.cpu_count()
BATCH_SIZE = 100
DISK_CHUNK_SIZE = 100_000


def init_worker() -> None:
    """Ignore `SIGINT` in worker processes so the parent coordinates exit."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for `E_8` star-quiver BFS generation.

    Returns:
        argparse.Namespace: Parsed configuration parameters.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Generate deformation databases of E_8-type unitary star-shaped "
            "quivers via layer-wise parallel BFS."
        )
    )
    parser.add_argument(
        "--min-N",
        type=int,
        default=MIN_CENTRAL_NODE_N,
        help=(
            "Minimum central gauge node rank N "
            f"(default: {MIN_CENTRAL_NODE_N})."
        ),
    )
    parser.add_argument(
        "--max-N",
        type=int,
        default=MAX_CENTRAL_NODE_N,
        help=(
            "Maximum central gauge node rank N "
            f"(default: {MAX_CENTRAL_NODE_N})."
        ),
    )
    parser.add_argument(
        "--max-hb",
        type=int,
        default=MAX_HB_DIM,
        help=(
            f"Maximum Higgs branch dimension dim_H M_H (default: {MAX_HB_DIM})."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=OUTPUT_DIR,
        help=f"Output directory for JSON graph files (default: {OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=MAX_WORKERS,
        help=f"Number of parallel worker processes (default: {MAX_WORKERS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Quiver batch size per worker task (default: {BATCH_SIZE}).",
    )
    return parser.parse_args()


def merge_and_save(delta_graph: nx.DiGraph, fname: str) -> None:
    """Merge incremental `delta_graph` updates into the serialized graph file.

    Args:
        delta_graph (nx.DiGraph): Directed graph containing newly discovered
            quiver nodes and deformation edges.
        fname (str): Path to the target JSON node-link database file.
    """
    if not delta_graph.nodes():
        return

    full_graph = load_database_graph(fname)
    full_graph.update(delta_graph)
    save_database_graph(full_graph, fname)
    del full_graph


def main() -> None:
    """Execute the layer-wise parallel BFS over central node ranks `N`."""
    signal.signal(
        signal.SIGTERM,
        lambda _signum, _frame: (_ for _ in ()).throw(KeyboardInterrupt()),
    )

    args = parse_args()
    min_n = args.min_N
    max_n = args.max_N
    max_hb = args.max_hb
    output_dir = args.output_dir
    max_workers = args.workers
    batch_size = args.batch_size

    os.makedirs(output_dir, exist_ok=True)

    print("Starting LAYER-WISE PARALLEL Database Generation (DiskQueue).")
    print(f"Central Node N: {min_n} to {max_n}")
    print(f"Max HB Dimension: {max_hb}")
    print(f"Parallel Workers: {max_workers}")
    print(f"Batch Size: {batch_size}")

    for n_val in range(min_n, max_n + 1):
        print(f"\n=== Processing E8 Seeds for Central Node N={n_val} ===")

        current_max_depth = 7

        try:
            e8_db = E8QuiverDatabase(N=n_val, max_hb=max_hb)
        except (ValueError, TypeError, KeyError) as exc:
            print(f"Error accessing database for N={n_val}: {exc}")
            continue

        seeds_by_hb: dict[int, list[Quiver]] = {}
        seed_count = 0
        for q in e8_db:
            if not isinstance(q, Quiver):
                q = star_quiver(q)

            if q.classify_quiver() != "Good" or q.is_scaled_affine():
                continue
            hb = q.dim_hb()
            if hb > max_hb:
                continue

            seeds_by_hb.setdefault(hb, []).append(q)
            seed_count += 1

        print(f"Found {seed_count} valid seeds for N={n_val}.")

        for hb, seeds in seeds_by_hb.items():
            filename = os.path.join(output_dir, f"dataquiver_hb{hb}.json")
            print(f"  HB={hb}: Expanding into {filename}...")

            visited_ids: set[str] = set()
            existing_quivers: list[Quiver] = []

            if os.path.exists(filename):
                print(
                    f"  Loading existing database from {filename} to expand..."
                )
                try:
                    full_graph = load_database_graph(filename)
                    visited_ids = set(full_graph.nodes())

                    for _, data in full_graph.nodes(data=True):
                        if "adj" in data and "ranks" in data:
                            q_rec = Quiver.from_adjacency(
                                data["adj"], data["ranks"]
                            )
                            existing_quivers.append(q_rec)

                    print(
                        f"  Loaded {len(existing_quivers)} existing quivers "
                        "for expansion."
                    )
                    del full_graph
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    print(f"  Warning: Failed to load existing database: {exc}")

            db_graph = nx.DiGraph()
            executor: ProcessPoolExecutor | None = None
            interrupted = False

            try:
                queue_dir = os.path.expanduser("~/.cache/mqtools_temp")
                with DiskQueue(
                    directory=queue_dir, N=n_val, hb=hb
                ) as disk_queue:
                    enqueued_ids: set[str] = set()

                    for q in seeds:
                        qid = get_quiver_id(q)
                        if qid not in visited_ids:
                            db_graph.add_node(
                                qid,
                                adj=q.get_adj_matrix(),
                                ranks=[node.rank for node in q.nodes],
                                dimHB=hb,
                            )
                            visited_ids.add(qid)

                        if qid not in enqueued_ids:
                            disk_queue.enqueue((q, 0, qid, ""))
                            enqueued_ids.add(qid)

                    for q in existing_quivers:
                        qid = get_quiver_id(q)
                        if qid not in enqueued_ids:
                            disk_queue.enqueue((q, 0, qid, ""))
                            enqueued_ids.add(qid)

                    del existing_quivers

                    merge_and_save(db_graph, filename)
                    db_graph.clear()

                    if not disk_queue.swap_layers():
                        print(f"  HB={hb}: No seeds to process.")
                        continue

                    layer_count = 0
                    executor = ProcessPoolExecutor(
                        max_workers=max_workers, initializer=init_worker
                    )
                    try:
                        while True:
                            layer_count += 1
                            total_items = len(disk_queue)
                            with tqdm(
                                total=total_items,
                                desc=f"    Layer {layer_count}",
                                unit="quivers",
                            ) as pbar:
                                while True:
                                    chunk = disk_queue.fetch_batch(
                                        DISK_CHUNK_SIZE
                                    )
                                    if not chunk:
                                        break

                                    pbar.update(len(chunk))

                                    batches = [
                                        (
                                            chunk[i : i + batch_size],
                                            n_val,
                                            hb,
                                            current_max_depth,
                                        )
                                        for i in range(
                                            0, len(chunk), batch_size
                                        )
                                    ]

                                    all_results = executor.map(
                                        expand_batch, batches
                                    )

                                    for batch_results in all_results:
                                        for res in batch_results:
                                            res_type = res["type"]
                                            res_q = res["res_q"]
                                            res_id = get_quiver_id(res_q)

                                            if res_type == "star":
                                                if res_id not in visited_ids:
                                                    res_adj = (
                                                        res_q.get_adj_matrix()
                                                    )
                                                    res_ranks = [
                                                        nd.rank
                                                        for nd in res_q.nodes
                                                    ]
                                                    db_graph.add_node(
                                                        res_id,
                                                        adj=res_adj,
                                                        ranks=res_ranks,
                                                        dimHB=hb,
                                                    )
                                                    visited_ids.add(res_id)
                                                    disk_queue.enqueue(
                                                        (res_q, 0, res_id, "")
                                                    )

                                                if res["edge_info"]:
                                                    parent_id = res["parent_id"]
                                                    (
                                                        deformation_name,
                                                        multiplier,
                                                    ) = res["edge_info"]
                                                    db_graph.add_edge(
                                                        parent_id,
                                                        res_id,
                                                        deformation=(
                                                            deformation_name
                                                        ),
                                                        multiplier=multiplier,
                                                    )

                                            elif res_type == "tunnel":
                                                disk_queue.enqueue(
                                                    (
                                                        res_q,
                                                        res["new_depth"],
                                                        res["ancestor_id"],
                                                        res["new_path_str"],
                                                    )
                                                )

                                        if len(db_graph) > 5000:
                                            tqdm.write(
                                                "      Saving intermediate "
                                                f"{len(db_graph)} items..."
                                            )
                                            merge_and_save(db_graph, filename)
                                            db_graph.clear()

                            merge_and_save(db_graph, filename)
                            db_graph.clear()

                            if not disk_queue.swap_layers():
                                print(f"    BFS Complete for HB={hb}.")
                                break
                    finally:
                        if not interrupted and executor is not None:
                            executor.shutdown(wait=True)
                            executor = None

                if os.path.exists(filename):
                    print(f"  Finalizing {filename} (removing duplicates)...")
                    full_graph = load_database_graph(filename)
                    clean_graph = nx.DiGraph(full_graph)
                    save_database_graph(clean_graph, filename)
                    del full_graph
                    del clean_graph

            except KeyboardInterrupt:
                interrupted = True
                print(
                    f"\n[Interrupted] Caught KeyboardInterrupt during HB={hb} "
                    "processing. Terminating workers..."
                )
                try:
                    if executor is not None:
                        procs = list(
                            (
                                getattr(executor, "_processes", None) or {}
                            ).values()
                        )
                        for p in procs:
                            with contextlib.suppress(OSError):
                                if p is not None and p.pid and p.is_alive():
                                    os.kill(p.pid, signal.SIGKILL)
                        executor.shutdown(wait=False, cancel_futures=True)
                        executor = None
                    if len(db_graph) > 0:
                        print(
                            f"Saving {len(db_graph)} pending items to "
                            f"{filename}..."
                        )
                        merge_and_save(db_graph, filename)
                    print("Exiting safely.")
                finally:
                    os._exit(130)

    print("\nAll tasks completed.")


if __name__ == "__main__":
    main()
