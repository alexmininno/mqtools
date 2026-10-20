r"""Generate deformation databases of $E_8$-type unitary star-shaped quivers.

Seeds a layer-wise breadth-first search (BFS) from $T[\text{SU}(N)]$ star
quivers in `E8QuiverDatabase` partitioned by Higgs branch dimension
$\dim_{\mathbb{H}}\mathcal{M}_H$. Explores quiver deformations in parallel
using `DiskQueue` and `expand_batch`, tunneling through non-star intermediate
quivers to link isolated star-shaped descendants back to their star ancestors.
"""

import os
import sys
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
    """Execute the layer-wise parallel BFS over central node ranks $N$."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Starting LAYER-WISE PARALLEL Database Generation (DiskQueue).")
    print(f"Central Node N: {MIN_CENTRAL_NODE_N} to {MAX_CENTRAL_NODE_N}")
    print(f"Max HB Dimension: {MAX_HB_DIM}")
    print(f"Parallel Workers: {MAX_WORKERS}")
    print(f"Batch Size: {BATCH_SIZE}")

    for n_val in range(MIN_CENTRAL_NODE_N, MAX_CENTRAL_NODE_N + 1):
        print(f"\n=== Processing E8 Seeds for Central Node N={n_val} ===")

        current_max_depth = 7

        try:
            e8_db = E8QuiverDatabase(N=n_val, max_hb=MAX_HB_DIM)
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
            if hb > MAX_HB_DIM:
                continue

            seeds_by_hb.setdefault(hb, []).append(q)
            seed_count += 1

        print(f"Found {seed_count} valid seeds for N={n_val}.")

        for hb, seeds in seeds_by_hb.items():
            filename = os.path.join(OUTPUT_DIR, f"dataquiver_hb{hb}.json")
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
                    print(
                        f"  Warning: Failed to load existing database: {exc}"
                    )

            db_graph = nx.DiGraph()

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
                    with ProcessPoolExecutor(
                        max_workers=MAX_WORKERS
                    ) as executor:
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
                                            chunk[i : i + BATCH_SIZE],
                                            n_val,
                                            hb,
                                            current_max_depth,
                                        )
                                        for i in range(
                                            0, len(chunk), BATCH_SIZE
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

                if os.path.exists(filename):
                    print(f"  Finalizing {filename} (removing duplicates)...")
                    full_graph = load_database_graph(filename)
                    clean_graph = nx.DiGraph(full_graph)
                    save_database_graph(clean_graph, filename)
                    del full_graph
                    del clean_graph

            except KeyboardInterrupt:
                print(f"\nCaught KeyboardInterrupt during HB={hb} processing.")
                if len(db_graph) > 0:
                    print(
                        f"Saving {len(db_graph)} pending items to {filename}..."
                    )
                    merge_and_save(db_graph, filename)
                print("Exiting safely.")
                sys.exit(0)

    print("\nAll tasks completed.")


if __name__ == "__main__":
    main()
