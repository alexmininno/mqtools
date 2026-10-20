"""
Script: generate_star_db.py
Description:
    Generates databases of Star-Shaped Quivers for T[SU(N)] theories (E8-type constraints).
    Uses a Layer-wise Parallel BFS approach to efficiently explore the deformation graph.
    Supports "Tunneling" through non-star intermediate quivers to find isolated star components.
    Tracks ancestry to link tunneled stars back to their star ancestors.

Usage:
    python generate_star_db.py

Configuration:
    Adjust constants (MIN_CENTRAL_NODE_N, MAX_WORKERS, etc.) at the top of the file.
"""

import os
import json
import networkx as nx
import numpy as np
import sys
import concurrent.futures
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

# Ensure local imports work

from mqtools.generation.search import E8QuiverDatabase
from mqtools.generation.merging import TRhoSigmaMerger
from mqtools.quiver import Quiver

# Import the worker function from the external module
from mqtools.generation_worker import (
    expand_batch,
    get_quiver_id,
    save_database_graph,
    load_database_graph,
)

# --- INPUTS ---
MIN_CENTRAL_NODE_N = 8  # Loop from N=6 to this value
MAX_CENTRAL_NODE_N = 8
MAX_HB_DIM = 100  # Maximum Higgs Branch dimension to include
OUTPUT_DIR = "databases/raw"  # Output directory
MAX_WORKERS = os.cpu_count()  # Number of parallel processes
BATCH_SIZE = 100  # Number of quivers per worker task

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)


# --- Main Generation Logic ---
def main():
    print(
        f"Starting LAYER-WISE PARALLEL Database Generation (Disk-Based Queue)."
    )
    print(f"Central Node N: {MIN_CENTRAL_NODE_N} to {MAX_CENTRAL_NODE_N}")
    print(f"Max HB Dimension: {MAX_HB_DIM}")
    print(f"Parallel Workers: {MAX_WORKERS}")
    print(f"Batch Size: {BATCH_SIZE}")

    # OUTER LOOP: Iterate over Central Node Rank N
    for n_val in range(MIN_CENTRAL_NODE_N, MAX_CENTRAL_NODE_N + 1):
        print(f"\n=== Processing E8 Seeds for Central Node N={n_val} ===")

        current_max_depth = 7

        # 1. Generate Initial Seeds for this N
        try:
            e8_db = E8QuiverDatabase(N=n_val, max_hb=MAX_HB_DIM)
        except Exception as e:
            print(f"Error accessing database for N={n_val}: {e}")
            continue

        seeds_by_hb = {}
        seed_count = 0
        for q in e8_db:
            if not isinstance(q, Quiver):
                q = TRhoSigmaMerger.merge(q)

            # Validation Checks for Seeds
            if q.classify_quiver() != "Good":
                continue
            if q.is_scaled_affine():
                continue
            hb = q.dim_hb()
            if hb > MAX_HB_DIM:
                continue

            if hb not in seeds_by_hb:
                seeds_by_hb[hb] = []
            seeds_by_hb[hb].append(q)
            seed_count += 1

        print(f"Found {seed_count} valid seeds for N={n_val}.")

        # 2. Process each HB dimension (Sequentially per HB, Parallel within HB)
        # We perform BFS *layer by layer* in parallel.
        for hb, seeds in seeds_by_hb.items():
            filename = os.path.join(OUTPUT_DIR, f"dataquiver_hb{hb}.json")
            print(f"  HB={hb}: Expanding into {filename}...")

            # Load existing quivers to RESUME/EXPAND exploration
            visited_ids = set()
            existing_quivers = []

            if os.path.exists(filename):
                print(
                    f"  Loading existing database from {filename} to expand..."
                )
                try:
                    full_graph = load_database_graph(filename)
                    visited_ids = set(full_graph.nodes())

                    for _, data in full_graph.nodes(data=True):
                        # Reconstruct Quiver object from stored attributes
                        if "adj" in data and "ranks" in data:
                            ranks = data["ranks"]
                            adj = data["adj"]

                            # Reconstruct edge list from adj matrix
                            edges_list = []
                            num_nodes = len(ranks)
                            for r in range(num_nodes):
                                for c in range(r + 1, num_nodes):
                                    w = adj[r][c]
                                    if w > 0 and w != float("inf"):
                                        edges_list.append((r, c, int(w)))

                            q_rec = Quiver(
                                node_list=ranks, edges_list=edges_list
                            )
                            existing_quivers.append(q_rec)

                    print(
                        f"  Loaded {len(existing_quivers)} existing quivers for expansion."
                    )
                    del full_graph  # Free memory immediately

                except Exception as e:
                    print(f"  Warning: Failed to load existing database: {e}")

            # db_graph will now act as a "delta_graph" holding only new changes
            db_graph = nx.DiGraph()

            # Helper to merge and save
            def merge_and_save(delta_graph, fname):
                if not delta_graph.nodes():
                    return

                # Load full graph into memory only for saving
                full_graph = load_database_graph(fname)

                # Merge delta into full
                # Note: valid_graph.update(delta) preserves attributes of existing nodes
                # even if they appear as bare nodes in delta
                full_graph.update(delta_graph)

                # Save and clear memory
                save_database_graph(full_graph, fname)
                del full_graph

            # --- DISK QUEUE INITIALIZATION ---
            from mqtools.queue import DiskQueue

            try:
                # Initialize DiskQueue
                # Use local temp dir to avoid Google Drive sync timeouts
                queue_dir = os.path.expanduser("~/.cache/mqtools_temp")
                with DiskQueue(
                    directory=queue_dir, N=n_val, hb=hb
                ) as disk_queue:
                    # Enqueue Seeds AND Existing Quivers
                    enqueued_ids = set()

                    # 1. Fresh Seeds
                    for q in seeds:
                        qid = get_quiver_id(q)
                        if qid not in visited_ids:
                            db_graph.add_node(
                                qid,
                                adj=q.get_adj_matrix(),
                                ranks=[n.rank for n in q.nodes],
                                dimHB=hb,
                            )
                            visited_ids.add(qid)

                        if qid not in enqueued_ids:
                            disk_queue.enqueue((q, 0, qid, ""))
                            enqueued_ids.add(qid)

                    # 2. Existing Quivers (Resume/Expand)
                    for q in existing_quivers:
                        qid = get_quiver_id(q)
                        if qid not in enqueued_ids:
                            # Treat existing stars as new starting points (depth 0) for tunnels
                            disk_queue.enqueue((q, 0, qid, ""))
                            enqueued_ids.add(qid)

                    # Clear existing_quivers to free memory
                    del existing_quivers

                    # Initial Save for Seeds
                    merge_and_save(db_graph, filename)
                    db_graph.clear()  # Clear memory

                    # Prepare for BFS by swapping 'next' (seeds) to 'current'
                    if not disk_queue.swap_layers():
                        print(f"  HB={hb}: No seeds to process.")
                        continue

                    # BFS Loop
                    layer_count = 0
                    with ProcessPoolExecutor(
                        max_workers=MAX_WORKERS
                    ) as executor:
                        # We use a manual loop instead of queue boolean check because of disk swapping

                        while True:  # layer loop
                            layer_count += 1
                            # Initialize progress bar for this layer
                            total_items = len(disk_queue)
                            with tqdm(
                                total=total_items,
                                desc=f"    Layer {layer_count}",
                                unit="quivers",
                            ) as pbar:
                                # Process current layer from disk until empty
                                while True:
                                    DISK_CHUNK_SIZE = 100000

                                    chunk = disk_queue.fetch_batch(
                                        DISK_CHUNK_SIZE
                                    )
                                    if not chunk:
                                        # Layer done
                                        break

                                    # Update progress bar
                                    pbar.update(len(chunk))

                                    # Process this chunk
                                    # Split chunk into batches for workers
                                    batches = []
                                    for i in range(0, len(chunk), BATCH_SIZE):
                                        batch = chunk[i : i + BATCH_SIZE]
                                        # Pack arguments for worker: (batch, n_val, hb, max_depth)
                                        # Note: batch now contains tuples of 4 elements
                                        batches.append(
                                            (
                                                batch,
                                                n_val,
                                                hb,
                                                current_max_depth,
                                            )
                                        )

                                    # Execute
                                    all_results = executor.map(
                                        expand_batch, batches
                                    )

                                    # Process Results
                                    for batch_results in all_results:
                                        for res in batch_results:
                                            res_type = res["type"]
                                            res_q = res["res_q"]
                                            res_id = get_quiver_id(res_q)

                                            if res_type == "star":
                                                # It's a star quiver (either found directly or via tunnel)
                                                if res_id not in visited_ids:
                                                    # New Node
                                                    db_graph.add_node(
                                                        res_id,
                                                        adj=res_q.get_adj_matrix(),
                                                        ranks=[
                                                            n.rank
                                                            for n in res_q.nodes
                                                        ],
                                                        dimHB=hb,
                                                    )
                                                    visited_ids.add(res_id)

                                                    # Recurse: It's a new star, so it becomes the ancestor for next steps
                                                    disk_queue.enqueue(
                                                        (res_q, 0, res_id, "")
                                                    )

                                                # Edges
                                                # We always try to add edge if we have info
                                                # If parent_id is not in db_graph (because it was flushed),
                                                # NetworkX adds it as a bare node. 'update' handles this correctly.
                                                if res["edge_info"]:
                                                    parent_id = res["parent_id"]
                                                    # We only add edge if parent is known (visited) and edge doesn't exist
                                                    # But we can't easily check 'has_edge' on disk without loading.
                                                    # We accept that we might overwrite edges or add them again.
                                                    # Since NetworkX MultiDiGraph/DiGraph handles same-edge overwrites/duplicates (for DiGraph),
                                                    # we assume duplicates are fine or effectively ignored during merge if identical.
                                                    # However, we should try to avoid adding if we know it exists.
                                                    # For now, we add it to delta.

                                                    (
                                                        deformation_name,
                                                        multiplier,
                                                    ) = res["edge_info"]
                                                    db_graph.add_edge(
                                                        parent_id,
                                                        res_id,
                                                        deformation=deformation_name,
                                                        multiplier=multiplier,
                                                    )

                                            elif res_type == "tunnel":
                                                # It's a non-star intermediate
                                                # Keep recursing with updated metadata
                                                disk_queue.enqueue(
                                                    (
                                                        res_q,
                                                        res["new_depth"],
                                                        res["ancestor_id"],
                                                        res["new_path_str"],
                                                    )
                                                )

                                        # INCREMENTAL SAVE: Prevent RAM saturation.
                                        # Avoids saving per result or per layer.
                                        if len(db_graph) > 5000:
                                            tqdm.write(
                                                f"      Saving intermediate {len(db_graph)} items..."
                                            )
                                            merge_and_save(db_graph, filename)
                                            db_graph.clear()

                            # End of Layer: Check if we have items for next layer
                            # Flush pending graph updates
                            merge_and_save(db_graph, filename)
                            db_graph.clear()

                            # Swap layers
                            has_next = disk_queue.swap_layers()
                            if not has_next:
                                print(f"    BFS Complete for HB={hb}.")
                                break

                # Final Cleanup / Deduplication for this HB
                # Ensure the file is clean and has no duplicate edges
                if os.path.exists(filename):
                    print(f"  Finalizing {filename} (removing duplicates)...")
                    full_graph = load_database_graph(filename)
                    # Force DiGraph to merge multi-edges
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
