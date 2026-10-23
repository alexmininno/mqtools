"""Multiprocessing worker routines for parallel quiver generation pipelines.

Executes distributed quiver deformations, canonical isomorphism hashing, and
database export across worker subprocesses.
"""

import json
import os

import networkx as nx

from mqtools.deformation.deformer import QuiverDeformer
from mqtools.quiver import Quiver


# --- Helper Functions (Duplicated here for worker process access) ---
def get_quiver_id(quiver: Quiver) -> str:
    """Generate unique ID based on graph structure, ranks, and edge weights.

    Args:
        quiver (Quiver): The quiver graph to hash.

    Returns:
        str: Hexadecimal Weisfeiler--Lehman hash including rebalancing flags.
    """
    return quiver.get_wl_hash(include_rebalancing=True)


def save_database_graph(graph: nx.DiGraph, filename: str):
    """Serialize a NetworkX directed graph to disk in JSON node-link format.

    Writes first to a process-specific temporary file before atomic renaming
    to prevent file corruption during concurrent worker access.

    Args:
        graph (nx.DiGraph): The graph representing the quiver transition
            database.
        filename (str): Target destination path for the JSON graph file.
    """
    data = nx.node_link_data(graph)
    payload = json.dumps(data, indent=2)
    temp_filename = filename + f".tmp.{os.getpid()}"
    with open(temp_filename, "w") as f:
        f.write(payload)
    os.replace(temp_filename, filename)


def load_database_graph(filename: str) -> nx.DiGraph:
    """Deserialize a NetworkX directed graph from a JSON node-link file.

    Args:
        filename (str): Path to the JSON graph file on disk.

    Returns:
        nx.DiGraph: The reconstructed directed graph, or an empty graph if the
            target file does not exist.
    """
    if os.path.exists(filename):
        with open(filename) as f:
            return nx.node_link_graph(json.load(f))
    return nx.DiGraph()


def load_visited_ids(filename: str) -> set:
    """Load only the node IDs from a JSON graph file.

    Avoids constructing the full NetworkX graph to save memory.

    Args:
        filename (str): Path to the JSON graph file on disk.

    Returns:
        set: Set of visited quiver node ID strings.
    """
    if os.path.exists(filename):
        with open(filename) as f:
            try:
                data = json.load(f)
                return {node["id"] for node in data.get("nodes", [])}
            except json.JSONDecodeError:
                return set()
    return set()


# --- Worker Function for Parallel Processing ---
def process_hb_seeds(
    hb: int,
    seeds: list[Quiver],
    current_max_depth: int,
    output_dir: str,
) -> str:
    """Process seed quivers for a specific Higgs branch dimension `hb`.

    Args:
        hb (int): Higgs branch dimension.
        seeds (list[Quiver]): List of seed quivers.
        current_max_depth (int): Maximum recursion depth for non-star quivers.
        output_dir (str): Directory to save database files.

    Returns:
        str: Status summary message reporting the number of processed items.
    """
    filename = os.path.join(output_dir, f"dataquiver_hb{hb}.json")

    # LOAD existing database
    # NOTE: Since we parallelize over HB, no two processes write to the same
    # file.
    db_graph = load_database_graph(filename)

    # Queue now stores tuples: (quiver, depth_of_non_star_chain)
    queue = []
    visited_ids = set(db_graph.nodes())

    # Add seeds
    new_seeds_count = 0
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
            new_seeds_count += 1

        # Always add to queue to explore deformations (daughters),
        # even if the seed itself is already in the DB.
        queue.append((q, 0))

    if not queue:
        return f"  HB={hb}: No seeds to process."

    # BFS Expansion
    processed_count = 0
    while queue:
        curr_q, depth = queue.pop(0)  # Pop tuple
        curr_id = get_quiver_id(curr_q)

        # Safety check using dynamic depth (n_val)
        if not curr_q.is_star_shaped() and depth >= current_max_depth:
            continue

        deformer = QuiverDeformer(curr_q)

        # Use check_hb=True to enforce HB preservation at source
        for name, _, _, mult, res_q in deformer.find_subtractions(
            check_hb=True
        ):
            # Calculate properties
            res_id = get_quiver_id(res_q)
            is_star = res_q.is_star_shaped()
            classification = res_q.classify_quiver()
            res_hb = res_q.dim_hb()

            # --- GLOBAL FILTERS (Star AND Non-Star) ---
            # User requirement: At every step, quiver must be "Good" and
            # preserve HB.
            if classification != "Good" or res_hb != hb:
                continue

            # --- BRANCHING ---
            if is_star:
                # 1. FOUND VALID STAR QUIVER -> Save
                if not res_q.is_scaled_affine():
                    if res_id not in visited_ids:
                        db_graph.add_node(
                            res_id,
                            adj=res_q.get_adj_matrix(),
                            ranks=[n.rank for n in res_q.nodes],
                            dimHB=hb,
                        )

                        # Always recurse from any found star-shaped quiver
                        queue.append((res_q, 0))  # Reset depth to 0

                        visited_ids.add(res_id)

                    # Add edge only if source was also star-shaped (edges
                    # tracked in DB)
                    if curr_q.is_star_shaped() and not db_graph.has_edge(
                        curr_id, res_id
                    ):
                        db_graph.add_edge(
                            curr_id,
                            res_id,
                            deformation=name,
                            multiplier=mult,
                        )

            else:
                # 2. TUNNELING (Non-Star)
                # We already checked it is Good and Preserves HB.
                # Only constraint left is depth.
                if depth < current_max_depth:
                    queue.append((res_q, depth + 1))

        processed_count += 1

    # Save merged result
    save_database_graph(db_graph, filename)
    return f"  HB={hb}: Processed {processed_count} items. Saved to {filename}."


# --- NEW: Batch Expansion for Layer-wise Parallelism ---
def expand_batch(batch_data):
    """Expands a batch of quivers by finding valid subtractions.

    Args:
        batch_data: columns containing (quiver_list, n_val, hb_val, max_depth)
        quiver_list is list of tuples: (quiver, depth, ancestor_id, path_str)

    Returns:
        results: List of dicts with keys:
            - type: "star" or "tunnel"
            - res_q: The resulting quiver
            - parent_id: ID of the parent (or ancestor if coming from tunnel)
            - edge_info: (deformation_name, multiplier) or None

            For "tunnel" type, also includes:
            - new_depth
            - ancestor_id
            - new_path_str
    """
    quivers_with_meta, _n_val, hb_val, max_depth = batch_data
    results = []

    for curr_q, depth, ancestor_id, path_str in quivers_with_meta:
        curr_id = get_quiver_id(curr_q)

        # Safety / Depth check
        if not curr_q.is_star_shaped() and depth >= max_depth:
            continue

        deformer = QuiverDeformer(curr_q)

        # 1. Deform
        # Enforce HB preservation at source
        for name, _, _, mult, res_q in deformer.find_subtractions(
            check_hb=True
        ):
            # 2. Compute Properties
            classification = res_q.classify_quiver()
            res_hb = res_q.dim_hb()

            # 3. Global Filter (Must be Good + Preserve HB)
            if classification != "Good" or res_hb != hb_val:
                continue

            is_star = res_q.is_star_shaped()

            # 4. Branching Logic
            if is_star:
                if not res_q.is_scaled_affine():
                    # FOUND A STAR QUIVER

                    # Determine the "Edge" to save
                    edge_info = None
                    final_parent_id = None

                    if curr_q.is_star_shaped():
                        # Direct deformation Star -> Star
                        edge_info = (name, mult)
                        final_parent_id = curr_id
                    else:
                        # Coming out of a tunnel: Ancestor -> ... -> Star
                        # We use the ancestor_id as the parent
                        compound_name = (
                            f"{path_str}->{name}" if path_str else name
                        )
                        edge_info = (
                            compound_name,
                            1,
                        )  # Multiplier undefined for compound, use 1
                        final_parent_id = ancestor_id

                    results.append(
                        {
                            "type": "star",
                            "res_q": res_q,
                            "parent_id": final_parent_id,
                            "edge_info": edge_info,
                            "new_depth": 0,
                        }
                    )

            else:
                # TUNNELING (Non-Star)
                if depth < max_depth:
                    # Continue tracking ancestry

                    if curr_q.is_star_shaped():
                        # Entering tunnel: Current star is the ancestor
                        new_ancestor = curr_id
                        new_path = name
                    else:
                        # Already in tunnel: Keep existing ancestor, append path
                        new_ancestor = ancestor_id
                        new_path = f"{path_str}->{name}" if path_str else name

                    results.append(
                        {
                            "type": "tunnel",
                            "res_q": res_q,
                            "new_depth": depth + 1,
                            "ancestor_id": new_ancestor,
                            "new_path_str": new_path,
                        }
                    )

    return results
