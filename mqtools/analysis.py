from typing import List, Union, Optional
import networkx as nx
import numpy as np
from .core import Quiver


def compute_connection(quiver: Quiver):
    """Assign cluster IDs to connected components."""
    # Reset clusters
    for _, node_data in quiver.graph.nodes(data=True):
        node_data["data"].cluster = None

    cluster_id = 0
    for component in nx.connected_components(quiver.graph):
        for node_idx in component:
            quiver.graph.nodes[node_idx]["data"].cluster = str(cluster_id)
        cluster_id += 1
    # Store ncc on the object?
    # Original code did self.ncc = cluster_id.
    # We can attach it dynamically or return it.
    # For compatibility, let's attach validation logic elsewhere
    # or assume the user handles it.
    # But for now, we'll return the number of connected components.
    return cluster_id


def find_center_node(quiver: Quiver) -> Optional[int]:
    """
    Identifies the central node of a star-shaped quiver.
    Criteria:
    1. Node with degree >= 3.
    2. If multiple nodes have degree >= 3, return None.
    3. If linear, return node with max rank.
    """
    deg_map = dict(quiver.graph.degree())
    candidates = [n for n, d in deg_map.items() if d >= 3]

    if len(candidates) > 1:
        return None  # Multiple branching points
    if len(candidates) == 1:
        return candidates[0]

    # Linear case
    if quiver.n == 0:
        return None

    # Sort by rank descending
    nodes_by_rank = sorted(
        quiver.graph.nodes(data=True),
        key=lambda x: (x[1]["data"].rank, quiver.graph.degree(x[0])),
        reverse=True,
    )
    return nodes_by_rank[0][0]


def is_star_shaped(quiver: Quiver) -> bool:
    """
    Checks if the quiver is star-shaped (Tree, Simply Laced, At most one center).
    """
    # 1. Check for Tree structure (Connected + Acyclic)
    if quiver.n > 0 and not nx.is_tree(quiver.graph):
        return False

    # 2. Check for Simply Laced (all weights == 1)
    for u, v, data in quiver.graph.edges(data=True):
        if data.get("weight", 1) != 1:
            return False

    # 3. Check for single center
    center = find_center_node(quiver)
    return center is not None


def get_legs_lengths(quiver: Quiver) -> List[int]:
    """Returns a sorted list of the lengths of the legs connected to the central node."""
    center = find_center_node(quiver)
    if center is None:
        return []

    # Remove center and find connected components (legs)
    g_temp = quiver.graph.copy()
    g_temp.remove_node(center)

    lengths = []
    for component in nx.connected_components(g_temp):
        lengths.append(len(component))

    return sorted(lengths)


def is_scaled_affine(quiver: Quiver) -> bool:
    """
    Checks if the quiver is a scaled version of an Affine Dynkin diagram
    (D4, E6, E7, E8).
    """
    ranks = [node.rank for node in quiver.nodes]
    if not ranks:
        return False

    # Compute GCD of all ranks
    common_factor = ranks[0]
    for r in ranks[1:]:
        common_factor = np.gcd(common_factor, r)

    if common_factor <= 1:
        return False

    lengths = get_legs_lengths(quiver)
    affine_signatures = [
        [1, 1, 1, 1],  # D4
        [2, 2, 2],  # E6
        [1, 3, 3],  # E7
        [1, 2, 5],  # E8
    ]
    return lengths in affine_signatures


def is_e_shaped(quiver: Quiver, series: str) -> bool:
    """Checks if the quiver matches E6, E7, E8 structure based on leg lengths."""
    lengths = get_legs_lengths(quiver)
    if series == "E6":
        return lengths == [1, 2, 2]
    elif series == "E7":
        return lengths == [1, 2, 3]
    elif series == "E8":
        return lengths == [1, 2, 4]
    return False


def get_generating_partitions(quiver: Quiver) -> List[List[int]]:
    """Recovers the partitions rho that generate the tails."""
    center = find_center_node(quiver)
    if center is None:
        return []

    center_rank = quiver.graph.nodes[center]["data"].rank
    partitions = []

    # Traverse each leg
    g_temp = quiver.graph.copy()
    g_temp.remove_node(center)

    # Get neighbors of center in original graph
    neighbors = list(quiver.graph.neighbors(center))
    visited_in_legs = set()

    for start_node in neighbors:
        if start_node in visited_in_legs:
            continue

        # Find the component (leg) containing start_node
        leg_nodes = []
        queue = [start_node]
        visited = {start_node}

        while queue:
            curr = queue.pop(0)
            leg_nodes.append(curr)
            for nbr in g_temp.neighbors(curr):
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append(nbr)

        visited_in_legs.update(leg_nodes)

        # Reconstruct path: start_node -> ... -> leaf
        path = [start_node]
        curr = start_node

        while True:
            nbrs = list(g_temp.neighbors(curr))
            next_nodes = [n for n in nbrs if n not in path]
            if not next_nodes:
                break
            curr = next_nodes[0]
            path.append(curr)

        # Collect ranks
        ranks = [quiver.graph.nodes[n]["data"].rank for n in path]

        # Compute partition
        rho = []
        prev_r = center_rank
        for r in ranks:
            rho.append(prev_r - r)
            prev_r = r
        rho.append(prev_r)

        rho = [x for x in rho if x > 0]
        partitions.append(rho)

    return partitions
