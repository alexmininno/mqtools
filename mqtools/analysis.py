from typing import List, Union, Optional, Tuple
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


def _wl_hash(quiver: Quiver) -> str:
    """Compute a Weisfeiler-Lehman graph hash using node ranks and edge weights."""
    g = quiver.graph.copy()
    for i, data in g.nodes(data=True):
        g.nodes[i]["rank_label"] = str(data["data"].rank)
    return nx.weisfeiler_lehman_graph_hash(g, node_attr="rank_label", edge_attr="weight")


def is_scaled_affine(quiver: Quiver) -> bool:
    """
    Checks if the quiver is a non-trivially scaled version of *any* affine
    Dynkin diagram (An, Bn, Cn, Dn, E6, E7, E8, F4, G2).

    Strategy:
    1. Compute GCD of all node ranks. If GCD <= 1, it is not scaled.
    2. Divide every rank by the GCD to obtain the normalised quiver.
    3. Check whether the normalised quiver is isomorphic (same graph topology,
       edge weights, and node ranks) to any affine Dynkin template with the
       same number of nodes, using a Weisfeiler-Lehman hash for efficiency.
    """
    # Import locally to avoid circular import: analysis -> dynkin -> quiver -> analysis
    from .generation.dynkin import AffineDynkinQuivers

    ranks = [node.rank for node in quiver.nodes]
    if not ranks:
        return False

    # Step 1 – compute GCD of all ranks
    common_factor = int(ranks[0])
    for r in ranks[1:]:
        common_factor = int(np.gcd(common_factor, int(r)))

    if common_factor <= 1:
        return False

    # Step 2 – build the rank-normalised quiver for hashing
    # We temporarily mutate ranks, hash, then restore.
    original_ranks = [node.rank for node in quiver.nodes]
    for node in quiver.nodes:
        node.rank = node.rank // common_factor
    normalised_hash = _wl_hash(quiver)
    # Restore
    for node, r in zip(quiver.nodes, original_ranks):
        node.rank = r

    # Step 3 – compare against every affine Dynkin template with the same
    # number of nodes.  rank_limit = n_nodes is sufficient because the
    # largest template rank equals the node count for simply-laced types.
    n_nodes = quiver.n
    rank_limit = max(n_nodes, 8)  # ensure E6/E7/E8 are always included
    for _, template in AffineDynkinQuivers.get_templates(rank_limit=rank_limit):
        if template.n != n_nodes:
            continue
        if _wl_hash(template) == normalised_hash:
            return True

    return False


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


def get_symmetries(quiver: Quiver) -> List[List[Tuple[int, ...]]]:
    """
    Returns the graph automorphism group of the quiver as a list of permutations.
    Each permutation is represented by its disjoint cycle tuples.
    """
    from networkx.algorithms import isomorphism

    def node_match(n1, n2):
        d1 = n1.get("data")
        d2 = n2.get("data")
        if not d1 or not d2:
            return True
        return (d1.rank == d2.rank and 
                getattr(d1, "algebra", "U") == getattr(d2, "algebra", "U") and 
                d1.is_flavor == d2.is_flavor)

    def edge_match(e1, e2):
        return e1.get("weight", 1) == e2.get("weight", 1)

    matcher = isomorphism.GraphMatcher(
        quiver.graph, quiver.graph, node_match=node_match, edge_match=edge_match
    )
    
    group_cycles = []
    nodes = list(quiver.graph.nodes())
    for mapping in matcher.isomorphisms_iter():
        visited = set()
        cycles = []
        for n in nodes:
            if n not in visited:
                curr = n
                cycle = []
                while curr not in visited:
                    visited.add(curr)
                    cycle.append(curr)
                    curr = mapping[curr]
                if len(cycle) > 1:
                    cycles.append(tuple(cycle))
        group_cycles.append(cycles)
        
    return group_cycles


def generate_subgroup(generators: List[List[Tuple[int, ...]]], nodes: List[int]) -> List[List[Tuple[int, ...]]]:
    """
    Generates the closed subgroup from a list of generators.
    Each generator is a list of disjoint cycle tuples.
    `nodes` is the list of node identifiers that are permuted.
    """
    n_nodes = len(nodes)
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    idx_to_node = {i: n for i, n in enumerate(nodes)}
    
    def cycles_to_perm(cycles):
        perm = list(range(n_nodes))
        for cycle in cycles:
            for i in range(len(cycle)):
                curr_idx = node_to_idx[cycle[i]]
                next_idx = node_to_idx[cycle[(i + 1) % len(cycle)]]
                perm[curr_idx] = next_idx
        return tuple(perm)
        
    def perm_to_cycles(perm):
        visited = set()
        cycles = []
        for i in range(n_nodes):
            if i not in visited:
                curr = i
                cycle = []
                while curr not in visited:
                    visited.add(curr)
                    cycle.append(idx_to_node[curr])
                    curr = perm[curr]
                if len(cycle) > 1:
                    cycles.append(tuple(cycle))
        return cycles
        
    gen_perms = [cycles_to_perm(g) for g in generators]
    
    id_perm = tuple(range(n_nodes))
    subgroup_perms = {id_perm}
    queue = [id_perm]
    
    while queue:
        curr = queue.pop(0)
        for g in gen_perms:
            # Composition: next_state[i] = g[curr[i]]
            next_state = tuple(g[curr[i]] for i in range(n_nodes))
            if next_state not in subgroup_perms:
                subgroup_perms.add(next_state)
                queue.append(next_state)
                
    return [perm_to_cycles(p) for p in subgroup_perms]


def find_all_subgroups(group_cycles: List[List[Tuple[int, ...]]], nodes: List[int]) -> List[List[List[Tuple[int, ...]]]]:
    """
    Given the full symmetry group (as a list of disjoint cycle tuples), computes
    and returns all possible subgroups. Each subgroup is returned as a list of its permutations.
    """
    n_nodes = len(nodes)
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    idx_to_node = {i: n for i, n in enumerate(nodes)}
    
    def cycles_to_perm(cycles):
        perm = list(range(n_nodes))
        for cycle in cycles:
            for i in range(len(cycle)):
                curr_idx = node_to_idx[cycle[i]]
                next_idx = node_to_idx[cycle[(i + 1) % len(cycle)]]
                perm[curr_idx] = next_idx
        return tuple(perm)
        
    def perm_to_cycles(perm):
        visited = set()
        cycles = []
        for i in range(n_nodes):
            if i not in visited:
                curr = i
                cycle = []
                while curr not in visited:
                    visited.add(curr)
                    cycle.append(idx_to_node[curr])
                    curr = perm[curr]
                if len(cycle) > 1:
                    cycles.append(tuple(cycle))
        return cycles

    # Convert all group elements to permutations
    perms = [cycles_to_perm(g) for g in group_cycles]
    id_perm = tuple(range(n_nodes))
    
    # Precompute cyclic subgroups for every element
    cyclic_subgroups = []
    for p in perms:
        curr = p
        subgroup = {id_perm}
        while curr != id_perm:
            subgroup.add(curr)
            curr = tuple(p[curr[i]] for i in range(n_nodes))
        cyclic_subgroups.append(frozenset(subgroup))
        
    # Start with cyclic subgroups
    all_subgroups = set(cyclic_subgroups)
    queue = list(all_subgroups)
    
    # Iteratively join subgroups to find all closures
    while queue:
        curr_subgroup = queue.pop(0)
        for cyc in cyclic_subgroups:
            # We want to find the closure of curr_subgroup U cyc
            if not cyc.issubset(curr_subgroup):
                new_subgroup_set = set(curr_subgroup)
                q = list(cyc)
                while q:
                    elem = q.pop(0)
                    for existing in list(new_subgroup_set):
                        # Compose elem * existing
                        new_elem = tuple(elem[existing[i]] for i in range(n_nodes))
                        if new_elem not in new_subgroup_set:
                            new_subgroup_set.add(new_elem)
                            q.append(new_elem)
                        # Compose existing * elem
                        new_elem2 = tuple(existing[elem[i]] for i in range(n_nodes))
                        if new_elem2 not in new_subgroup_set:
                            new_subgroup_set.add(new_elem2)
                            q.append(new_elem2)
                
                new_fs = frozenset(new_subgroup_set)
                if new_fs not in all_subgroups:
                    all_subgroups.add(new_fs)
                    queue.append(new_fs)

    # Convert back to cycle notation and sort by order
    result = [[perm_to_cycles(p) for p in sg] for sg in all_subgroups]
    return sorted(result, key=len)
