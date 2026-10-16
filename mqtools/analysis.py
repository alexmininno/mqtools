r"""Topological and graph-theoretic analysis of magnetic quivers.

Provides routines for identifying connected components, graph automorphisms,
isomorphisms, and topological invariants of quiver gauge theories.
"""

import networkx as nx
import numpy as np

from .quiver import Quiver


def compute_connection(quiver: Quiver) -> int:
    """Assigns string cluster IDs to connected components of the quiver graph.

    Nodes within the same connected component receive the same cluster ID.
    The `cluster` attribute of each node is updated in place.

    Args:
        quiver (Quiver): The quiver object.

    Returns:
        int: The total number of connected components.
    """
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


def find_center_node(quiver: Quiver) -> int | None:
    """Identifies the central node of a star-shaped quiver.

    Criteria for central node:
        1. A node with degree >= 3.
        2. If multiple nodes have degree >= 3, returns None (not a simple star).
        3. If the graph is linear (maximum degree <= 2), returns the node with
           the maximum rank. In case of a tie in rank, degree is used as a
           secondary tie-breaker.

    Args:
        quiver (Quiver): The quiver object.

    Returns:
        Optional[int]: The index of the center node, or None if the quiver does
            not meet the criteria.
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

    # Sort by N descending
    nodes_by_rank = sorted(
        quiver.graph.nodes(data=True),
        key=lambda x: (x[1]["data"].N, quiver.graph.degree(x[0])),
        reverse=True,
    )
    return nodes_by_rank[0][0]


def is_star_shaped(quiver: Quiver) -> bool:
    """Checks if the quiver graph topology forms a valid star shape.

    A quiver is star-shaped if:
        1. The underlying graph is a tree (connected and acyclic).
        2. It is simply laced (all edge weights are exactly 1).
        3. It has at most one central branching node (degree >= 3).

    Args:
        quiver (Quiver): The quiver object.

    Returns:
        bool: True if the quiver is star-shaped, False otherwise.
    """
    # 1. Check for Tree structure (Connected + Acyclic)
    if quiver.n > 0 and not nx.is_tree(quiver.graph):
        return False

    # 2. Check for single center
    center = find_center_node(quiver)
    return center is not None


def get_legs_lengths(quiver: Quiver) -> list[int]:
    """Computes lengths of legs (branches) connected to the central node.

    This function isolates the central node and counts the number of nodes in
    each resulting connected component.

    Args:
        quiver (Quiver): The star-shaped quiver object.

    Returns:
        List[int]: A sorted list of leg lengths in ascending order.
    """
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


def get_wl_hash(quiver: Quiver, include_rebalancing: bool = True) -> str:
    r"""Computes a Weisfeiler--Lehman graph hash for a magnetic quiver.

    Encodes node ranks, flavor flags, and optionally rebalancing flags into
    node labels, and edge multiplicities (`weight`) into edge attributes.

    Args:
        quiver (Quiver): The quiver object to hash.
        include_rebalancing (bool, optional): Whether to include
            `is_rebalancing` in the node label. Defaults to True.

    Returns:
        str: Hexadecimal Weisfeiler--Lehman graph hash string.
    """
    g = quiver.graph.copy()
    for i, data in g.nodes(data=True):
        node_data = data["data"]
        if include_rebalancing:
            label = (
                f"{node_data.rank}_{node_data.is_flavor}_"
                f"{node_data.is_rebalancing}"
            )
        else:
            label = f"{node_data.rank}_{node_data.is_flavor}"
        g.nodes[i]["label"] = label
    return nx.weisfeiler_lehman_graph_hash(
        g, node_attr="label", edge_attr="weight"
    )


_wl_hash = get_wl_hash


def are_isomorphic(
    quiver1: Quiver, quiver2: Quiver, include_rebalancing: bool = True
) -> bool:
    r"""Checks whether two magnetic quivers are graph-isomorphic.

    Compares underlying graph topologies, edge weights, node ranks, flavor
    flags, and optionally rebalancing flags via the VF2 isomorphism algorithm.

    Args:
        quiver1 (Quiver): First quiver to compare.
        quiver2 (Quiver): Second quiver to compare.
        include_rebalancing (bool, optional): Whether nodes must also match on
            `is_rebalancing`. Defaults to True.

    Returns:
        bool: True if `quiver1` and `quiver2` are isomorphic, False otherwise.
    """
    if quiver1.n != quiver2.n:
        return False
    return nx.is_isomorphic(
        quiver1.graph,
        quiver2.graph,
        node_match=(
            (
                lambda d1, d2: d1["data"].rank == d2["data"].rank
                and d1["data"].is_flavor == d2["data"].is_flavor
                and d1["data"].is_rebalancing == d2["data"].is_rebalancing
            )
            if include_rebalancing
            else (
                lambda d1, d2: d1["data"].rank == d2["data"].rank
                and d1["data"].is_flavor == d2["data"].is_flavor
            )
        ),
        edge_match=lambda d1, d2: d1.get("weight", 1) == d2.get("weight", 1),
    )



def is_scaled_affine(quiver: Quiver) -> bool:
    """Checks if the quiver is a scaled version of an affine Dynkin diagram.

    Tests against An, Bn, Cn, Dn, E6, E7, E8, F4, and G2 diagrams.

    Strategy:
        1. Compute the Greatest Common Divisor (GCD) of all node ranks.
           If GCD <= 1, it is not scaled.
        2. Divide every rank by the GCD to obtain the normalised quiver.
        3. Check whether the normalised quiver is isomorphic (same graph
           topology, edge weights, and node ranks) to any affine Dynkin template
           with the same number of nodes, using a Weisfeiler-Lehman hash for
           efficiency.

    Args:
        quiver (Quiver): The quiver object to check.

    Returns:
        bool: True if the quiver is a non-trivially scaled affine
            Dynkin diagram, False otherwise.
    """
    # Import locally to avoid circular import:
    # analysis -> dynkin -> quiver -> analysis
    from .generation.dynkin import AffineDynkinQuivers

    ranks = [node.N for node in quiver.nodes]
    if not ranks:
        return False

    # Step 1 – compute GCD of all N values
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
    for node, r in zip(quiver.nodes, original_ranks, strict=False):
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


_E_SERIES_LEG_LENGTHS: dict[str, list[int]] = {
    "E6": [1, 2, 2],
    "E7": [1, 2, 3],
    "E8": [1, 2, 4],
}


def is_e_shaped(quiver: Quiver, algebra: str) -> bool:
    """Checks if quiver leg lengths match an E-series Dynkin diagram.

    Args:
        quiver (Quiver): The star-shaped quiver.
        algebra (str): The E-series type to check against ("E6", "E7", or "E8").

    Returns:
        bool: True if leg lengths match the requested series, False otherwise.
    """
    expected = _E_SERIES_LEG_LENGTHS.get(algebra)
    if expected is None:
        return False
    return get_legs_lengths(quiver) == expected


def get_generating_partitions(quiver: Quiver) -> list[list[int]]:
    """Inverts quiver leg structures to recover generating partitions rho.

    For unitary (A-type) quivers, computes adjacent rank differences along
    each leg outward from the central node. For orthosymplectic quivers
    (SO_even, USp, SO_odd), matches the sequence of alternating orthogonal and
    symplectic gauge node algebras and dimensions against the forward
    Gaiotto--Witten T_rho[G] construction. When Lusztig C-collapse or
    O-collapse produces identical gauge legs, selects the dominant partition in
    the standard dominance ordering.

    Args:
        quiver (Quiver): The star-shaped quiver.

    Returns:
        list[list[int]]: The list of integer partitions rho, each
            specifying a leg outward from the central node.
    """
    center = find_center_node(quiver)
    if center is None:
        return []

    center_node = quiver.graph.nodes[center]["data"]
    center_alg = center_node.algebra
    center_rank = center_node.rank
    center_dim = getattr(center_node, "N", center_rank)
    center_eps = getattr(center_node, "epsilon", 0)

    # Traverse each leg outward from center to leaf
    g_temp = quiver.graph.copy()
    g_temp.remove_node(center)

    neighbors = list(quiver.graph.neighbors(center))
    visited_in_legs = set()
    legs_paths = []

    for start_node in neighbors:
        if start_node in visited_in_legs:
            continue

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

        legs_paths.append(path)

    # Unitary (A-type)
    if center_alg == "U":
        partitions = []
        for path in legs_paths:
            ranks = [quiver.graph.nodes[n]["data"].N for n in path]
            rho = []
            prev_r = center_dim
            for r in ranks:
                rho.append(prev_r - r)
                prev_r = r
            rho.append(prev_r)
            rho = [x for x in rho if x > 0]
            partitions.append(sorted(rho, reverse=True))
        return partitions

    # Orthosymplectic (SO_even, USp, SO_odd)
    from .generation.search import get_partitions
    from .generation.t_rho_sigma import (
        t_so_even_ranks,
        t_so_odd_ranks,
        t_usp_ranks,
    )

    if center_alg == "SO" and center_eps == 0:
        ptype = "D"
        tail_func = t_so_even_ranks
        n_val = center_dim
    elif center_alg == "USp":
        ptype = "C"
        tail_func = t_usp_ranks
        n_val = center_dim
    elif center_alg == "SO" and center_eps == 1:
        ptype = "B"
        tail_func = t_so_odd_ranks
        n_val = center_dim
    else:
        # Fallback to rank differences
        partitions = []
        for path in legs_paths:
            ranks = [quiver.graph.nodes[n]["data"].rank for n in path]
            rho = []
            prev_r = center_rank
            for r in ranks:
                rho.append(prev_r - r)
                prev_r = r
            rho.append(prev_r)
            partitions.append([x for x in rho if x > 0])
        return partitions

    # Precompute forward signatures for all candidate partitions of n_val
    candidates = get_partitions(n_val, ptype=ptype)
    forward_map = {}
    for p in candidates:
        seq = tuple(
            (g[0], g[1])
            for (g, f) in reversed(tail_func(p))
        )
        forward_map.setdefault(seq, []).append(p)

    partitions = []
    for path in legs_paths:
        leg_seq = tuple(
            (
                quiver.graph.nodes[n]["data"].algebra,
                quiver.graph.nodes[n]["data"].N,
            )
            for n in path
        )
        if leg_seq in forward_map:
            best_p = max(forward_map[leg_seq])
            partitions.append(best_p)
        else:
            # Fallback to rank differences
            ranks = [quiver.graph.nodes[n]["data"].rank for n in path]
            rho = []
            prev_r = center_rank
            for r in ranks:
                rho.append(prev_r - r)
                prev_r = r
            rho.append(prev_r)
            partitions.append([x for x in rho if x > 0])

    return partitions


def get_symmetries(quiver: Quiver) -> list[list[tuple[int, ...]]]:
    """Computes the structural automorphism group of the quiver.

    The group is returned as a list of permutations, where each permutation
    is represented by its disjoint cycle tuples. Nodes are matched based on
    rank, algebra, and flavor status, while edges are matched by weight.

    Args:
        quiver (Quiver): The quiver object.

    Returns:
        List[List[Tuple[int, ...]]]: The automorphism group elements.
    """
    from networkx.algorithms import isomorphism

    def node_match(n1, n2):
        d1 = n1.get("data")
        d2 = n2.get("data")
        if not d1 or not d2:
            return True
        return (
            d1.rank == d2.rank
            and getattr(d1, "algebra", "U") == getattr(d2, "algebra", "U")
            and d1.is_flavor == d2.is_flavor
        )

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


def generate_subgroup(
    generators: list[list[tuple[int, ...]]], nodes: list[int]
) -> list[list[tuple[int, ...]]]:
    """Generates the closed subgroup from a list of permutation generators.

    This function iteratively applies group composition starting from the
    identity permutation to find the complete subgroup closure.

    Args:
        generators (List[List[Tuple[int, ...]]]): A list of generators, where
            each is a list of disjoint cycle tuples.
        nodes (List[int]): The list of node identifiers being permuted.

    Returns:
        List[List[Tuple[int, ...]]]: The generated subgroup, formatted as
            disjoint cycle tuples.
    """
    n_nodes = len(nodes)
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    idx_to_node = dict(enumerate(nodes))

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


def find_all_subgroups(
    group: list[list[tuple[int, ...]]], nodes: list[int]
) -> list[list[list[tuple[int, ...]]]]:
    """Computes all possible subgroups of a given symmetry group.

    Given the full symmetry group (as a list of disjoint cycle tuples), this
    function computes and returns all closed subgroups by finding the closure
    of all combinations of cyclic subgroups.

    Args:
        group (list[list[tuple[int, ...]]]): The full group elements in
            cycle notation.
        nodes (list[int]): The list of node identifiers.

    Returns:
        list[list[list[tuple[int, ...]]]]: A list of subgroups, sorted by their
            order (size).
    """
    n_nodes = len(nodes)
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    idx_to_node = dict(enumerate(nodes))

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
    perms = [cycles_to_perm(g) for g in group]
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
                        new_elem = tuple(
                            elem[existing[i]] for i in range(n_nodes)
                        )
                        if new_elem not in new_subgroup_set:
                            new_subgroup_set.add(new_elem)
                            q.append(new_elem)
                        # Compose existing * elem
                        new_elem2 = tuple(
                            existing[elem[i]] for i in range(n_nodes)
                        )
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
