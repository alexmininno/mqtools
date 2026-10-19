r"""Cut-vertex factorization and graph decomposition algorithms.

Identifies articulation points in gauge graphs to factorize high-rank Hilbert
series computations into independent lower-rank subquiver evaluations.
"""

import networkx as nx

from mqtools.quiver import Quiver


def find_cut_vertices(quiver: Quiver) -> set[int]:
    """Find all cut vertices (articulation points) in the gauge graph.

    Only considers gauge nodes, as flavor nodes are essentially boundary
    conditions.
    """
    # Create an induced subgraph of only gauge nodes
    gauge_nodes = [
        n
        for n, d in quiver.graph.nodes(data=True)
        if not getattr(d.get("data"), "is_flavor", False)
    ]
    g_gauge = quiver.graph.subgraph(gauge_nodes)

    # Using networkx to find articulation points
    cut_vertices = set(nx.articulation_points(g_gauge))
    return cut_vertices


def decompose_branches(quiver: Quiver, cut_vertex: int) -> list[set[int]]:
    """Removes the cut vertex and finds components of remaining graph.

    Returns a list of sets, where each set contains the nodes of a branch (tail)
    including flavor nodes attached to the branch gauge nodes, PLUS the
    cut_vertex.
    """
    gauge_nodes = [
        n
        for n, d in quiver.graph.nodes(data=True)
        if not getattr(d.get("data"), "is_flavor", False)
    ]
    g_gauge = quiver.graph.subgraph(gauge_nodes).copy()

    g_gauge.remove_node(cut_vertex)

    branches = []
    for comp in nx.connected_components(g_gauge):
        branch = set(comp)
        for u_g in comp:
            for nb in quiver.graph.neighbors(u_g):
                if getattr(
                    quiver.graph.nodes[nb].get("data"), "is_flavor", False
                ):
                    branch.add(nb)
        branch.add(cut_vertex)
        branches.append(branch)

    return branches


def group_isomorphic_branches(
    quiver: Quiver, branches: list[set[int]]
) -> list[tuple[set[int], list[dict[int, int]]]]:
    """Groups branches that are structurally identical (isomorphic).

    Returns a list of tuples: (branch_nodes, list_of_mappings).
    Each mapping in list_of_mappings maps a node in the isomorphic branch
    to the corresponding node in the representative branch.
    """
    # Create subgraphs for each branch
    branch_subgraphs = [quiver.graph.subgraph(b) for b in branches]

    # We define a node matching function that checks rank, algebra, and flavor
    # status, and _num_fluxes if present
    def node_match(n1, n2):
        d1 = n1.get("data")
        d2 = n2.get("data")
        if not d1 or not d2:
            return True
        match_base = (
            d1.rank == d2.rank
            and getattr(d1, "N", d1.rank) == getattr(d2, "N", d2.rank)
            and getattr(d1, "algebra", "U") == getattr(d2, "algebra", "U")
            and getattr(d1, "is_flavor", False)
            == getattr(d2, "is_flavor", False)
            and n1.get("_is_gauge_fixed", False)
            == n2.get("_is_gauge_fixed", False)
            and n1.get("_is_cut_vertex", False)
            == n2.get("_is_cut_vertex", False)
            and n1.get("_is_refined", True) == n2.get("_is_refined", True)
        )

        nf1 = n1.get("_num_fluxes")
        nf2 = n2.get("_num_fluxes")
        if nf1 is not None and nf2 is not None:
            return match_base and nf1 == nf2
        return match_base

    def edge_match(e1, e2):
        return e1.get("weight", 1) == e2.get("weight", 1)

    equivalence_classes = []

    for i, b_sg in enumerate(branch_subgraphs):
        matched = False
        for eq_class in equivalence_classes:
            rep_sg = branch_subgraphs[eq_class["rep_index"]]
            matcher = nx.algorithms.isomorphism.GraphMatcher(
                b_sg, rep_sg, node_match=node_match, edge_match=edge_match
            )
            if matcher.is_isomorphic():
                eq_class["branches"].append(branches[i])
                eq_class["mappings"].append(matcher.mapping)
                matched = True
                break

        if not matched:
            equivalence_classes.append(
                {
                    "rep_index": i,
                    "branches": [branches[i]],
                    "mappings": [{n: n for n in branches[i]}],
                }
            )

    # Format the output as (representative_branch, list_of_mappings)
    grouped = []
    for eq_class in equivalence_classes:
        rep_branch = eq_class["branches"][0]
        mappings = eq_class["mappings"]
        grouped.append((rep_branch, mappings))

    return grouped


def get_best_cut_vertex(quiver: Quiver) -> int | None:
    """Identify the optimal gauge node to factorize the quiver graph.

    Iterates through the gauge nodes to find the cut-vertex that maximizes
    the number of disconnected sub-quiver branches when removed.

    Args:
        quiver (Quiver): The Quiver object to analyze.

    Returns:
        int | None: Optimal cut-vertex node index, or None if no valid
        articulation point exists.
    """
    gauge_nodes = [
        n
        for n, d in quiver.graph.nodes(data=True)
        if not getattr(d.get("data"), "is_flavor", False)
    ]
    best_cv = None
    max_components = 0
    for u in gauge_nodes:
        branches = decompose_branches(quiver, u)
        if len(branches) > max_components:
            max_components = len(branches)
            best_cv = u
    return best_cv if max_components > 1 else None
