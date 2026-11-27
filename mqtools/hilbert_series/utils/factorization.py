"""Cut-vertex factorization and graph decomposition algorithms.

Identifies articulation points in gauge graphs to factorize high-rank Hilbert
series computations into independent lower-rank subquiver evaluations.
"""

from typing import Any

import networkx as nx

from mqtools.quiver import Quiver


def find_cut_vertices(quiver: Quiver) -> set[int]:
    """Find all cut vertices (articulation points) in the gauge graph.

    Only considers gauge nodes, as flavor nodes are essentially boundary
    conditions.

    Args:
        quiver (Quiver): The quiver graph to inspect.

    Returns:
        set[int]: Set of gauge node indices that act as articulation points.
    """
    from mqtools.physics import _get_quiver_hyperedges

    # Create an induced subgraph of only gauge nodes
    gauge_nodes = [
        n
        for n, d in quiver.graph.nodes(data=True)
        if not getattr(d.get("data"), "is_flavor", False)
    ]
    g_gauge = quiver.graph.subgraph(gauge_nodes).copy()
    gauge_set = set(gauge_nodes)
    for he in _get_quiver_hyperedges(quiver):
        he_g = [u for u in he["nodes"] if u in gauge_set]
        for i_a in range(len(he_g)):
            for i_b in range(i_a + 1, len(he_g)):
                g_gauge.add_edge(he_g[i_a], he_g[i_b])

    # Using networkx to find articulation points
    cut_vertices = set(nx.articulation_points(g_gauge))
    return cut_vertices


def decompose_branches(quiver: Quiver, cut_vertex: int) -> list[set[int]]:
    """Remove the cut vertex and find components of the remaining graph.

    Returns a list of sets, where each set contains the nodes of a branch
    (tail) including flavor nodes attached to the branch gauge nodes, plus
    `cut_vertex`.

    Args:
        quiver (Quiver): The parent quiver graph.
        cut_vertex (int): Articulation gauge node index.

    Returns:
        list[set[int]]: Node index sets for each branch sharing `cut_vertex`.
    """
    from mqtools.physics import _get_quiver_hyperedges

    gauge_nodes = [
        n
        for n, d in quiver.graph.nodes(data=True)
        if not getattr(d.get("data"), "is_flavor", False)
    ]
    g_gauge = quiver.graph.subgraph(gauge_nodes).copy()
    gauge_set = set(gauge_nodes)
    hyperedges = _get_quiver_hyperedges(quiver)
    for he in hyperedges:
        he_g = [u for u in he["nodes"] if u in gauge_set]
        for i_a in range(len(he_g)):
            for i_b in range(i_a + 1, len(he_g)):
                g_gauge.add_edge(he_g[i_a], he_g[i_b])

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
        for he in hyperedges:
            he_g = [u for u in he["nodes"] if u in gauge_set]
            if any(u in comp for u in he_g) and all(
                u in comp or u == cut_vertex for u in he_g
            ):
                for u_all in he["nodes"]:
                    branch.add(u_all)
        branch.add(cut_vertex)
        branches.append(branch)

    return branches


def _make_branch_subgraph(
    quiver: Quiver,
    branch_nodes: set[int] | list[int],
    cut_nodes: set[int] | None = None,
) -> nx.Graph:
    """Build a branch subgraph keeping only hyperedges internal to the branch.

    Args:
        quiver (Quiver): The parent quiver graph.
        branch_nodes (set[int] | list[int]): Nodes belonging to the branch
            (including the shared cut-vertex or cut-cycle).
        cut_nodes (set[int] | None, optional): Explicit shared articulation
            vertices to exclude cut-localized hyperedges and anchor during
            branch isomorphism. Defaults to `None`.

    Returns:
        nx.Graph: Copy of the induced subgraph with `graph["hyperedges"]`
        restricted to hyperedges whose nodes all lie in `branch_nodes` and have
        at least one non-cut gauge leg.
    """
    from mqtools.physics import _get_quiver_hyperedges

    b_set = set(branch_nodes)
    sg = quiver.graph.subgraph(branch_nodes).copy()
    eff_cut_nodes = (
        (set(cut_nodes) & b_set)
        if cut_nodes is not None
        else {
            u
            for u in b_set
            if quiver.graph.nodes[u].get("_is_cut_vertex", False)
        }
    )
    for u in eff_cut_nodes:
        sg.nodes[u]["_is_cut_vertex"] = True
        sg.nodes[u]["_shared_cv_id"] = u
    filtered_he = []
    for he in _get_quiver_hyperedges(quiver):
        nodes_he = he.get("nodes", ())
        if not all(u_a in b_set for u_a in nodes_he):
            continue
        if eff_cut_nodes and all(
            u_a in eff_cut_nodes
            or getattr(quiver.graph.nodes[u_a].get("data"), "is_flavor", False)
            for u_a in nodes_he
        ):
            continue
        filtered_he.append(he)
    sg.graph["hyperedges"] = filtered_he
    return sg


def group_isomorphic_branches(
    quiver: Quiver,
    branches: list[set[int]],
    cut_vertex: int | None = None,
) -> list[tuple[set[int], list[dict[int, int]]]]:
    """Group branches that are structurally identical (isomorphic).

    Returns a list of tuples `(branch_nodes, list_of_mappings)`. Each
    mapping in `list_of_mappings` maps a node in the isomorphic branch to
    the corresponding node in the representative branch.

    Args:
        quiver (Quiver): The parent quiver graph.
        branches (list[set[int]]): Branch node sets returned by
            `decompose_branches`.
        cut_vertex (int | None, optional): Shared cut-vertex anchoring all
            branches. When omitted, shared vertices are inferred from the
            intersection of `branches` (when `len(branches) >= 2`) and any
            `_is_cut_vertex` node attributes. Defaults to `None`.

    Returns:
        list[tuple[set[int], list[dict[int, int]]]]: List of
        `(rep_branch, mappings)` pairs for each isomorphism class.
    """
    from mqtools.analysis import _to_directed_charge_graph

    inferred_cvs: set[int] = (
        {int(cut_vertex)}
        if cut_vertex is not None
        else (
            set.intersection(*(set(b) for b in branches))
            if len(branches) >= 2
            else set()
        )
    )
    shared_cvs = inferred_cvs | {
        u
        for u in quiver.graph.nodes
        if quiver.graph.nodes[u].get("_is_cut_vertex", False)
    }

    # Create charge-oriented directed subgraphs for each branch
    branch_subgraphs = [
        _to_directed_charge_graph(
            _make_branch_subgraph(quiver, b, cut_nodes=shared_cvs)
        )
        for b in branches
    ]

    # We define a node matching function that checks rank, algebra, and flavor
    # status, and _num_fluxes if present
    def node_match(n1: dict[str, Any], n2: dict[str, Any]) -> bool:
        """Compare two NetworkX node attribute dicts for branch isomorphism.

        Args:
            n1 (dict[str, Any]): First node attribute dictionary.
            n2 (dict[str, Any]): Second node attribute dictionary.

        Returns:
            bool: True if both nodes share identical rank, algebra, and flags.
        """
        d1 = n1.get("data")
        d2 = n2.get("data")
        if d1 is None or d2 is None:
            return (
                d1 is None
                and d2 is None
                and n1.get("hyperedge_spec") == n2.get("hyperedge_spec")
            )
        match_base = (
            d1.rank == d2.rank
            and getattr(d1, "N", d1.rank) == getattr(d2, "N", d2.rank)
            and getattr(d1, "algebra", "U") == getattr(d2, "algebra", "U")
            and getattr(d1, "global_form", None)
            == getattr(d2, "global_form", None)
            and getattr(d1, "is_flavor", False)
            == getattr(d2, "is_flavor", False)
            and n1.get("_is_gauge_fixed", False)
            == n2.get("_is_gauge_fixed", False)
            and n1.get("_is_cut_vertex", False)
            == n2.get("_is_cut_vertex", False)
            and n1.get("_shared_cv_id") == n2.get("_shared_cv_id")
            and n1.get("_is_refined", True) == n2.get("_is_refined", True)
            and n1.get("_is_half_shifted", False)
            == n2.get("_is_half_shifted", False)
            and n1.get("_is_cc_twisted", False)
            == n2.get("_is_cc_twisted", False)
            and n1.get("_flavor_ref_parity", 0)
            == n2.get("_flavor_ref_parity", 0)
            and n1.get("_ortho_parity") == n2.get("_ortho_parity")
            and n1.get("_ortho_nbr_parity") == n2.get("_ortho_nbr_parity")
        )

        nf1 = n1.get("_num_fluxes")
        nf2 = n2.get("_num_fluxes")
        if nf1 is not None and nf2 is not None:
            return match_base and nf1 == nf2
        return match_base

    def edge_match(e1: dict[str, Any], e2: dict[str, Any]) -> bool:
        """Compare two NetworkX edge attribute dicts for weight equality.

        Args:
            e1 (dict[str, Any]): First edge attribute dictionary.
            e2 (dict[str, Any]): Second edge attribute dictionary.

        Returns:
            bool: True if both edges have identical multiplicity weights.
        """
        return e1.get("weight", 1) == e2.get("weight", 1)

    equivalence_classes = []

    for i, b_sg in enumerate(branch_subgraphs):
        matched = False
        for eq_class in equivalence_classes:
            rep_sg = branch_subgraphs[eq_class["rep_index"]]
            matcher = nx.algorithms.isomorphism.DiGraphMatcher(
                b_sg, rep_sg, node_match=node_match, edge_match=edge_match
            )
            if matcher.is_isomorphic():
                eq_class["branches"].append(branches[i])
                eq_class["mappings"].append(
                    {
                        k: v
                        for k, v in matcher.mapping.items()
                        if not isinstance(k, tuple)
                    }
                )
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
