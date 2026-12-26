"""Cut-vertex factorization and graph decomposition algorithms.

Identifies articulation points in gauge graphs to factorize high-rank Hilbert
series computations into independent lower-rank subquiver evaluations.
"""

from collections.abc import Iterable
from typing import Any

import networkx as nx

from mqtools.core import CoreQuiver
from mqtools.quiver import Quiver


def _validate_quiver_instance(quiver: Any) -> None:
    """Validate that `quiver` is an `mqtools` `CoreQuiver` / `Quiver` instance.

    Args:
        quiver (Any): Candidate quiver object.

    Raises:
        TypeError: If `quiver` is not an instance of `CoreQuiver`.
    """
    if not isinstance(quiver, CoreQuiver):
        raise TypeError(
            f"Expected a Quiver instance, got {type(quiver).__name__}."
        )


def _find_cut_vertices_graph(quiver: Any) -> set[int]:
    """Find articulation gauge nodes on a quiver or subgraph namespace.

    Args:
        quiver (Any): Quiver or internal subgraph namespace with `.graph`.

    Returns:
        set[int]: Gauge node indices acting as articulation points.
    """
    from mqtools.physics import _get_quiver_hyperedges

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

    return set(nx.articulation_points(g_gauge))


def find_cut_vertices(quiver: Quiver) -> set[int]:
    """Find all cut vertices (articulation points) in the gauge graph.

    Only considers gauge nodes, as flavor nodes are essentially boundary
    conditions.

    Args:
        quiver (Quiver): The quiver graph to inspect.

    Returns:
        set[int]: Set of gauge node indices that act as articulation points.

    Raises:
        TypeError: If `quiver` is not a `Quiver` instance.
    """
    _validate_quiver_instance(quiver)
    return _find_cut_vertices_graph(quiver)


def _decompose_branches_graph(quiver: Any, cut_vertex: int) -> list[set[int]]:
    """Decompose `cut_vertex`'s connected gauge component into branches.

    Args:
        quiver (Any): Quiver or internal subgraph namespace with `.graph`.
        cut_vertex (int): Gauge node index to remove within its component.

    Returns:
        list[set[int]]: Node index sets for each branch sharing `cut_vertex`.

    Raises:
        TypeError: If `cut_vertex` is not an integer.
        ValueError: If `cut_vertex` is missing from `quiver` or is a flavor
            node.
    """
    from mqtools.physics import _get_quiver_hyperedges

    if isinstance(cut_vertex, bool) or not isinstance(cut_vertex, int):
        raise TypeError(
            f"cut_vertex must be an int, got {type(cut_vertex).__name__}."
        )
    if cut_vertex not in quiver.graph:
        raise ValueError(f"Node {cut_vertex} is not in the quiver.")

    gauge_nodes = [
        n
        for n, d in quiver.graph.nodes(data=True)
        if not getattr(d.get("data"), "is_flavor", False)
    ]
    gauge_set = set(gauge_nodes)
    if cut_vertex not in gauge_set:
        raise ValueError(
            f"Node {cut_vertex} is a flavor node; cut_vertex must be a gauge "
            "node."
        )

    g_gauge = quiver.graph.subgraph(gauge_nodes).copy()
    hyperedges = _get_quiver_hyperedges(quiver)
    for he in hyperedges:
        he_g = [u for u in he["nodes"] if u in gauge_set]
        for i_a in range(len(he_g)):
            for i_b in range(i_a + 1, len(he_g)):
                g_gauge.add_edge(he_g[i_a], he_g[i_b])

    comp_u = nx.node_connected_component(g_gauge, cut_vertex)
    g_comp = g_gauge.subgraph(comp_u).copy()
    g_comp.remove_node(cut_vertex)

    branches: list[set[int]] = []
    for comp in nx.connected_components(g_comp):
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


def decompose_branches(quiver: Quiver, cut_vertex: int) -> list[set[int]]:
    """Remove the cut vertex and find components of its gauge component.

    Returns a list of sets, where each set contains the nodes of a branch
    (tail) including flavor nodes attached to the branch gauge nodes, plus
    `cut_vertex`. Disconnected gauge components that do not contain
    `cut_vertex` are excluded.

    Args:
        quiver (Quiver): The parent quiver graph.
        cut_vertex (int): Articulation gauge node index.

    Returns:
        list[set[int]]: Node index sets for each branch sharing `cut_vertex`.

    Raises:
        TypeError: If `quiver` is not a `Quiver` instance or `cut_vertex` is
            not an `int`.
        ValueError: If `cut_vertex` is missing from `quiver` or is a flavor
            node.
    """
    _validate_quiver_instance(quiver)
    return _decompose_branches_graph(quiver, cut_vertex)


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


def _group_isomorphic_branches_graph(
    quiver: Any,
    branches: list[set[int]],
    cut_vertex: int | None = None,
) -> list[tuple[set[int], list[dict[int, int]]]]:
    """Group isomorphic branches on a quiver or internal subgraph namespace.

    Args:
        quiver (Any): Quiver or internal subgraph namespace with `.graph`.
        branches (list[set[int]]): Branch node sets.
        cut_vertex (int | None, optional): Optional shared cut-vertex anchor.

    Returns:
        list[tuple[set[int], list[dict[int, int]]]]: Equivalence classes of
        branches with node isomorphism mappings.

    Raises:
        TypeError: If `branches` or `cut_vertex` has an invalid type.
        ValueError: If `cut_vertex` or any branch node is missing from
            `quiver`.
    """
    from mqtools.analysis import _to_directed_charge_graph

    if isinstance(branches, (str, bytes)) or not isinstance(branches, Iterable):
        raise TypeError(
            "branches must be an iterable of node-index sets, "
            f"got {type(branches).__name__}."
        )
    norm_branches: list[set[int]] = []
    for b in branches:
        if isinstance(b, (str, bytes)) or not isinstance(b, Iterable):
            raise TypeError(
                "Each branch must be a collection of node indices, "
                f"got {type(b).__name__}."
            )
        b_set: set[int] = set()
        for u in b:
            if isinstance(u, bool) or not isinstance(u, int):
                raise TypeError(
                    f"Branch node index must be an int, got {type(u).__name__}."
                )
            if u not in quiver.graph:
                raise ValueError(
                    f"Branch references unknown node {u} not in the quiver."
                )
            b_set.add(u)
        norm_branches.append(b_set)

    if cut_vertex is not None:
        if isinstance(cut_vertex, bool) or not isinstance(cut_vertex, int):
            raise TypeError(
                f"cut_vertex must be an int, got {type(cut_vertex).__name__}."
            )
        if cut_vertex not in quiver.graph:
            raise ValueError(f"Node {cut_vertex} is not in the quiver.")

    inferred_cvs: set[int] = (
        {cut_vertex}
        if cut_vertex is not None
        else (
            set.intersection(*norm_branches)
            if len(norm_branches) >= 2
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
        for b in norm_branches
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
        gf_norm = {"O": "O+", "Pin": "Pin+"}
        gf1 = gf_norm.get(
            getattr(d1, "global_form", None), getattr(d1, "global_form", None)
        )
        gf2 = gf_norm.get(
            getattr(d2, "global_form", None), getattr(d2, "global_form", None)
        )
        match_base = (
            d1.rank == d2.rank
            and getattr(d1, "N", d1.rank) == getattr(d2, "N", d2.rank)
            and getattr(d1, "algebra", "U") == getattr(d2, "algebra", "U")
            and gf1 == gf2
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
            and n1.get("_flux_coset_residue", 0)
            == n2.get("_flux_coset_residue", 0)
            and n1.get("_flux_scale", 1) == n2.get("_flux_scale", 1)
            and n1.get("_baryonic_tag") == n2.get("_baryonic_tag")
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
        """Compare canonicalized `_to_directed_charge_graph` edge descriptors.

        Args:
            e1 (dict[str, Any]): First directed edge attribute dictionary.
            e2 (dict[str, Any]): Second directed edge attribute dictionary.

        Returns:
            bool: True if both edges carry identical canonicalized `"weight"`
            descriptors (`(mult, q_src, q_dst)` charge triples, self-loop
            representation tuples, or hyperedge slot tags).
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
                eq_class["branches"].append(norm_branches[i])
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
                    "branches": [norm_branches[i]],
                    "mappings": [{n: n for n in norm_branches[i]}],
                }
            )

    # Format the output as (representative_branch, list_of_mappings)
    grouped = []
    for eq_class in equivalence_classes:
        rep_branch = eq_class["branches"][0]
        mappings = eq_class["mappings"]
        grouped.append((rep_branch, mappings))

    return grouped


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

    Raises:
        TypeError: If `quiver` is not a `Quiver` instance, `branches` is not a
            collection of integer sets, or `cut_vertex` is not an `int`.
        ValueError: If `cut_vertex` or any branch node index is missing from
            `quiver`.
    """
    _validate_quiver_instance(quiver)
    return _group_isomorphic_branches_graph(
        quiver, branches, cut_vertex=cut_vertex
    )


def _get_best_cut_vertex_graph(quiver: Any) -> int | None:
    """Identify the optimal gauge articulation point on `quiver` or subgraph.

    Maximizes disconnected branch count first, breaking ties in favor of
    articulation points that expose `Bad` or collapsible Hall--Littlewood
    `T_rho[G]` tails, higher pivot rank when `T_rho[G]` tails are present,
    and finally the lowest node index.

    Args:
        quiver (Any): Quiver or internal subgraph namespace with `.graph`.

    Returns:
        int | None: Optimal articulation gauge node index, or `None`.
    """
    from ..branches.coulomb.hall_littlewood import _recognize_hl_tail

    cut_vertices = sorted(_find_cut_vertices_graph(quiver))
    if not cut_vertices:
        return None
    best_cv: int | None = None
    best_score: tuple[int, int, int, int, int] | None = None
    for u in cut_vertices:
        branches = _decompose_branches_graph(quiver, u)
        if len(branches) < 2:
            continue
        specs = [_recognize_hl_tail(quiver, b, u) for b in branches]
        num_bad_hl_tails = sum(
            1 for sp_b in specs if sp_b is not None and sp_b.is_bad
        )
        collapsed_hl_nodes = sum(
            len(sp_b.path_head_to_leaf)
            for sp_b in specs
            if sp_b is not None
            and (
                sp_b.is_bad
                or (
                    len(sp_b.path_head_to_leaf) >= 3
                    and sp_b.interior_rank_sum >= 6
                )
            )
        )
        num_hl_nodes = sum(
            len(sp_b.path_head_to_leaf) for sp_b in specs if sp_b is not None
        )
        has_hl = (
            num_bad_hl_tails > 0
            or collapsed_hl_nodes > 0
            or num_hl_nodes > 0
        )
        pivot_rank = (
            int(getattr(quiver.graph.nodes[u]["data"], "rank", 0))
            if has_hl
            else 0
        )
        score = (
            len(branches),
            num_bad_hl_tails,
            collapsed_hl_nodes,
            pivot_rank,
            -int(u),
        )
        if best_score is None or score > best_score:
            best_score = score
            best_cv = u
    return best_cv


def get_best_cut_vertex(quiver: Quiver) -> int | None:
    """Identify the optimal gauge node to factorize the quiver graph.

    Iterates over true gauge-graph articulation points to find the cut-vertex
    that maximizes the number of disconnected sub-quiver branches within its
    connected component when removed.

    Args:
        quiver (Quiver): The Quiver object to analyze.

    Returns:
        int | None: Optimal cut-vertex node index, or None if no valid
        articulation point exists.

    Raises:
        TypeError: If `quiver` is not a `Quiver` instance.
    """
    _validate_quiver_instance(quiver)
    return _get_best_cut_vertex_graph(quiver)
