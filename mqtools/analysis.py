"""Topological and graph-theoretic analysis of magnetic quivers.

Provides routines for identifying connected components, graph automorphisms,
isomorphisms, and topological invariants of quiver gauge theories.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np

from .core import CoreQuiver, _normalize_free_sector_quotient


if TYPE_CHECKING:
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

    from .physics import _get_quiver_hyperedges

    conn_g = quiver.graph.copy()
    for he in _get_quiver_hyperedges(quiver):
        he_nodes = he["nodes"]
        for i_a in range(len(he_nodes)):
            for i_b in range(i_a + 1, len(he_nodes)):
                conn_g.add_edge(he_nodes[i_a], he_nodes[i_b])

    cluster_id = 0
    for component in nx.connected_components(conn_g):
        for node_idx in component:
            quiver.graph.nodes[node_idx]["data"].cluster = str(cluster_id)
        cluster_id += 1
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
    if (
        int(getattr(quiver, "free_hypers", 0)) > 0
        or int(getattr(quiver, "free_twisted_hypers", 0)) > 0
    ):
        return False
    if quiver.hyperedges:
        return False

    # 1. Check for Tree structure (Connected + Acyclic)
    if quiver.n == 0 or not nx.is_tree(quiver.graph):
        return False

    # 2. Check that every edge is a single simply-laced (1, 1, 1) channel
    from .physics import _unpack_edge_channels

    for u, v, d in quiver.graph.edges(data=True):
        is_u_fl = quiver.graph.nodes[u]["data"].is_flavor
        is_v_fl = quiver.graph.nodes[v]["data"].is_flavor
        if _unpack_edge_channels(
            d.get("weight", 1), u, v, is_u_fl, is_v_fl
        ) != [(1, 1, 1)]:
            return False

    # 3. Check for single center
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


def _canonical_node_gf_theta(node_data: Any) -> tuple[str | None, str | None]:
    """Return canonical `(global_form, discrete_theta)` for a `QuiverNode`.

    Normalizes redundant or default global-form and discrete-theta tokens so
    equivalent node declarations (such as `"SO"` vs `None`, `"O"` vs `"O+"` on
    even orthogonal nodes, or default `"+"`/`None` theta angles) compare equal.

    Args:
        node_data (Any): `QuiverNode` metadata object.

    Returns:
        tuple[str | None, str | None]: Canonical `(global_form, discrete_theta)`
        pair.
    """
    alg = getattr(node_data, "algebra", "U")
    gf = getattr(node_data, "global_form", None)
    eps = int(getattr(node_data, "epsilon", 0))
    if alg in ("SO", "O"):
        if gf in (None, "SO"):
            canon_gf: str | None = None
        elif gf == "O":
            canon_gf = "O-" if eps == 1 else "O+"
        elif gf == "Pin":
            canon_gf = "Pin-" if eps == 1 else "Pin+"
        else:
            canon_gf = str(gf)
    else:
        canon_gf = None if gf in (None, alg) else str(gf)

    theta = getattr(node_data, "discrete_theta", None)
    if theta in (None, "+", "0", 0, False):
        canon_theta: str | None = None
    elif theta in ("-", "1", "pi", 1, True):
        canon_theta = "-"
    else:
        canon_theta = str(theta)
    return canon_gf, canon_theta


def _canonical_quiver_node_key(
    node_data: Any,
    include_rebalancing: bool = True,
    include_decoration: bool = True,
) -> tuple[Any, ...]:
    """Build a canonical comparison key for a `QuiverNode`.

    Preserves the exact 8-element canonical key tuple on undecorated nodes so
    Weisfeiler--Lehman graph hashes of undecorated quivers remain invariant,
    while appending the canonical decoration string as a 9th element whenever
    `include_decoration` is `True` and `node_data.decoration` is not `None`.

    Args:
        node_data (Any): `QuiverNode` metadata object.
        include_rebalancing (bool, optional): Whether to distinguish nodes by
            `is_rebalancing`. Defaults to `True`.
        include_decoration (bool, optional): Whether to distinguish nodes by
            non-`None` `decoration` tags. Defaults to `True`.

    Returns:
        tuple[Any, ...]: Canonical attribute tuple for equality, WL hashing,
        VF2 isomorphism, and automorphism matching.
    """
    alg = getattr(node_data, "algebra", "U")
    canon_gf, canon_theta = _canonical_node_gf_theta(node_data)
    base = (
        alg,
        int(getattr(node_data, "N", node_data.rank)),
        int(node_data.rank),
        int(getattr(node_data, "epsilon", 0)),
        bool(node_data.is_flavor),
        canon_gf,
        canon_theta,
        bool(node_data.is_rebalancing) if include_rebalancing else False,
    )
    dec = getattr(node_data, "decoration", None) if include_decoration else None
    if dec is not None:
        return (*base, str(dec))
    return base


def _canonicalize_self_loop_channels(
    w: Any, algebra: str | None
) -> tuple[tuple[int, int, str, bool], ...]:
    """Canonicalize and coalesce unpacked self-loop channels for graph matching.

    Resolves implicit `rep=None` defaults (`"fundamental"` when `|q| > 1`,
    `"antisymmetric"` on `"USp"`, `"adjoint"` otherwise), maps `"antisymmetric"`
    to `"adjoint"` on `"SO"`, normalizes `traceless` to algebras where a singlet
    trace exists, and sums multiplicities of identical channels.

    Args:
        w (Any): Raw self-loop weight attribute.
        algebra (str | None): Host node algebra.

    Returns:
        tuple[tuple[int, int, str, bool], ...]: Sorted canonical tuples
        `(multiplicity, abs_q, canonical_rep, traceless)`.
    """
    from .physics import _unpack_self_loop_channels

    merged: dict[tuple[int, str, bool], int] = {}
    for mult, q_s, rep_s, tr_s in _unpack_self_loop_channels(w, algebra):
        if mult <= 0:
            continue
        abs_q = abs(int(q_s))
        if rep_s is None:
            if abs_q > 1:
                c_rep = "fundamental"
            elif algebra == "USp":
                c_rep = "antisymmetric"
            else:
                c_rep = "adjoint"
        elif rep_s in ("fundamental", "antifundamental"):
            c_rep = "fundamental"
        elif algebra in ("SO", "O") and rep_s == "antisymmetric":
            c_rep = "adjoint"
        else:
            c_rep = str(rep_s)
        c_tr = bool(tr_s) and (
            (c_rep == "adjoint" and algebra == "U")
            or (c_rep == "antisymmetric" and algebra in ("USp", "E7"))
            or (
                c_rep == "symmetric"
                and algebra in ("SO", "O", "G2", "F4", "E8")
            )
        )
        key = (abs_q, c_rep, c_tr)
        merged[key] = merged.get(key, 0) + int(mult)

    items = [
        (m_tot, q_k, r_k, tr_k)
        for (q_k, r_k, tr_k), m_tot in merged.items()
        if m_tot > 0
    ]
    items.sort(key=lambda c: (c[1], c[2], c[3], c[0]))
    return tuple(items)


def _canonicalize_two_node_channels(
    w: Any, u: int, v: int, is_u_fl: bool, is_v_fl: bool
) -> tuple[tuple[int, int, int], ...]:
    """Canonicalize and coalesce directed 2-node channels from `u` to `v`.

    Args:
        w (Any): Raw 2-node edge weight attribute.
        u (int): Source endpoint index.
        v (int): Target endpoint index.
        is_u_fl (bool): Whether `u` is a flavor node.
        is_v_fl (bool): Whether `v` is a flavor node.

    Returns:
        tuple[tuple[int, int, int], ...]: Sorted canonical `(mult, q_u, q_v)`
        tuples with `q_u > 0` and `sign(q_v) == sign(q_u * q_v)`.
    """
    from .physics import _unpack_edge_channels

    merged: dict[tuple[int, int], int] = {}
    for m_c, q_u, q_v in _unpack_edge_channels(w, u, v, is_u_fl, is_v_fl):
        if m_c <= 0:
            continue
        q_pair = (
            abs(int(q_u)),
            -abs(int(q_v)) if (q_u * q_v < 0) else abs(int(q_v)),
        )
        merged[q_pair] = merged.get(q_pair, 0) + int(m_c)
    items = [
        (m_tot, q_a, q_b) for (q_a, q_b), m_tot in merged.items() if m_tot > 0
    ]
    items.sort()
    return tuple(items)


_SELF_CONJ_HYPEREDGE_ALGEBRAS = (
    "SO",
    "O",
    "USp",
    "G2",
    "F4",
    "E7",
    "E8",
)


def _canonicalize_hyperedge_conjugate_legs(
    graph: nx.Graph,
    he: dict[str, Any],
) -> list[dict[int, tuple[tuple[int, str], ...]]]:
    """Build canonical conjugate leg-charge dictionaries for a hyperedge.

    Folds `"antifundamental"` legs into negated `"fundamental"` charges,
    normalizes self-conjugate algebras and `"adjoint"` legs to non-negative
    charges, and emits either one dictionary (when overall charge negation
    leaves all incident leg multisets unchanged) or a deterministically sorted
    pair `[legs_a, legs_b]` representing `(q_1, ..., q_p)` and
    `(-q_1, ..., -q_p)`.

    Args:
        graph (nx.Graph): Host quiver graph or subgraph.
        he (dict[str, Any]): Hyperedge metadata dictionary.

    Returns:
        list[dict[int, tuple[tuple[int, str], ...]]]: One or two canonical
        `{node_id: sorted_leg_tuples}` dictionaries.
    """
    from .core import _canonicalize_hyperedge_rep

    he_nodes = he.get("nodes", ())
    he_charges = he.get("charges", (1,) * len(he_nodes))
    he_reps = he.get("reps", ("fundamental",) * len(he_nodes))
    raw_plus: dict[int, list[tuple[int, str]]] = {}
    raw_minus: dict[int, list[tuple[int, str]]] = {}
    for a, u_a in enumerate(he_nodes):
        nu = graph.nodes[u_a].get("data")
        alg_u = getattr(nu, "algebra", "U") if nu is not None else "U"
        r_norm = _canonicalize_hyperedge_rep(he_reps[a])
        q_val = int(he_charges[a])
        if r_norm == "antifundamental":
            q_val = -q_val
            r_norm = "fundamental"
        is_su2 = alg_u == "SU" and int(getattr(nu, "N", 0) or 0) == 2
        if (
            r_norm == "adjoint"
            or alg_u in _SELF_CONJ_HYPEREDGE_ALGEBRAS
            or is_su2
        ):
            q_plus = abs(q_val)
            q_minus = q_plus
        else:
            q_plus = q_val
            q_minus = -q_val
        raw_plus.setdefault(u_a, []).append((q_plus, r_norm))
        raw_minus.setdefault(u_a, []).append((q_minus, r_norm))

    legs_plus = {u_a: tuple(sorted(v)) for u_a, v in raw_plus.items()}
    legs_minus = {u_a: tuple(sorted(v)) for u_a, v in raw_minus.items()}
    if legs_plus == legs_minus:
        return [legs_plus]
    return sorted(
        [legs_plus, legs_minus],
        key=lambda d: tuple(sorted(d.items())),
    )


def _to_directed_charge_graph(graph: nx.Graph) -> nx.DiGraph:
    """Convert an undirected quiver graph into a charge-oriented `DiGraph`.

    Each undirected edge `{u, v}` (`u != v`) with unpacked channels
    `(mult, q_u, q_v)` emits two directed arcs `u -> v` and `v -> u` with
    canonicalized sorted channel tuples, making isomorphism and automorphism
    checks invariant under arbitrary vertex relabelings.

    Args:
        graph (nx.Graph): Undirected quiver graph or subgraph.

    Returns:
        nx.DiGraph: Directed graph preserving all node attributes and
        endpoint-ordered hypermultiplet charges.
    """
    dg = nx.DiGraph()
    for n_id, n_attrs in graph.nodes(data=True):
        dg.add_node(n_id, **n_attrs)

    for u, v, data in graph.edges(data=True):
        w = data.get("weight", 1)
        nu = graph.nodes[u].get("data")
        nv = graph.nodes[v].get("data")
        is_u_fl = getattr(nu, "is_flavor", False) if nu is not None else False
        is_v_fl = getattr(nv, "is_flavor", False) if nv is not None else False
        if u == v:
            alg_u = getattr(nu, "algebra", None) if nu is not None else None
            self_ch = _canonicalize_self_loop_channels(w, alg_u)
            if self_ch:
                dg.add_edge(u, u, weight=self_ch)
        else:
            uv_ch = _canonicalize_two_node_channels(w, u, v, is_u_fl, is_v_fl)
            vu_ch = _canonicalize_two_node_channels(w, v, u, is_v_fl, is_u_fl)
            if uv_ch:
                dg.add_edge(u, v, weight=uv_ch)
                dg.add_edge(v, u, weight=vu_ch)

    agg_hes_dg: list[
        tuple[list[dict[int, tuple[tuple[int, str], ...]]], str, int]
    ] = []
    agg_idx_dg: dict[tuple[Any, ...], int] = {}
    for he in graph.graph.get("hyperedges", []):
        mult_he = int(he.get("multiplicity", 1))
        if mult_he <= 0:
            continue
        he_nodes = he.get("nodes", ())
        if not all(u in graph for u in he_nodes):
            continue
        conj_branches = _canonicalize_hyperedge_conjugate_legs(graph, he)
        matter_he = str(he.get("matter", "full"))
        he_key = (
            tuple(tuple(sorted(b.items())) for b in conj_branches),
            matter_he,
        )
        if he_key in agg_idx_dg:
            pos_he = agg_idx_dg[he_key]
            prev_b, prev_m, prev_mult = agg_hes_dg[pos_he]
            agg_hes_dg[pos_he] = (prev_b, prev_m, prev_mult + mult_he)
        else:
            agg_idx_dg[he_key] = len(agg_hes_dg)
            agg_hes_dg.append((conj_branches, matter_he, mult_he))

    for he_idx, (conj_branches, matter_he, mult_he) in enumerate(agg_hes_dg):
        he_spec = (mult_he, matter_he)
        hub_ids: list[tuple[Any, ...]] = [
            ("__hyperedge__", he_idx)
            if len(conj_branches) == 1
            else ("__hyperedge__", he_idx, b_idx)
            for b_idx in range(len(conj_branches))
        ]
        for hub_id, legs_map in zip(hub_ids, conj_branches, strict=True):
            dg.add_node(hub_id, data=None, hyperedge_spec=he_spec)
            for u_a, legs_tup in legs_map.items():
                leg_w = ("__he_legs__", legs_tup)
                dg.add_edge(u_a, hub_id, weight=leg_w)
                dg.add_edge(hub_id, u_a, weight=leg_w)
        if len(hub_ids) == 2:
            dg.add_edge(hub_ids[0], hub_ids[1], weight="__he_conj__")
            dg.add_edge(hub_ids[1], hub_ids[0], weight="__he_conj__")
    return dg


def get_wl_hash(
    quiver: Quiver,
    include_rebalancing: bool = True,
    include_free_hypers: bool = True,
    include_decoration: bool = True,
) -> str:
    """Computes a Weisfeiler--Lehman graph hash for a magnetic quiver.

    Encodes node algebras, global forms, discrete theta angles, dimensions,
    ranks, flavor flags, and optionally rebalancing flags, node decorations,
    and decoupled `free_hypers` / `free_twisted_hypers` counts and abelian
    quotients into node labels, and canonicalized edge multiplicities and
    directed non-simply-laced charges into relabeling-invariant edge
    attributes.

    Args:
        quiver (Quiver): The quiver object to hash.
        include_rebalancing (bool, optional): Whether to include
            `is_rebalancing` in the node label. Defaults to True.
        include_free_hypers (bool, optional): Whether to include non-zero
            free/twisted-free hypermultiplet sectors and quotients in the graph
            hash. Defaults to True.
        include_decoration (bool, optional): Whether to include non-`None` node
            `decoration` tags in the node label. Defaults to True.

    Returns:
        str: Hexadecimal Weisfeiler--Lehman graph hash string.
    """
    g_hash = nx.Graph()
    for i, data in quiver.graph.nodes(data=True):
        node_data = data["data"]
        key_t = _canonical_quiver_node_key(
            node_data,
            include_rebalancing=include_rebalancing,
            include_decoration=include_decoration,
        )
        label = "|".join(str(part) for part in key_t)
        g_hash.add_node(i, label=label)

    for edge_idx, (u, v, edata) in enumerate(quiver.graph.edges(data=True)):
        w = edata.get("weight", 1)
        nu = quiver.graph.nodes[u]["data"]
        if u == v:
            self_ch = _canonicalize_self_loop_channels(
                w, getattr(nu, "algebra", None)
            )
            if not self_ch:
                continue
            w_attr: Any = "|".join(
                f"{m}_{q}_{r}_{tr}" for m, q, r, tr in self_ch
            )
            g_hash.add_edge(u, v, weight=w_attr)
        else:
            u_lo, v_hi = (u, v) if u < v else (v, u)
            n_lo = quiver.graph.nodes[u_lo]["data"]
            n_hi = quiver.graph.nodes[v_hi]["data"]
            edge_ch = _canonicalize_two_node_channels(
                w, u_lo, v_hi, n_lo.is_flavor, n_hi.is_flavor
            )
            if not edge_ch:
                continue
            if len(edge_ch) == 1 and edge_ch[0][1] == edge_ch[0][2]:
                mult, q_u, q_v = edge_ch[0]
                w_attr = mult if q_u == 1 else f"{mult}_{q_u}_{q_v}"
                g_hash.add_edge(u_lo, v_hi, weight=w_attr)
            else:
                for ch_idx, (mult, q_u, q_v) in enumerate(
                    sorted(
                        edge_ch,
                        key=lambda c: (
                            c[0],
                            min(abs(c[1]), abs(c[2])),
                            max(abs(c[1]), abs(c[2])),
                            c[1] * c[2] < 0,
                        ),
                    )
                ):
                    sign_tag = "neg" if (q_u * q_v < 0) else "pos"
                    sub_node = ("__nsl_edge__", edge_idx, ch_idx)
                    g_hash.add_node(
                        sub_node, label=f"__nsl_mult_{mult}_{sign_tag}__"
                    )
                    g_hash.add_edge(u_lo, sub_node, weight=f"q_{abs(q_u)}")
                    g_hash.add_edge(v_hi, sub_node, weight=f"q_{abs(q_v)}")

    agg_hes_wl: list[
        tuple[list[dict[int, tuple[tuple[int, str], ...]]], str, int]
    ] = []
    agg_idx_wl: dict[tuple[Any, ...], int] = {}
    for he in quiver.graph.graph.get("hyperedges", []):
        mult_he = int(he.get("multiplicity", 1))
        if mult_he <= 0:
            continue
        he_nodes = he.get("nodes", ())
        if not all(u in quiver.graph for u in he_nodes):
            continue
        conj_branches = _canonicalize_hyperedge_conjugate_legs(quiver.graph, he)
        he_matter = str(he.get("matter", "full"))
        he_key = (
            tuple(tuple(sorted(b.items())) for b in conj_branches),
            he_matter,
        )
        if he_key in agg_idx_wl:
            pos_he = agg_idx_wl[he_key]
            prev_b, prev_m, prev_mult = agg_hes_wl[pos_he]
            agg_hes_wl[pos_he] = (prev_b, prev_m, prev_mult + mult_he)
        else:
            agg_idx_wl[he_key] = len(agg_hes_wl)
            agg_hes_wl.append((conj_branches, he_matter, mult_he))

    for he_idx, (conj_branches, he_matter, mult_he) in enumerate(agg_hes_wl):
        he_lbl = f"__he_{mult_he}_{he_matter}__"
        hub_ids_w: list[tuple[Any, ...]] = [
            ("__hyperedge__", he_idx)
            if len(conj_branches) == 1
            else ("__hyperedge__", he_idx, b_idx)
            for b_idx in range(len(conj_branches))
        ]
        for hub_id, legs_map in zip(hub_ids_w, conj_branches, strict=True):
            g_hash.add_node(hub_id, label=he_lbl)
            for u_a, legs_tup in legs_map.items():
                w_he = "he_" + "|".join(f"{q}_{r}" for q, r in legs_tup)
                g_hash.add_edge(u_a, hub_id, weight=w_he)
        if len(hub_ids_w) == 2:
            g_hash.add_edge(hub_ids_w[0], hub_ids_w[1], weight="__he_conj__")

    if include_free_hypers:
        fh_count = int(getattr(quiver, "free_hypers", 0))
        fth_count = int(getattr(quiver, "free_twisted_hypers", 0))
        fh_quot = _normalize_free_sector_quotient(
            getattr(quiver, "free_hypers_quotient", None),
            n_hypers=fh_count if fh_count > 0 else None,
        )
        fth_quot = _normalize_free_sector_quotient(
            getattr(quiver, "free_twisted_hypers_quotient", None),
            n_hypers=fth_count if fth_count > 0 else None,
        )
        if fh_count > 0 or fh_quot is not None:
            fh_lbl = (
                f"__free_hypers_{fh_count}__"
                if fh_quot is None
                else f"__free_hypers_{fh_count}_q_{fh_quot!r}__"
            )
            g_hash.add_node("__free_hypers__", label=fh_lbl)
        if fth_count > 0 or fth_quot is not None:
            fth_lbl = (
                f"__free_twisted_hypers_{fth_count}__"
                if fth_quot is None
                else f"__free_twisted_hypers_{fth_count}_q_{fth_quot!r}__"
            )
            g_hash.add_node("__free_twisted_hypers__", label=fth_lbl)

    return nx.weisfeiler_lehman_graph_hash(
        g_hash, node_attr="label", edge_attr="weight"
    )


def _match_quiver_or_hyperedge_node(
    d1: dict[str, Any],
    d2: dict[str, Any],
    include_rebalancing: bool = True,
    include_decoration: bool = True,
) -> bool:
    """Compare two node attribute dicts in `_to_directed_charge_graph`.

    Args:
        d1 (dict[str, Any]): First node attribute dictionary.
        d2 (dict[str, Any]): Second node attribute dictionary.
        include_rebalancing (bool, optional): Whether to compare
            `is_rebalancing` on `QuiverNode` instances. Defaults to True.
        include_decoration (bool, optional): Whether to compare `decoration` on
            `QuiverNode` instances. Defaults to True.

    Returns:
        bool: True if both nodes represent equivalent quiver or hyperedge nodes.
    """
    nd1 = d1.get("data")
    nd2 = d2.get("data")
    if nd1 is None or nd2 is None:
        return (
            nd1 is None
            and nd2 is None
            and d1.get("hyperedge_spec") == d2.get("hyperedge_spec")
        )
    return _canonical_quiver_node_key(
        nd1,
        include_rebalancing=include_rebalancing,
        include_decoration=include_decoration,
    ) == _canonical_quiver_node_key(
        nd2,
        include_rebalancing=include_rebalancing,
        include_decoration=include_decoration,
    )


def are_isomorphic(
    quiver1: Quiver,
    quiver2: Quiver,
    include_rebalancing: bool = True,
    include_free_hypers: bool = True,
    include_decoration: bool = True,
) -> bool:
    """Checks whether two magnetic quivers are graph-isomorphic.

    Compares underlying graph topologies, edge multiplicities and directed
    hypermultiplet charges, node algebras, global forms, dimensions, ranks,
    flavor flags, and optionally rebalancing flags, decorations, and
    free/twisted-free hypermultiplet counts and abelian quotients via the VF2
    isomorphism algorithm.

    Args:
        quiver1 (Quiver): First quiver to compare.
        quiver2 (Quiver): Second quiver to compare.
        include_rebalancing (bool, optional): Whether nodes must also match on
            `is_rebalancing`. Defaults to True.
        include_free_hypers (bool, optional): Whether the two quivers must also
            match on `free_hypers`, `free_twisted_hypers`, and their abelian
            quotients. Defaults to True.
        include_decoration (bool, optional): Whether nodes must also match on
            `decoration`. Defaults to True.

    Returns:
        bool: True if `quiver1` and `quiver2` are isomorphic, False otherwise.
    """
    if include_free_hypers:
        fh1 = int(getattr(quiver1, "free_hypers", 0))
        fh2 = int(getattr(quiver2, "free_hypers", 0))
        fth1 = int(getattr(quiver1, "free_twisted_hypers", 0))
        fth2 = int(getattr(quiver2, "free_twisted_hypers", 0))
        if fh1 != fh2 or fth1 != fth2:
            return False
        fhq1 = _normalize_free_sector_quotient(
            getattr(quiver1, "free_hypers_quotient", None),
            n_hypers=fh1 if fh1 > 0 else None,
        )
        fhq2 = _normalize_free_sector_quotient(
            getattr(quiver2, "free_hypers_quotient", None),
            n_hypers=fh2 if fh2 > 0 else None,
        )
        fthq1 = _normalize_free_sector_quotient(
            getattr(quiver1, "free_twisted_hypers_quotient", None),
            n_hypers=fth1 if fth1 > 0 else None,
        )
        fthq2 = _normalize_free_sector_quotient(
            getattr(quiver2, "free_twisted_hypers_quotient", None),
            n_hypers=fth2 if fth2 > 0 else None,
        )
        if fhq1 != fhq2 or fthq1 != fthq2:
            return False
    if quiver1.n != quiver2.n:
        return False
    dg1 = _to_directed_charge_graph(quiver1.graph)
    dg2 = _to_directed_charge_graph(quiver2.graph)
    if dg1.number_of_nodes() != dg2.number_of_nodes():
        return False
    return nx.is_isomorphic(
        dg1,
        dg2,
        node_match=lambda d1, d2: _match_quiver_or_hyperedge_node(
            d1,
            d2,
            include_rebalancing=include_rebalancing,
            include_decoration=include_decoration,
        ),
        edge_match=lambda d1, d2: d1.get("weight", 1) == d2.get("weight", 1),
    )


def is_scaled_affine(quiver: Quiver) -> bool:
    """Checks if the quiver is a scaled version of an affine Dynkin diagram.

    Tests against An, Bn, Cn, Dn, E6, E7, E8, F4, and G2 diagrams.

    Strategy:
        1. Compute the Greatest Common Divisor (GCD) of all node ranks.
           If GCD <= 1, it is not scaled.
        2. Divide every rank by the GCD to obtain the normalized quiver.
        3. Check whether the normalized quiver is isomorphic (same graph
           topology, edge weights, and node ranks) to any affine Dynkin template
           with the same number of nodes, using a Weisfeiler-Lehman hash for
           efficiency.

    Args:
        quiver (Quiver): The quiver object to check.

    Returns:
        bool: True if the quiver is a non-trivially scaled affine
            Dynkin diagram, False otherwise.
    """
    from .generation.dynkin import AffineDynkinQuivers

    if (
        int(getattr(quiver, "free_hypers", 0)) > 0
        or int(getattr(quiver, "free_twisted_hypers", 0)) > 0
        or quiver.hyperedges
    ):
        return False

    if quiver.n == 0:
        return False

    for nd in quiver.nodes:
        canon_gf, canon_th = _canonical_node_gf_theta(nd)
        if (
            nd.is_flavor
            or nd.algebra != "U"
            or canon_gf is not None
            or canon_th is not None
            or getattr(nd, "decoration", None) is not None
            or nd.N <= 0
        ):
            return False

    ranks = [int(node.N) for node in quiver.nodes]
    common_factor = math.gcd(*ranks)
    if common_factor <= 1:
        return False

    if quiver.n == 1:
        if quiver.graph.number_of_edges() != 1:
            return False
        u0 = next(iter(quiver.graph.nodes()))
        if not quiver.graph.has_edge(u0, u0):
            return False
        ch = _canonicalize_self_loop_channels(
            quiver.graph.edges[u0, u0].get("weight", 1), "U"
        )
        return ch == ((1, 1, "adjoint", False),)

    q_norm = quiver.copy()
    for nd in q_norm.nodes:
        nd.N = nd.N // common_factor
    normalised_hash = get_wl_hash(
        q_norm, include_rebalancing=False, include_free_hypers=False
    )

    n_nodes = quiver.n
    rank_limit = max(n_nodes, 8)
    for _, template in AffineDynkinQuivers.get_templates(rank_limit=rank_limit):
        if template.n != n_nodes:
            continue
        if get_wl_hash(
            template, include_rebalancing=False, include_free_hypers=False
        ) == normalised_hash and are_isomorphic(
            q_norm,
            template,
            include_rebalancing=False,
            include_free_hypers=False,
        ):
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
        algebra (str): The E-series type to check against (`"E6"`, `"E7"`, or
            `"E8"`, case-insensitive and accepting `"e_6"`).

    Returns:
        bool: True if `quiver` is an unframed star-shaped quiver whose leg
        lengths match the requested E-series, False otherwise.
    """
    if not is_star_shaped(quiver) or any(nd.is_flavor for nd in quiver.nodes):
        return False
    norm_alg = (
        str(algebra)
        .strip()
        .upper()
        .replace("_", "")
        .replace("-", "")
        .replace(" ", "")
    )
    expected = _E_SERIES_LEG_LENGTHS.get(norm_alg)
    if expected is None:
        return False
    return get_legs_lengths(quiver) == expected


def _inv_r_usp(n: int) -> tuple[int, ...]:
    """Return non-negative integer preimages `a >= 0` solving `r_usp(a) == n`.

    Args:
        n (int): Target symplectic gauge dimension.

    Returns:
        tuple[int, ...]: Candidate suffix sums `(n, n + 1)` when `n >= 0` is
            even, or `()` otherwise.
    """
    if n < 0 or n % 2 != 0:
        return ()
    return (n, n + 1)


def _inv_r_o_even(n: int) -> tuple[int, ...]:
    """Return non-negative preimages `a >= 0` solving `r_o_even(a) == n`.

    Args:
        n (int): Target even-orthogonal gauge dimension.

    Returns:
        tuple[int, ...]: Candidate suffix sums `(0,)` for `n == 0`,
            `(n - 1, n)` for positive even `n`, or `()` otherwise.
    """
    if n < 0 or n % 2 != 0:
        return ()
    if n == 0:
        return (0,)
    return (n - 1, n)


def _inv_r_o_odd(n: int) -> tuple[int, ...]:
    """Return non-negative preimages `a >= 0` solving `r_o_odd(a) == n`.

    Args:
        n (int): Target odd-orthogonal gauge dimension.

    Returns:
        tuple[int, ...]: Candidate suffix sums `(n - 1, n)` when `n >= 1` is
            odd, or `()` otherwise.
    """
    if n < 1 or n % 2 != 1:
        return ()
    return (n - 1, n)


def _solve_orthosymplectic_sr_dp(
    total_sum: int,
    allowed_sr: Sequence[tuple[int, ...]],
    forbidden_parity: int,
) -> list[int] | None:
    """Recover the lexicographically maximal B/C/D partition from suffix sums.

    Runs an `O(L)` finite-state dynamic program over step-wise suffix-sum sets
    `allowed_sr[j - 1]` for `sr_j = sum(rho[j:])`, enforcing non-increasing
    positive parts `rho_1 >= ... >= rho_{l_p} >= 1` and even multiplicity for
    every part `x` satisfying `x % 2 == forbidden_parity`.

    Args:
        total_sum (int): Total partition sum `sr_0 = sum(rho)`.
        allowed_sr (Sequence[tuple[int, ...]]): Candidate suffix sums `sr_j`
            at steps `j = 1, ..., l_p` (ending with `(0,)`).
        forbidden_parity (int): Part parity (`0` for B/D-partitions, `1` for
            C-partitions) required to occur with even multiplicity.

    Returns:
        list[int] | None: Lexicographically maximal admissible partition `rho`,
            or `None` if no valid partition satisfies `allowed_sr`.
    """
    if total_sum <= 0 or not allowed_sr:
        return None

    states: dict[tuple[int, int, bool], tuple[int, ...]] = {
        (total_sum, total_sum, False): ()
    }
    for step_idx, sr_choices in enumerate(allowed_sr):
        if not sr_choices:
            return None
        next_states: dict[tuple[int, int, bool], tuple[int, ...]] = {}
        is_first = step_idx == 0
        for (sr_prev, last_part, odd_run), prefix in states.items():
            for sr_curr in sr_choices:
                part = sr_prev - sr_curr
                if part < 1 or part > last_part:
                    continue
                if not is_first and part < last_part and odd_run:
                    continue
                if not is_first and part == last_part:
                    new_odd = (
                        (not odd_run)
                        if (part % 2 == forbidden_parity)
                        else False
                    )
                else:
                    new_odd = part % 2 == forbidden_parity
                key = (sr_curr, part, new_odd)
                cand = (*prefix, part)
                prev_best = next_states.get(key)
                if prev_best is None or cand > prev_best:
                    next_states[key] = cand
        if not next_states:
            return None
        states = next_states

    valid = [
        list(prefix)
        for (sr_end, _lp, odd_run), prefix in states.items()
        if sr_end == 0 and not odd_run
    ]
    return max(valid) if valid else None


def _forward_head_to_leaf_seq(
    ranks: Sequence[tuple[tuple[str, int], tuple[str, int]]],
) -> tuple[tuple[str, int], ...]:
    """Convert a tail-to-head `_t_*_ranks` chain into head-to-leaf gauge pairs.

    Args:
        ranks (Sequence[tuple[tuple[str, int], tuple[str, int]]]): Tail-to-head
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))` pairs.

    Returns:
        tuple[tuple[str, int], ...]: Head-to-leaf `(gauge_alg, gauge_N)` pairs.
    """
    return tuple((g[0], g[1]) for g, _f in reversed(ranks))


def _invert_orthosymplectic_leg_partition(
    center_alg: str,
    center_dim: int,
    center_eps: int,
    leg_seq: Sequence[tuple[str, int]],
    *,
    allow_usp_prime: bool = True,
) -> list[int]:
    """Invert an orthosymplectic star leg to its generating partition `rho`.

    Recovers the lexicographically (and dominance) maximal Gaiotto--Witten
    partition `rho` whose forward `T_rho[G]` chain produces the outward
    head-to-leaf sequence `leg_seq` in `O(L)` steps via finite-state dynamic
    programming, verified against the forward `_t_*_ranks` rank equations.

    Args:
        center_alg (str): Central node algebra (`"SO"` or `"USp"`).
        center_dim (int): Central node defining dimension `N` (`2N` or `2N+1`).
        center_eps (int): Parity flag `0` (`SO(2N)` / `USp(2N)`) or `1`
            (`SO(2N+1)`).
        leg_seq (Sequence[tuple[str, int]]): Outward head-to-leaf sequence of
            `(gauge_algebra, gauge_N)` pairs along the leg.
        allow_usp_prime (bool, optional): When `center_alg == "USp"`, whether
            to include `T_rho[USp'(2N)]` C-partitions alongside `T_rho[USp]`
            B-partitions. Defaults to `True`.

    Returns:
        list[int]: Lexicographically maximal valid generating partition `rho`.

    Raises:
        ValueError: If `(center_alg, center_eps)` is unsupported or `leg_seq`
            cannot be inverted to any valid `T_rho[G]` partition.
    """
    from .generation.t_rho_sigma import (
        _t_so_even_ranks,
        _t_so_odd_ranks,
        _t_usp_prime_ranks,
        _t_usp_ranks,
    )

    if not (
        (center_alg == "SO" and center_eps in (0, 1)) or center_alg == "USp"
    ):
        raise ValueError(
            f"Central algebra {center_alg!r} (epsilon={center_eps}) does not "
            "admit Gaiotto--Witten T_rho[G] orthosymplectic partition legs."
        )

    seq = tuple((alg, int(n)) for alg, n in leg_seq)
    length = len(seq)
    if any(n <= 0 for _alg, n in seq):
        raise ValueError(
            f"Orthosymplectic leg {seq} outward from "
            f"{center_alg}({center_dim}) cannot be inverted to a valid "
            "T_rho[G] partition."
        )

    candidates: list[list[int]] = []

    if center_alg == "SO" and center_eps == 0:
        if center_dim >= 4 and center_dim % 2 == 0:
            ok = True
            sr_steps: list[tuple[int, ...]] = []
            for j in range(1, length + 1):
                alg_j, n_j = seq[j - 1]
                exp_alg = "USp" if j % 2 == 1 else "SO"
                if alg_j != exp_alg:
                    ok = False
                    break
                raw = _inv_r_usp(n_j) if j % 2 == 1 else _inv_r_o_even(n_j)
                sr_steps.append(tuple(v for v in raw if v >= 1))
            if ok:
                tail = [(0,)] if length % 2 == 1 else [(1,), (0,)]
                cand = _solve_orthosymplectic_sr_dp(
                    center_dim, sr_steps + tail, 0
                )
                if cand is not None:
                    f_seq = _forward_head_to_leaf_seq(
                        _t_so_even_ranks(cand, n=center_dim)
                    )
                    if f_seq == seq:
                        candidates.append(cand)

    elif center_alg == "USp":
        if center_dim >= 2 and center_dim % 2 == 0:
            ok = True
            sr_steps = []
            for j in range(1, length + 1):
                alg_j, n_j = seq[j - 1]
                exp_alg = "SO" if j % 2 == 1 else "USp"
                if alg_j != exp_alg:
                    ok = False
                    break
                raw = _inv_r_o_even(n_j) if j % 2 == 1 else _inv_r_usp(n_j)
                sr_steps.append(tuple(v for v in raw if v >= 1))
            if ok:
                tail = [(0,)] if length % 2 == 0 else [(1,), (0,)]
                cand = _solve_orthosymplectic_sr_dp(
                    center_dim + 1, sr_steps + tail, 0
                )
                if cand is not None:
                    f_seq = _forward_head_to_leaf_seq(
                        _t_usp_ranks(cand, n=center_dim)
                    )
                    if f_seq == seq:
                        candidates.append(cand)

            if allow_usp_prime and length >= 1 and length % 2 == 1:
                ok_a = True
                sr_a: list[tuple[int, ...]] = []
                for j in range(1, length + 1):
                    alg_j, n_j = seq[j - 1]
                    exp_alg = "SO" if j % 2 == 1 else "USp"
                    if alg_j != exp_alg:
                        ok_a = False
                        break
                    if j % 2 == 1:
                        sr_a.append(
                            tuple(
                                v - 1
                                for v in _inv_r_o_odd(n_j)
                                if v - 1 >= 1
                            )
                        )
                    else:
                        sr_a.append(
                            tuple(v for v in _inv_r_usp(n_j) if v >= 1)
                        )
                if ok_a:
                    cand_a = _solve_orthosymplectic_sr_dp(
                        center_dim, [*sr_a, (0,)], 1
                    )
                    if cand_a is not None and len(cand_a) % 2 == 0:
                        f_seq = _forward_head_to_leaf_seq(
                            _t_usp_prime_ranks(cand_a, n=center_dim)
                        )
                        if f_seq == seq:
                            candidates.append(cand_a)

                if seq[-1] == ("SO", 1):
                    ok_b = True
                    sr_b: list[tuple[int, ...]] = []
                    for j in range(1, length):
                        alg_j, n_j = seq[j - 1]
                        exp_alg = "SO" if j % 2 == 1 else "USp"
                        if alg_j != exp_alg:
                            ok_b = False
                            break
                        raw = (
                            _inv_r_o_odd(n_j)
                            if j % 2 == 1
                            else _inv_r_o_even(n_j)
                        )
                        sr_b.append(tuple(v for v in raw if v >= 1))
                    if ok_b:
                        cand_b = _solve_orthosymplectic_sr_dp(
                            center_dim, [*sr_b, (0,)], 1
                        )
                        if cand_b is not None and len(cand_b) % 2 == 1:
                            f_seq = _forward_head_to_leaf_seq(
                                _t_usp_prime_ranks(cand_b, n=center_dim)
                            )
                            if f_seq == seq:
                                candidates.append(cand_b)

    elif (
        center_alg == "SO"
        and center_eps == 1
        and center_dim >= 3
        and center_dim % 2 == 1
        and length % 2 == 0
    ):
        s_tot = center_dim - 1
        ok_a = True
        sr_a = []
        for j in range(1, length + 1):
            alg_j, n_j = seq[j - 1]
            exp_alg = "USp" if j % 2 == 1 else "SO"
            if alg_j != exp_alg:
                ok_a = False
                break
            raw = _inv_r_usp(n_j) if j % 2 == 1 else _inv_r_o_odd(n_j)
            sr_a.append(tuple(v - 1 for v in raw if v - 1 >= 1))
        if ok_a:
            cand_a = _solve_orthosymplectic_sr_dp(s_tot, [*sr_a, (0,)], 1)
            if cand_a is not None and len(cand_a) % 2 == 1:
                f_seq = _forward_head_to_leaf_seq(
                    _t_so_odd_ranks(cand_a, n=center_dim)
                )
                if f_seq == seq:
                    candidates.append(cand_a)

        if length >= 2 and seq[-1] == ("SO", 1):
            ok_b = True
            sr_b = []
            for j in range(1, length):
                alg_j, n_j = seq[j - 1]
                exp_alg = "USp" if j % 2 == 1 else "SO"
                if alg_j != exp_alg:
                    ok_b = False
                    break
                raw = _inv_r_usp(n_j) if j % 2 == 1 else _inv_r_o_odd(n_j)
                sr_b.append(tuple(v - 1 for v in raw if v - 1 >= 1))
            if ok_b:
                cand_b = _solve_orthosymplectic_sr_dp(
                    s_tot, [*sr_b, (0,)], 1
                )
                if cand_b is not None and len(cand_b) % 2 == 0:
                    f_seq = _forward_head_to_leaf_seq(
                        _t_so_odd_ranks(cand_b, n=center_dim)
                    )
                    if f_seq == seq:
                        candidates.append(cand_b)

    if not candidates:
        raise ValueError(
            f"Orthosymplectic leg {seq} outward from "
            f"{center_alg}({center_dim}) cannot be inverted to a valid "
            "T_rho[G] partition."
        )
    return max(candidates)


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
        specifying a leg outward from the central node (empty if `quiver` is
        not an unframed star-shaped quiver).

    Raises:
        ValueError: If `quiver` is an unframed star-shaped quiver whose central
            algebra or outward leg ranks cannot be inverted to valid
            `T_rho[G]` partitions.
    """
    if not is_star_shaped(quiver) or any(nd.is_flavor for nd in quiver.nodes):
        return []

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
    if center_alg in ("U", "SU"):
        partitions = []
        for path in legs_paths:
            leg_nodes_data = [quiver.graph.nodes[n]["data"] for n in path]
            if any(nd.algebra != "U" for nd in leg_nodes_data):
                leg_desc = [nd.label for nd in leg_nodes_data]
                raise ValueError(
                    f"Non-unitary leg {leg_desc} outward from center node "
                    f"{center} ({center_node.label}) cannot be inverted to a "
                    "valid T_rho[SU(N)] partition."
                )
            ranks = [nd.N for nd in leg_nodes_data]
            rho = []
            prev_r = center_dim
            for r in ranks:
                if r <= 0 or prev_r <= r:
                    raise ValueError(
                        "Non-decreasing or plateau leg ranks outward from "
                        f"center node {center} (N={center_dim}): {ranks} "
                        "cannot be inverted to a valid T_rho[SU(N)] partition."
                    )
                rho.append(prev_r - r)
                prev_r = r
            rho.append(prev_r)
            if any(rho[i] < rho[i + 1] for i in range(len(rho) - 1)):
                raise ValueError(
                    f"Non-convex leg rank drops {rho} from ranks {ranks} "
                    f"outward from center node {center} (N={center_dim}) "
                    "cannot be inverted to a valid T_rho[SU(N)] partition."
                )
            partitions.append(rho)
        return partitions

    # Orthosymplectic (SO_even, USp, SO_odd, USp_prime)
    if not (
        (center_alg == "SO" and center_eps in (0, 1)) or center_alg == "USp"
    ):
        raise ValueError(
            f"Central node {center} ({center_node.label}) has algebra "
            f"{center_alg!r}, which does not admit Gaiotto--Witten T_rho[G] "
            "partition legs."
        )

    partitions = []
    for path in legs_paths:
        leg_seq = tuple(
            (
                quiver.graph.nodes[n]["data"].algebra,
                quiver.graph.nodes[n]["data"].N,
            )
            for n in path
        )
        try:
            best_p = _invert_orthosymplectic_leg_partition(
                center_alg, center_dim, center_eps, leg_seq
            )
        except ValueError as exc:
            raise ValueError(
                f"Orthosymplectic leg {leg_seq} outward from center node "
                f"{center} ({center_node.label}) cannot be inverted to a "
                "valid T_rho[G] partition."
            ) from exc
        partitions.append(best_p)

    return partitions


def _format_cycle_element(cycles: list[tuple[int, ...]]) -> str:
    """Format a permutation given as disjoint cycle tuples into cycle string.

    Args:
        cycles (list[tuple[int, ...]]): Non-trivial disjoint cycle tuples.

    Returns:
        str: Cycle notation string (`"id"` if `cycles` is empty).
    """
    if not cycles:
        return "id"
    return "".join(f"({' '.join(str(x) for x in c)})" for c in cycles)


def _element_order(cycles: list[tuple[int, ...]]) -> int:
    """Return the group order of a permutation from its cycle lengths.

    Args:
        cycles (list[tuple[int, ...]]): Non-trivial disjoint cycle tuples.

    Returns:
        int: Least common multiple of the cycle lengths (1 for the identity).
    """
    if not cycles:
        return 1
    order = 1
    for c in cycles:
        order = int(np.lcm(order, len(c)))
    return order


def _prime_factorization(n: int) -> dict[int, int]:
    """Return the prime-power factorization of a positive integer `n`.

    Args:
        n (int): Positive integer to factorize.

    Returns:
        dict[int, int]: Mapping from prime divisor `p` to exponent `a`.
    """
    factors: dict[int, int] = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors[d] = factors.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        factors[n] = factors.get(n, 0) + 1
    return factors


def _is_abelian_perm_group(
    elements: list[list[tuple[int, ...]]], moved: list[int]
) -> bool:
    """Check whether a permutation group in disjoint cycle form is abelian.

    Args:
        elements (list[list[tuple[int, ...]]]): Group elements in disjoint
            cycle notation.
        moved (list[int]): Sorted list of node indices moved by the group.

    Returns:
        bool: True if all permutations commute pairwise, False otherwise.
    """
    d = len(moved)
    if d <= 2:
        return True
    idx_map = {u: i for i, u in enumerate(moved)}
    id_perm = tuple(range(d))
    perms: list[tuple[int, ...]] = []
    for g in elements:
        if not g:
            perms.append(id_perm)
            continue
        arr = list(range(d))
        for c in g:
            if len(c) > 1:
                for idx in range(len(c)):
                    arr[idx_map[c[idx]]] = idx_map[c[(idx + 1) % len(c)]]
        perms.append(tuple(arr))

    gens: list[tuple[int, ...]] = []
    generated: set[tuple[int, ...]] = {id_perm}
    for p in perms:
        if p in generated:
            continue
        for g in gens:
            if tuple(p[g[i]] for i in range(d)) != tuple(
                g[p[i]] for i in range(d)
            ):
                return False
        gens.append(p)
        queue = [p]
        generated.add(p)
        while queue:
            curr = queue.pop()
            for g in gens:
                nxt = tuple(g[curr[i]] for i in range(d))
                if nxt not in generated:
                    generated.add(nxt)
                    queue.append(nxt)

    for p in perms:
        for g in gens:
            if tuple(p[g[i]] for i in range(d)) != tuple(
                g[p[i]] for i in range(d)
            ):
                return False
    return True


def _format_factor_tokens(tokens: list[str]) -> str:
    """Format ordered group factor tokens with exponent grouping for 3+ copies.

    Args:
        tokens (list[str]): Ordered list of factor labels (e.g. `["Z2", "Z2"]`).

    Returns:
        str: Formatted product string (e.g. `"Z2 x Z2"` or `"Z2^3"`).
    """
    if not tokens:
        return "1"
    parts: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        cnt = 1
        while idx + cnt < len(tokens) and tokens[idx + cnt] == tok:
            cnt += 1
        if cnt >= 3:
            parts.append(f"{tok}^{cnt}")
        elif cnt == 2:
            parts.append(f"{tok} x {tok}")
        else:
            parts.append(tok)
        idx += cnt
    return " x ".join(parts)


def _identify_abelian_group(order: int, elem_orders: list[int]) -> str:
    """Identify a finite abelian group from its element order distribution.

    Uses the Fundamental Theorem of Finite Abelian Groups to recover the exact
    prime-power invariant factors from the counts of elements whose order
    divides `p^k` for each prime factor `p` of `order`.

    Args:
        order (int): Order of the finite abelian group.
        elem_orders (list[int]): Sorted list of element orders.

    Returns:
        str: Canonical invariant-factor isomorphism label (e.g. `"Z4 x Z2"`).
    """
    if order <= 1:
        return "1"
    if elem_orders[-1] == order:
        return f"Z{order}"

    prime_powers = _prime_factorization(order)
    p_factors: dict[int, list[int]] = {}
    for p, a in prime_powers.items():
        l_vals = [0]
        for k in range(1, a + 1):
            pk = p**k
            c_k = sum(1 for o in elem_orders if pk % o == 0)
            exp_k = 0
            val = 1
            while val < c_k:
                val *= p
                exp_k += 1
            if val != c_k:
                return f"G(|G|={order})"
            l_vals.append(exp_k)
        m_vals = [l_vals[k] - l_vals[k - 1] for k in range(1, a + 1)]
        r_len = m_vals[0]
        exps = [
            sum(1 for k in range(a) if m_vals[k] >= i)
            for i in range(1, r_len + 1)
        ]
        if sum(exps) != a:
            return f"G(|G|={order})"
        p_factors[p] = [p**e for e in exps]

    max_r = max(len(fl) for fl in p_factors.values())
    inv_factors: list[int] = []
    for i in range(max_r):
        d_i = 1
        for fl in p_factors.values():
            if i < len(fl):
                d_i *= fl[i]
        inv_factors.append(d_i)

    if math.prod(inv_factors) != order:
        return f"G(|G|={order})"
    return _format_factor_tokens([f"Z{d}" for d in inv_factors])


def _moved_orbits(
    elements: list[list[tuple[int, ...]]],
) -> list[tuple[int, ...]]:
    """Compute sorted non-trivial node orbits of a cycle-notation group.

    Args:
        elements (list[list[tuple[int, ...]]]): Group elements in disjoint
            cycle notation.

    Returns:
        list[tuple[int, ...]]: Sorted tuples of node indices forming each
        non-trivial orbit.
    """
    orbit_graph = nx.Graph()
    for g in elements:
        for c in g:
            if len(c) > 1:
                for idx in range(len(c)):
                    orbit_graph.add_edge(c[idx], c[(idx + 1) % len(c)])
    orbits = [
        tuple(sorted(comp))
        for comp in nx.connected_components(orbit_graph)
        if len(comp) > 1
    ]
    orbits.sort(key=lambda o: (len(o), o))
    return orbits


def _decompose_direct_product_orbits(
    elements: list[list[tuple[int, ...]]],
    orbits: list[tuple[int, ...]],
) -> list[list[list[tuple[int, ...]]]] | None:
    """Decompose a permutation group into independent orbit direct factors.

    Args:
        elements (list[list[tuple[int, ...]]]): Group elements in disjoint
            cycle notation.
        orbits (list[tuple[int, ...]]): Non-trivial node orbits.

    Returns:
        list[list[list[tuple[int, ...]]]] | None: List of projected factor
        groups `G_1, ..., G_r` (`r >= 2`) when `G` is isomorphic to their
        direct product `G_1 x ... x G_r`, or None if indecomposable across
        orbits.
    """
    order = len(elements)
    if len(orbits) < 2:
        return None

    candidates: list[
        tuple[int, int, tuple[tuple[tuple[int, ...], ...], ...]]
    ] = []
    seen_kernels: set[frozenset[int]] = set()
    for orb in orbits:
        orb_set = set(orb)
        seq = tuple(
            tuple(c for c in g if len(c) > 1 and c[0] in orb_set)
            for g in elements
        )
        img_size = len(set(seq))
        if img_size <= 1 or img_size >= order:
            continue
        ker = frozenset(idx for idx, g_o in enumerate(seq) if not g_o)
        if ker not in seen_kernels:
            seen_kernels.add(ker)
            candidates.append((img_size, len(orb), seq))

    if len(candidates) < 2:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))

    for start_idx in range(len(candidates)):
        chosen_seqs = [candidates[start_idx][2]]
        prod_ord = candidates[start_idx][0]
        for idx in range(len(candidates)):
            if idx == start_idx:
                continue
            cand_ord, _, cand_seq = candidates[idx]
            if order % (prod_ord * cand_ord) != 0:
                continue
            trial_seqs = [*chosen_seqs, cand_seq]
            distinct = len(
                {tuple(s[e_idx] for s in trial_seqs) for e_idx in range(order)}
            )
            if distinct == prod_ord * cand_ord:
                chosen_seqs.append(cand_seq)
                prod_ord *= cand_ord
                if prod_ord == order:
                    return [
                        [list(g_o) for g_o in sorted(set(s))]
                        for s in chosen_seqs
                    ]
    return None


def _has_wreath_blocks(
    orb: tuple[int, ...],
    img: set[tuple[tuple[int, ...], ...]],
    a_wr: int,
    b_wr: int,
) -> bool:
    """Verify that `img` preserves `b_wr` intra-block cliques of size `a_wr`.

    Checks that single transpositions `(u, v)` in `img` partition `orb` into
    `b_wr` connected components of size `a_wr` and that every permutation in
    `img` maps blocks to blocks, embedding `img` injectively into
    `S_{a_wr} wr S_{b_wr}`.

    Args:
        orb (tuple[int, ...]): Faithful transitive orbit of size `a_wr * b_wr`.
        img (set[tuple[tuple[int, ...], ...]]): Cycle-tuple projections of
            group elements onto `orb`.
        a_wr (int): Base symmetric group degree (`>= 2`).
        b_wr (int): Top symmetric group degree (`>= 2`).

    Returns:
        bool: `True` if `orb` carries an `img`-invariant block system generated
        by intra-block transpositions, `False` otherwise.
    """
    if len(orb) != a_wr * b_wr:
        return False
    trans_g = nx.Graph()
    trans_g.add_nodes_from(orb)
    for g_o in img:
        if len(g_o) == 1 and len(g_o[0]) == 2:
            trans_g.add_edge(g_o[0][0], g_o[0][1])
    blocks = [frozenset(comp) for comp in nx.connected_components(trans_g)]
    if len(blocks) != b_wr or any(len(blk) != a_wr for blk in blocks):
        return False
    block_set = set(blocks)
    for g_o in img:
        perm: dict[int, int] = {}
        for cyc in g_o:
            c_len = len(cyc)
            for idx, u_pt in enumerate(cyc):
                perm[u_pt] = cyc[(idx + 1) % c_len]
        for blk in blocks:
            if frozenset(perm.get(x, x) for x in blk) not in block_set:
                return False
    return True


def _identify_finite_group(elements: list[list[tuple[int, ...]]]) -> str:
    """Identify the isomorphism class of a finite permutation group.

    Recognizes arbitrary cyclic (`Z_n`), finite abelian (`Z_{d_1} x ...`),
    symmetric (`S_n`), alternating (`A_n`), dihedral (`D_n`), generalized
    quaternion (`Q_{2^k}`), dicyclic (`Dic_m`), prime-degree affine Frobenius
    (`F_{pm}`), wreath product (`Z2 wr S_n`, `S_a wr S_b`), and multi-orbit
    direct product (`G_1 x ... x G_r`) permutation groups.

    Args:
        elements (list[list[tuple[int, ...]]]): Group elements in disjoint
            cycle notation.

    Returns:
        str: Isomorphism class label (e.g. `"1"`, `"Z2"`, `"S3"`, `"D4"`,
        `"S5"`, `"S3 x Z3"`, `"S4 x Z2"`).
    """
    order = len(elements)
    if order == 0:
        return "∅"
    if order == 1:
        return "1"

    elem_orders = sorted(_element_order(g) for g in elements)
    max_ord = elem_orders[-1]
    if max_ord == 1:
        return "1"
    if max_ord == order:
        return f"Z{order}"

    moved = sorted({u for g in elements for c in g for u in c if len(c) > 1})
    if _is_abelian_perm_group(elements, moved):
        return _identify_abelian_group(order, elem_orders)

    orbits = _moved_orbits(elements)
    faithful_orbits: list[
        tuple[int, tuple[int, ...], set[tuple[tuple[int, ...], ...]]]
    ] = []
    for orb in orbits:
        orb_set = set(orb)
        img = {
            tuple(c for c in g if len(c) > 1 and c[0] in orb_set)
            for g in elements
        }
        if len(img) == order:
            faithful_orbits.append((len(orb), orb, img))

    for deg, _orb, img in faithful_orbits:
        if deg >= 3:
            fact = math.factorial(deg)
            if order == fact:
                return f"S{deg}"
            if order * 2 == fact and all(
                sum(len(c) - 1 for c in g_o) % 2 == 0 for g_o in img
            ):
                return f"A{deg}"

    if order % 2 == 0 and max_ord == order // 2:
        n_half = order // 2
        num_inv = elem_orders.count(2)
        if num_inv == n_half + (1 if n_half % 2 == 0 else 0):
            return "S3" if n_half == 3 else f"D{n_half}"
        if (
            n_half % 2 == 0
            and num_inv == 1
            and elem_orders.count(4) == n_half + 2
        ):
            if order & (order - 1) == 0:
                return f"Q{order}"
            return f"Dic{n_half // 2}"

    if order == 6:
        return "S3"
    if order == 8:
        return "D4" if elem_orders.count(2) == 5 else "Q8"
    if order == 10:
        return "D5"
    if order == 12:
        if elem_orders.count(3) == 8:
            return "A4"
        if elem_orders.count(2) == 7:
            return "D6"
        return "Dic3"
    if order == 20 and elem_orders.count(5) == 4 and elem_orders.count(4) == 10:
        return "F20"
    if order == 24:
        if (
            max_ord == 4
            and elem_orders.count(4) == 6
            and elem_orders.count(3) == 8
        ):
            return "S4"
        if (
            max_ord == 6
            and elem_orders.count(6) == 8
            and elem_orders.count(3) == 8
            and elem_orders.count(2) == 7
        ):
            return "A4 x Z2"
    if (
        order == 60
        and elem_orders.count(5) == 24
        and elem_orders.count(3) == 20
        and elem_orders.count(2) == 15
    ):
        return "A5"
    if (
        order == 120
        and elem_orders.count(5) == 24
        and elem_orders.count(6) == 20
        and elem_orders.count(4) == 30
    ):
        return "S5"
    if (
        order == 168
        and elem_orders.count(7) == 48
        and elem_orders.count(4) == 42
        and elem_orders.count(3) == 56
    ):
        return "PSL(2,7)"
    if (
        order == 360
        and elem_orders.count(5) == 144
        and elem_orders.count(4) == 90
    ):
        return "A6"
    if (
        order == 720
        and elem_orders.count(6) == 240
        and elem_orders.count(5) == 144
    ):
        return "S6"

    for p, exp_p in _prime_factorization(order).items():
        if p >= 5 and exp_p == 1:
            m_quot = order // p
            if (
                m_quot > 2
                and (p - 1) % m_quot == 0
                and elem_orders.count(p) == p - 1
                and elem_orders.count(m_quot) >= p
                and all(o == p or m_quot % o == 0 for o in elem_orders)
            ):
                return f"F{order}"

    factors = _decompose_direct_product_orbits(elements, orbits)
    if factors is not None:
        non_abelian_items: list[tuple[int, str]] = []
        abelian_orders: list[int] = [1]
        for fac in factors:
            fac_moved = sorted(
                {u for g in fac for c in g for u in c if len(c) > 1}
            )
            fac_ords = sorted(_element_order(g) for g in fac)
            if _is_abelian_perm_group(fac, fac_moved):
                abelian_orders = sorted(
                    int(np.lcm(a, b)) for a in abelian_orders for b in fac_ords
                )
            else:
                fac_name = _identify_finite_group(fac)
                non_abelian_items.append((len(fac), fac_name))
        non_abelian_items.sort(key=lambda item: (-item[0], item[1]))
        tokens = [name for _, name in non_abelian_items]
        non_ab_str = _format_factor_tokens(tokens) if tokens else ""
        if len(abelian_orders) > 1:
            ab_str = _identify_abelian_group(
                len(abelian_orders), abelian_orders
            )
            return f"{non_ab_str} x {ab_str}" if non_ab_str else ab_str
        if non_ab_str:
            return non_ab_str

    if order == 18:
        if elem_orders.count(2) == 3 and elem_orders.count(6) == 6:
            return "S3 x Z3"
        if elem_orders.count(2) == 9 and elem_orders.count(3) == 8:
            return "Z3^2 : Z2"
    if order == 36:
        if (
            elem_orders.count(2) == 15
            and elem_orders.count(3) == 8
            and elem_orders.count(6) == 12
        ):
            return "S3 x S3"
        if (
            elem_orders.count(4) == 18
            and elem_orders.count(2) == 9
            and elem_orders.count(3) == 8
        ):
            return "Z3^2 : Z4"
    if (
        order == 48
        and elem_orders.count(2) == 19
        and elem_orders.count(3) == 8
        and elem_orders.count(4) == 12
        and elem_orders.count(6) == 8
    ):
        return "S4 x Z2"

    # Wreath products G ~= S_a wr S_b acting faithfully on an orbit of size
    # a * b: preserving b intra-block cliques of size a embeds G injectively
    # into S_a wr S_b, so |G| == (a!)^b * b! establishes G ~= S_a wr S_b (in
    # S_6, index-10 subgroups of order 72 with max element order 6 are also
    # S3 wr Z2 under the outer automorphism of S_6).
    for deg, orb, img in faithful_orbits:
        if order == 72 and deg == 6 and max_ord == 6:
            return "S3 wr Z2"
        if deg % 2 == 0:
            n_wr = deg // 2
            if (
                n_wr >= 4
                and order == (2**n_wr) * math.factorial(n_wr)
                and _has_wreath_blocks(orb, img, 2, n_wr)
            ):
                return f"Z2 wr S{n_wr}"
        for b_wr in range(2, deg // 3 + 1):
            if deg % b_wr == 0:
                a_wr = deg // b_wr
                if (
                    a_wr >= 3
                    and order
                    == (math.factorial(a_wr) ** b_wr) * math.factorial(b_wr)
                    and _has_wreath_blocks(orb, img, a_wr, b_wr)
                ):
                    return f"S{a_wr} wr S{b_wr}"

    return f"G(|G|={order})"


class SymmetryGroup(list):
    """List of quiver automorphisms in disjoint cycle tuple representation.

    Subclasses `list` so existing code expecting `list[list[tuple[int, ...]]]`
    (such as wreathed Hilbert series and subgroup enumeration) operates without
    modification, while providing human-readable cycle notation,
    isomorphism-type detection, and dictionary conversion.
    """

    def __init__(
        self,
        elements: list[list[tuple[int, ...]]] | None = None,
        nodes: list[int] | None = None,
    ) -> None:
        """Initialize the SymmetryGroup.

        Args:
            elements (list[list[tuple[int, ...]]] | None): Disjoint cycle tuple
                representations of the group elements.
            nodes (list[int] | None): Graph node indices acted upon by the
                group. Defaults to None.
        """
        super().__init__(elements or [])
        self.nodes = list(nodes) if nodes is not None else []
        self._algebra: str | None = None
        self._slansky: bool = False

    @property
    def order(self) -> int:
        """Return the order (number of elements) of the symmetry group.

        Returns:
            int: Number of elements in the symmetry group.
        """
        return len(self)

    @property
    def name(self) -> str:
        """Return the isomorphism class label of the finite group.

        Returns:
            str: Finite group isomorphism label.
        """
        return _identify_finite_group(list(self))

    @property
    def group_name(self) -> str:
        """Return the isomorphism class label alias for `name`.

        Returns:
            str: Finite group isomorphism label.
        """
        return self.name

    @property
    def is_trivial(self) -> bool:
        """Check whether the symmetry group contains only the identity.

        Returns:
            bool: True if the group has at most one element and all cycle lists
            are empty, False otherwise.
        """
        return len(self) <= 1 and all(len(g) == 0 for g in self)

    @property
    def legs(self) -> list[tuple[int, ...]]:
        """Return the sorted non-trivial node orbits permuted by the group.

        Returns:
            list[tuple[int, ...]]: Sorted tuples of node indices forming each
            non-trivial permutation orbit.
        """
        orbit_graph = nx.Graph()
        for g in self:
            for c in g:
                for idx in range(len(c)):
                    orbit_graph.add_edge(c[idx], c[(idx + 1) % len(c)])
        orbits = [
            tuple(sorted(comp))
            for comp in nx.connected_components(orbit_graph)
            if len(comp) > 1
        ]
        orbits.sort()
        return orbits

    @property
    def fixed_nodes(self) -> list[int]:
        """Return the sorted node indices fixed by all elements of the group.

        Returns:
            list[int]: Sorted node indices not moved by any permutation.
        """
        moved = {u for g in self for c in g for u in c if len(c) > 1}
        return sorted(n for n in self.nodes if n not in moved)

    def summary(self) -> str:
        """Return a multi-line human-readable summary of the symmetry group.

        Returns:
            str: Formatted summary including group name, order, fixed nodes,
            orbit legs, and cycle elements.
        """
        cycles_str = ", ".join(self.cycle_strings())
        return (
            f"SymmetryGroup({self.name}, order={self.order})\n"
            f"  Fixed nodes: {self.fixed_nodes}\n"
            f"  Orbit legs:  {self.legs}\n"
            f"  Elements:    [{cycles_str}]"
        )

    def is_normal_in(self, ambient: SymmetryGroup | Sequence[Any]) -> bool:
        """Check whether `self` is normal (`g H g^-1 == H`) inside `ambient`.

        Args:
            ambient (SymmetryGroup | Sequence[Any]): Ambient permutation group
                containing `self`.

        Returns:
            bool: True if `self` is closed under conjugation by every element
            of `ambient` and is a subset of `ambient`, False otherwise.
        """
        node_set: set[int] = set(self.nodes)
        if isinstance(ambient, SymmetryGroup):
            node_set.update(ambient.nodes)
        for grp in (self, ambient):
            for g in grp:
                for c in g:
                    node_set.update(int(x) for x in c)
        domain = sorted(node_set)
        d = len(domain)
        if d == 0:
            return len(self) <= len(ambient)
        idx_map = {u: i for i, u in enumerate(domain)}

        def _to_perm(elem: Sequence[Sequence[int]]) -> tuple[int, ...]:
            """Convert disjoint cycles into a 0-indexed permutation tuple.

            Args:
                elem (Sequence[Sequence[int]]): Disjoint cycle list.

            Returns:
                tuple[int, ...]: Zero-indexed image tuple of length `d`.
            """
            arr = list(range(d))
            for cyc in elem:
                if len(cyc) > 1:
                    for k in range(len(cyc)):
                        arr[idx_map[int(cyc[k])]] = idx_map[
                            int(cyc[(k + 1) % len(cyc)])
                        ]
            return tuple(arr)

        h_set = {_to_perm(h) for h in self}
        g_list = [_to_perm(g) for g in ambient]
        if not h_set.issubset(set(g_list)):
            return False
        for g in g_list:
            g_inv = [0] * d
            for i_pos, img in enumerate(g):
                g_inv[img] = i_pos
            for h in h_set:
                conj = tuple(g[h[g_inv[i_pos]]] for i_pos in range(d))
                if conj not in h_set:
                    return False
        return True

    def subgroups(self, nodes: list[int] | None = None) -> SubgroupList:
        """Enumerate all closed subgroups of this symmetry group.

        Args:
            nodes (list[int] | None): Graph node indices acted upon by the
                group. If None, uses `self.nodes` or the union of node indices
                appearing in cycles. Defaults to None.

        Returns:
            SubgroupList: List of closed `SymmetryGroup` subgroups ordered by
            size.
        """
        if nodes is not None:
            target_nodes = list(nodes)
        elif self.nodes:
            target_nodes = list(self.nodes)
        else:
            node_set: set[int] = set()
            for g in self:
                for c in g:
                    node_set.update(c)
            target_nodes = sorted(node_set)
        return find_all_subgroups(self, target_nodes)

    def cycle_strings(self) -> list[str]:
        """Return each permutation formatted in cycle notation.

        Returns:
            list[str]: Cycle strings such as `['id', '(0 2)']`.
        """
        return [_format_cycle_element(g) for g in self]

    def to_dicts(self, nodes: list[int] | None = None) -> list[dict[int, int]]:
        """Convert each permutation to a full node-to-node mapping dictionary.

        Args:
            nodes (list[int] | None): Explicit node index list. If None, uses
                `self.nodes` or the union of indices appearing in cycles.

        Returns:
            list[dict[int, int]]: List of permutation dictionaries.
        """
        node_set = set(nodes if nodes is not None else self.nodes)
        for g in self:
            for c in g:
                node_set.update(c)
        sorted_nodes = sorted(node_set)

        dicts: list[dict[int, int]] = []
        for g in self:
            mapping = {n: n for n in sorted_nodes}
            for c in g:
                for idx, u in enumerate(c):
                    mapping[u] = c[(idx + 1) % len(c)]
            dicts.append(mapping)
        return dicts

    def __str__(self) -> str:
        """Return concise cycle-notation summary of the symmetry group.

        Returns:
            str: Formatted string representation of the symmetry group.
        """
        cycles_str = ", ".join(self.cycle_strings())
        return f"SymmetryGroup({self.name}, order={self.order}: [{cycles_str}])"

    def __repr__(self) -> str:
        """Return detailed representation of the symmetry group.

        Returns:
            str: Formatted string representation of the symmetry group.
        """
        return self.__str__()

    def _repr_html_(self) -> str:
        """Render an HTML summary table for Jupyter notebooks.

        Returns:
            str: HTML markup summarizing the group elements and their orders.
        """
        rows = "".join(
            f"<tr><td style='padding:2px 8px;'>{idx}</td>"
            f"<td style='padding:2px 8px;'><code>{_format_cycle_element(g)}"
            f"</code></td>"
            f"<td style='padding:2px 8px;'>{_element_order(g)}</td></tr>"
            for idx, g in enumerate(self)
        )
        return (
            f"<div><strong>SymmetryGroup</strong>: <code>{self.name}</code> "
            f"(order {self.order})"
            "<table style='margin-top:4px;border-collapse:collapse;'>"
            "<thead><tr><th style='padding:2px 8px;text-align:left;'>#</th>"
            "<th style='padding:2px 8px;text-align:left;'>Cycle</th>"
            "<th style='padding:2px 8px;text-align:left;'>Order</th></tr>"
            f"</thead><tbody>{rows}</tbody></table></div>"
        )

    def save(
        self,
        path: Any,
        format: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Save this `SymmetryGroup` to disk in `.mqdb`, `.json`, or `.pkl`.

        Args:
            path (str | Path): Destination filesystem path.
            format (str | None, optional): Explicit format override (`"mqdb"`,
                `"json"`, or `"pickle"`). Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from .io import save as _save_mqtools

        return _save_mqtools(self, path, format=format, **kwargs)


def _lookup_subgroup_by_alias(
    subgroups: Sequence[SymmetryGroup],
    key: str,
    ambient: SymmetryGroup | Sequence[Any] | None = None,
) -> SymmetryGroup | None:
    """Resolve a named subgroup or wreathing alias inside `subgroups`.

    Checks mathematical normality `g H g^-1 == H` inside `ambient` (defaulting
    to the largest-order subgroup in `subgroups`) for `"normal_klein"` and
    `"non_normal_klein"`, and supports cycle-shape selectors `"klein_double"`
    and `"klein_fork"`.

    Args:
        subgroups (Sequence[SymmetryGroup]): Closed subgroups ordered by size.
        key (str): Subgroup isomorphism class name or semantic alias.
        ambient (SymmetryGroup | Sequence[Any] | None, optional): Ambient
            parent group used to test normality. Defaults to `None`.

    Returns:
        SymmetryGroup | None: Matching subgroup, or `None` if not found.
    """
    norm = key.strip().lower().replace("-", "_").replace(" ", "_")
    if norm in ("1", "id", "trivial", "s1", "z1", "c1"):
        for sg in subgroups:
            if sg.order == 1:
                return sg
        return None
    if norm in ("full", "aut", "all", "automorphism"):
        if ambient is not None and isinstance(ambient, SymmetryGroup):
            for sg in subgroups:
                if sg == ambient:
                    return sg
            return None
        return max(subgroups, key=lambda s: s.order) if subgroups else None
    if norm in ("s2", "transposition", "single_transposition"):
        for sg in subgroups:
            if sg.order == 2 and any(
                len(g) == 1 and len(g[0]) == 2 for g in sg if g
            ):
                return sg
        for sg in subgroups:
            if sg.order == 2:
                return sg
        return None
    if norm in ("double_transposition", "z2_double", "double_z2"):
        for sg in subgroups:
            if sg.order == 2 and any(
                len(g) == 2 and all(len(c) == 2 for c in g) for g in sg if g
            ):
                return sg
        return None
    if norm in (
        "stem_reflection",
        "triple_transposition",
        "z2_triple",
        "triple_z2",
    ):
        for sg in subgroups:
            if sg.order == 2 and any(
                len(g) >= 3 and all(len(c) == 2 for c in g) for g in sg if g
            ):
                return sg
        return None

    parent_grp: SymmetryGroup | Sequence[Any] = (
        ambient
        if ambient is not None
        else (max(subgroups, key=lambda s: s.order) if subgroups else [])
    )

    if norm in ("klein_double", "double_klein", "v4_double"):
        for sg in subgroups:
            if sg.order == 4 and sg.name == "Z2 x Z2":
                non_id = [g for g in sg if g]
                if all(
                    len(g) >= 2 and all(len(c) == 2 for c in g) for g in non_id
                ):
                    return sg
        return None

    if norm in (
        "klein_fork",
        "fork_klein",
        "single_transposition_klein",
        "v4_fork",
    ):
        for sg in subgroups:
            if sg.order == 4 and sg.name == "Z2 x Z2":
                non_id = [g for g in sg if g]
                if any(len(g) == 1 and len(g[0]) == 2 for g in non_id):
                    return sg
        return None

    if norm in ("normal_klein", "klein_normal", "v4_normal"):
        norm_klein = [
            sg
            for sg in subgroups
            if sg.order == 4
            and sg.name == "Z2 x Z2"
            and sg.is_normal_in(parent_grp)
        ]
        if not norm_klein:
            return None
        for sg in norm_klein:
            non_id = [g for g in sg if g]
            if all(len(g) >= 2 and all(len(c) == 2 for c in g) for g in non_id):
                return sg
        return norm_klein[0]

    if norm in ("non_normal_klein", "klein_non_normal", "v4_non_normal"):
        for sg in subgroups:
            if (
                sg.order == 4
                and sg.name == "Z2 x Z2"
                and not sg.is_normal_in(parent_grp)
            ):
                return sg
        return None

    alias_map = {
        "c2": "z2",
        "c3": "z3",
        "c4": "z4",
        "c5": "z5",
        "c6": "z6",
        "dih4": "d4",
        "d8": "d4",
        "klein": "z2 x z2",
        "v4": "z2 x z2",
        "z2_x_z2": "z2 x z2",
        "z2xz2": "z2 x z2",
    }
    target_name = alias_map.get(norm, key.strip().lower())
    for sg in subgroups:
        if sg.name.lower() == target_name:
            return sg
    return None


class SubgroupList(list):
    """List of `SymmetryGroup` subgroups ordered by group size."""

    def __init__(
        self,
        iterable: Iterable[SymmetryGroup] = (),
        *,
        ambient: SymmetryGroup | None = None,
    ) -> None:
        """Initialize the SubgroupList.

        Args:
            iterable (Iterable[SymmetryGroup], optional): Closed subgroups
                ordered by group size. Defaults to `()`.
            ambient (SymmetryGroup | None, optional): Ambient parent
                automorphism group `Aut(Q)` used for normality testing.
                Defaults to `None`.
        """
        super().__init__(iterable)
        self.ambient: SymmetryGroup | None = ambient

    @property
    def names(self) -> list[str]:
        """Return the isomorphism class labels of all subgroups in order.

        Returns:
            list[str]: Isomorphism class labels of each subgroup.
        """
        return [sg.name for sg in self]

    @property
    def by_name(self) -> dict[str, SymmetryGroup | SubgroupList]:
        """Group subgroups by their isomorphism class label.

        Returns:
            dict[str, SymmetryGroup | SubgroupList]: Mapping from isomorphism
            class label to a single `SymmetryGroup` (when unique) or a
            `SubgroupList` of matching subgroups.
        """
        grouped: dict[str, list[SymmetryGroup]] = {}
        for sg in self:
            grouped.setdefault(sg.name, []).append(sg)
        return {
            k: (
                v[0]
                if len(v) == 1
                else SubgroupList(v, ambient=self.ambient)
            )
            for k, v in grouped.items()
        }

    @property
    def by_order(self) -> dict[int, SubgroupList]:
        """Group subgroups by their order (number of elements).

        Returns:
            dict[int, SubgroupList]: Mapping from subgroup order to a
            `SubgroupList` of subgroups of that order.
        """
        grouped: dict[int, list[SymmetryGroup]] = {}
        for sg in self:
            grouped.setdefault(sg.order, []).append(sg)
        return {
            k: SubgroupList(v, ambient=self.ambient)
            for k, v in sorted(grouped.items())
        }

    def representatives(self) -> SubgroupList:
        """Return one representative subgroup for each isomorphism class.

        Returns:
            SubgroupList: List containing the first `SymmetryGroup` of each
            distinct isomorphism class in order.
        """
        seen: set[str] = set()
        reps: list[SymmetryGroup] = []
        for sg in self:
            if sg.name not in seen:
                seen.add(sg.name)
                reps.append(sg)
        return SubgroupList(reps, ambient=self.ambient)

    def summary(self) -> str:
        """Return a multi-line human-readable summary of the subgroup list.

        Returns:
            str: Formatted summary of all subgroups and their elements.
        """
        lines = [f"SubgroupList ({len(self)} subgroups):"]
        for idx, sg in enumerate(self):
            cycles_str = ", ".join(sg.cycle_strings())
            lines.append(
                f"  [{idx}] {sg.name:8s} (order={sg.order:2d}): [{cycles_str}]"
            )
        return "\n".join(lines)

    def __contains__(self, key: object) -> bool:
        """Check whether a subgroup or string alias is present in this list.

        Args:
            key (object): `SymmetryGroup` instance, cycle list, or isomorphism
                name / wreathing alias (e.g. `"S3"`, `"Z2"`, `"normal_klein"`).

        Returns:
            bool: `True` if `key` matches a subgroup in this list.
        """
        if isinstance(key, str):
            return (
                _lookup_subgroup_by_alias(self, key, ambient=self.ambient)
                is not None
            )
        return super().__contains__(key)

    def __getitem__(self, key: int | slice | str) -> Any:
        """Retrieve a subgroup by integer index, slice, or group name/alias.

        Args:
            key (int | slice | str): Integer position, slice, or isomorphism
                name / wreathing alias (e.g. `"Z2"`, `"S2"`, `"Z3"`, `"S3"`,
                `"D4"`, `"double_transposition"`, `"normal_klein"`,
                `"non_normal_klein"`).

        Returns:
            Any: Matching `SymmetryGroup` or sliced `SubgroupList`.

        Raises:
            KeyError: If a string `key` does not match any subgroup in the
                list.
        """
        if isinstance(key, slice):
            return SubgroupList(super().__getitem__(key), ambient=self.ambient)
        if isinstance(key, str):
            matched = _lookup_subgroup_by_alias(
                self, key, ambient=self.ambient
            )
            if matched is not None:
                return matched
            avail = sorted({sg.name for sg in self})
            raise KeyError(
                f"Subgroup {key!r} not found in SubgroupList; "
                f"available classes: {avail}."
            )
        return super().__getitem__(key)

    def __str__(self) -> str:
        """Return a summary of all subgroups and their isomorphism classes.

        Returns:
            str: Formatted string listing all subgroups and their elements.
        """
        items = ", ".join(
            f"{sg.name} (order {sg.order}: [{', '.join(sg.cycle_strings())}])"
            for sg in self
        )
        return f"SubgroupList(count={len(self)}: [{items}])"

    def __repr__(self) -> str:
        """Return detailed representation of the subgroup list.

        Returns:
            str: Formatted string listing all subgroups and their elements.
        """
        return self.__str__()

    def _repr_html_(self) -> str:
        """Render an HTML table of all subgroups for Jupyter notebooks.

        Returns:
            str: HTML markup summarizing all subgroups.
        """
        rows = "".join(
            f"<tr><td style='padding:2px 8px;'>{idx}</td>"
            f"<td style='padding:2px 8px;'><code>{sg.name}</code></td>"
            f"<td style='padding:2px 8px;'>{sg.order}</td>"
            f"<td style='padding:2px 8px;'><code>"
            f"{', '.join(sg.cycle_strings())}</code></td></tr>"
            for idx, sg in enumerate(self)
        )
        return (
            f"<div><strong>SubgroupList</strong> ({len(self)} subgroups)"
            "<table style='margin-top:4px;border-collapse:collapse;'>"
            "<thead><tr><th style='padding:2px 8px;text-align:left;'>#</th>"
            "<th style='padding:2px 8px;text-align:left;'>Group</th>"
            "<th style='padding:2px 8px;text-align:left;'>Order</th>"
            "<th style='padding:2px 8px;text-align:left;'>Elements</th></tr>"
            f"</thead><tbody>{rows}</tbody></table></div>"
        )

    def save(
        self,
        path: Any,
        format: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Save this `SubgroupList` to disk in `.mqdb`, `.json`, or `.pkl`.

        Args:
            path (str | Path): Destination filesystem path.
            format (str | None, optional): Explicit format override (`"mqdb"`,
                `"json"`, or `"pickle"`). Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from .io import save as _save_mqtools

        return _save_mqtools(self, path, format=format, **kwargs)


def get_symmetries(
    quiver: Quiver,
    include_rebalancing: bool = True,
    include_decoration: bool = True,
) -> SymmetryGroup:
    """Compute the graph automorphism group of the quiver.

    The group is returned as a `SymmetryGroup` (subclass of `list`), where each
    permutation is represented by its disjoint cycle tuples. Nodes are matched
    based on canonicalized algebra, rank, defining dimension `N`, global form,
    discrete theta angle, flavor status, and (by default) rebalancing flag and
    decoration tag, while edges and self-loops are matched by canonicalized
    channel tuples.

    Args:
        quiver (Quiver): The quiver object.
        include_rebalancing (bool, optional): Whether automorphisms must
            preserve `is_rebalancing`. Defaults to `True`.
        include_decoration (bool, optional): Whether automorphisms must
            preserve `decoration`. Defaults to `True`.

    Returns:
        SymmetryGroup: Automorphism group elements in disjoint cycle notation.
    """
    from networkx.algorithms import isomorphism

    def node_match(n1: dict[str, Any], n2: dict[str, Any]) -> bool:
        """Check whether two node attribute dicts represent equivalent nodes.

        Args:
            n1 (dict[str, Any]): First node attribute dictionary.
            n2 (dict[str, Any]): Second node attribute dictionary.

        Returns:
            bool: True if canonical node attributes match.
        """
        return _match_quiver_or_hyperedge_node(
            n1,
            n2,
            include_rebalancing=include_rebalancing,
            include_decoration=include_decoration,
        )

    def edge_match(e1: dict[str, Any], e2: dict[str, Any]) -> bool:
        """Check whether two edge attribute dicts have equal multiplicity.

        Args:
            e1 (dict[str, Any]): First edge attribute dictionary.
            e2 (dict[str, Any]): Second edge attribute dictionary.

        Returns:
            bool: True if both edges have the same weight.
        """
        return e1.get("weight", 1) == e2.get("weight", 1)

    dg = _to_directed_charge_graph(quiver.graph)
    matcher = isomorphism.DiGraphMatcher(
        dg, dg, node_match=node_match, edge_match=edge_match
    )

    group_cycles = []
    seen_cycles: set[tuple[tuple[int, ...], ...]] = set()
    nodes = list(quiver.graph.nodes())
    for mapping in matcher.isomorphisms_iter():
        if any(
            isinstance(k, tuple) != isinstance(v, tuple)
            for k, v in mapping.items()
        ):
            continue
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
        key_c = tuple(cycles)
        if key_c not in seen_cycles:
            seen_cycles.add(key_c)
            group_cycles.append(cycles)

    group_cycles.sort(key=lambda g: (len(g), g))
    return SymmetryGroup(group_cycles, nodes=nodes)


def generate_subgroup(
    generators: Sequence[Any], nodes: Sequence[int] | Quiver | None = None
) -> SymmetryGroup:
    """Generates the closed subgroup from a list of permutation generators.

    This function iteratively applies group composition starting from the
    identity permutation to find the complete subgroup closure.

    Args:
        generators (Sequence[Any]): A list of generators, where each generator
            is a list of disjoint cycle tuples, a single cycle tuple, or a
            node-to-node permutation dictionary.
        nodes (Sequence[int] | Quiver | None): The list of node identifiers
            being permuted (or a `Quiver` instance). If None, inferred from the
            indices present in `generators`. Defaults to None.

    Returns:
        SymmetryGroup: The generated subgroup, formatted as disjoint cycle
        tuples.

    Raises:
        ValueError: If `nodes` is explicitly supplied and any generator cycle
            references an unknown vertex index.
    """
    norm_gens: list[list[tuple[int, ...]]] = []
    inferred_nodes: set[int] = set()
    for g in generators:
        if isinstance(g, dict):
            inferred_nodes.update(int(k) for k in g)
            inferred_nodes.update(int(v) for v in g.values())
            visited_d: set[int] = set()
            cyc_list: list[tuple[int, ...]] = []
            for start in sorted(g):
                if start not in visited_d:
                    curr = start
                    cyc: list[int] = []
                    while curr not in visited_d:
                        visited_d.add(curr)
                        cyc.append(int(curr))
                        curr = g.get(curr, curr)
                    if len(cyc) > 1:
                        cyc_list.append(tuple(cyc))
            norm_gens.append(cyc_list)
        else:
            norm = _normalize_cycle_element(g)
            for c in norm:
                inferred_nodes.update(c)
            norm_gens.append(norm)

    if isinstance(nodes, CoreQuiver):
        node_list = list(nodes.graph.nodes())
    elif nodes is not None:
        node_list = [int(x) for x in nodes]
    else:
        node_list = sorted(inferred_nodes)

    n_nodes = len(node_list)
    node_to_idx = {n: i for i, n in enumerate(node_list)}
    if nodes is not None:
        unknown = sorted(
            n_id for n_id in inferred_nodes if n_id not in node_to_idx
        )
        if unknown:
            raise ValueError(
                f"Generator cycle indices {unknown} are not in nodes "
                f"{node_list}."
            )
    idx_to_node = dict(enumerate(node_list))

    def cycles_to_perm(cycles: list[tuple[int, ...]]) -> tuple[int, ...]:
        """Convert disjoint cycle tuples on nodes into a zero-indexed perm.

        Args:
            cycles (list[tuple[int, ...]]): Disjoint cycle tuples on node IDs.

        Returns:
            tuple[int, ...]: Zero-indexed image tuple of length `n_nodes`.
        """
        perm = list(range(n_nodes))
        for cycle in cycles:
            for i in range(len(cycle)):
                curr_idx = node_to_idx[cycle[i]]
                next_idx = node_to_idx[cycle[(i + 1) % len(cycle)]]
                perm[curr_idx] = next_idx
        return tuple(perm)

    def perm_to_cycles(perm: tuple[int, ...]) -> list[tuple[int, ...]]:
        """Decompose a zero-indexed permutation tuple into disjoint node cycles.

        Args:
            perm (tuple[int, ...]): Zero-indexed permutation tuple.

        Returns:
            list[tuple[int, ...]]: Non-trivial disjoint cycle tuples on nodes.
        """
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

    gen_perms = [cycles_to_perm(g) for g in norm_gens]

    id_perm = tuple(range(n_nodes))
    subgroup_perms = {id_perm}
    queue = [id_perm]

    while queue:
        curr = queue.pop(0)
        for g in gen_perms:
            next_state = tuple(g[curr[i]] for i in range(n_nodes))
            if next_state not in subgroup_perms:
                subgroup_perms.add(next_state)
                queue.append(next_state)

    elems = [perm_to_cycles(p) for p in subgroup_perms]
    elems.sort(key=lambda g: (len(g), g))
    return SymmetryGroup(elems, nodes=node_list)


def find_all_subgroups(
    group: list[list[tuple[int, ...]]] | SymmetryGroup | Quiver,
    nodes: Sequence[int] | Quiver | None = None,
) -> SubgroupList:
    """Computes all possible subgroups of a given symmetry group.

    Given the full symmetry group (as a list of disjoint cycle tuples, a
    `SymmetryGroup`, or a `Quiver`), this function computes and returns all
    closed subgroups by finding the closure of all combinations of cyclic
    subgroups.

    Args:
        group (list[list[tuple[int, ...]]] | SymmetryGroup | Quiver): The full
            group elements in cycle notation, a `SymmetryGroup`, or a `Quiver`
            instance.
        nodes (Sequence[int] | Quiver | None, optional): The list of node
            identifiers (or a `Quiver` instance). If None, inferred from
            `group`. Defaults to None.

    Returns:
        SubgroupList: A list of `SymmetryGroup` subgroups, sorted by their
        order (size).

    Raises:
        ValueError: If `nodes` is explicitly supplied and any group cycle
            references an unknown vertex index.
    """
    explicit_nodes = nodes is not None
    if isinstance(group, CoreQuiver):
        if nodes is None:
            nodes = list(group.graph.nodes())
            explicit_nodes = True
        group = get_symmetries(group)

    cycle_nodes: set[int] = set()
    for g in group:
        for c in g:
            cycle_nodes.update(int(x) for x in c)

    if isinstance(nodes, CoreQuiver):
        node_list = list(nodes.graph.nodes())
    elif nodes is not None:
        node_list = [int(x) for x in nodes]
    elif isinstance(group, SymmetryGroup):
        node_list = sorted(set(group.nodes) | cycle_nodes)
    else:
        node_list = sorted(cycle_nodes)

    nodes = node_list
    n_nodes = len(nodes)
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    if explicit_nodes:
        unknown = sorted(
            n_id for n_id in cycle_nodes if n_id not in node_to_idx
        )
        if unknown:
            raise ValueError(
                f"Group cycle indices {unknown} are not in nodes {node_list}."
            )
    idx_to_node = dict(enumerate(nodes))

    def cycles_to_perm(cycles: list[tuple[int, ...]]) -> tuple[int, ...]:
        """Convert disjoint cycle tuples on nodes into a zero-indexed perm.

        Args:
            cycles (list[tuple[int, ...]]): Disjoint cycle tuples on node IDs.

        Returns:
            tuple[int, ...]: Zero-indexed image tuple of length `n_nodes`.
        """
        perm = list(range(n_nodes))
        for cycle in cycles:
            for i in range(len(cycle)):
                curr_idx = node_to_idx[cycle[i]]
                next_idx = node_to_idx[cycle[(i + 1) % len(cycle)]]
                perm[curr_idx] = next_idx
        return tuple(perm)

    def perm_to_cycles(perm: tuple[int, ...]) -> list[tuple[int, ...]]:
        """Decompose a zero-indexed permutation tuple into disjoint node cycles.

        Args:
            perm (tuple[int, ...]): Zero-indexed permutation tuple.

        Returns:
            list[tuple[int, ...]]: Non-trivial disjoint cycle tuples on nodes.
        """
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

    perms = [cycles_to_perm(g) for g in group]
    id_perm = tuple(range(n_nodes))

    cyclic_subgroups = []
    for p in perms:
        curr = p
        subgroup = {id_perm}
        while curr != id_perm:
            subgroup.add(curr)
            curr = tuple(p[curr[i]] for i in range(n_nodes))
        cyclic_subgroups.append(frozenset(subgroup))

    all_subgroups = set(cyclic_subgroups)
    queue = list(all_subgroups)

    while queue:
        curr_subgroup = queue.pop(0)
        for cyc in cyclic_subgroups:
            if not cyc.issubset(curr_subgroup):
                new_subgroup_set = set(curr_subgroup)
                q = list(cyc)
                while q:
                    elem = q.pop(0)
                    for existing in list(new_subgroup_set):
                        new_elem = tuple(
                            elem[existing[i]] for i in range(n_nodes)
                        )
                        if new_elem not in new_subgroup_set:
                            new_subgroup_set.add(new_elem)
                            q.append(new_elem)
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

    src_alg = getattr(group, "_algebra", None)
    src_slansky = bool(getattr(group, "_slansky", False))

    result = []
    for sg in all_subgroups:
        elems = [perm_to_cycles(p) for p in sg]
        elems.sort(key=lambda g: (len(g), g))
        sg_obj = SymmetryGroup(elems, nodes=nodes)
        sg_obj._algebra = src_alg
        sg_obj._slansky = src_slansky
        result.append(sg_obj)
    result.sort(key=lambda sg: (len(sg), sg.cycle_strings()))
    if isinstance(group, SymmetryGroup):
        sym_group = group
    elif result:
        sym_group = result[-1]
    else:
        sym_group = SymmetryGroup([[]], nodes=nodes)
        sym_group._algebra = src_alg
        sym_group._slansky = src_slansky
    return SubgroupList(result, ambient=sym_group)


def _normalize_cycle_element(elem: Any) -> list[tuple[int, ...]]:
    """Normalize a single permutation element into disjoint cycle tuples.

    Args:
        elem (Any): Single cycle sequence of integers or a sequence of cycle
            tuples/lists.

    Returns:
        list[tuple[int, ...]]: Non-trivial disjoint cycle tuples of length at
        least 2.
    """
    if not elem:
        return []
    cycles: list[tuple[int, ...]] = []
    for c in elem:
        if not c:
            continue
        if isinstance(c, (int, np.integer)):
            t_elem = tuple(int(x) for x in elem)
            return [t_elem] if len(t_elem) > 1 else []
        t_c = tuple(int(x) for x in c)
        if len(t_c) > 1:
            cycles.append(t_c)
    return cycles


def _resolve_wreathing_group(
    quiver: Quiver,
    group: Any = None,
    generators: list | None = None,
) -> list[list[tuple[int, ...]]]:
    """Resolve a discrete wreathing group specification into cycle elements.

    Args:
        quiver (Quiver): The quiver diagram Q.
        group (str | Sequence | None, optional): Group name (e.g. `"1"`,
            `"Z2"`, `"S2"`, `"double_transposition"`, `"Z3"`, `"Z4"`,
            `"normal_klein"`, `"non_normal_klein"`, `"Z2 x Z2"`, `"S3"`,
            `"D4"`, `"A4"`, `"S4"`, `"full"`), a `SymmetryGroup`, a single
            permutation cycle list, or an explicit list of permutation
            elements. Defaults to None.
        generators (list | None, optional): Explicit permutation generators
            used to generate the closed subgroup when `group` is None.
            Defaults to None.

    Returns:
        list[list[tuple[int, ...]]]: Elements of Gamma in disjoint cycle
        notation.

    Raises:
        ValueError: If a string `group` name does not match any subgroup of
            Aut(Q).
        TypeError: If `group` is not a supported specification type.
    """
    nodes = list(quiver.graph.nodes())

    if group is False:
        return [[]]

    if group is None or group is True:
        if generators is None:
            return list(get_symmetries(quiver))
        if not generators:
            return [[]]
        if isinstance(generators, dict):
            return list(generate_subgroup([generators], nodes))
        if isinstance(generators, (tuple, list)) and all(
            isinstance(x, (int, np.integer)) for x in generators
        ):
            return list(
                generate_subgroup([_normalize_cycle_element(generators)], nodes)
            )
        return list(generate_subgroup(generators, nodes))

    if isinstance(group, SymmetryGroup):
        return list(group) if len(group) > 0 else [[]]

    if isinstance(group, dict):
        return list(generate_subgroup([group], nodes))

    if isinstance(group, str):
        key_norm = group.strip().lower().replace("-", "_").replace(" ", "_")
        if key_norm in ("1", "id", "trivial", "s1", "z1", "c1"):
            return [[]]
        if key_norm in ("full", "aut", "all", "automorphism"):
            return list(get_symmetries(quiver))

        full_sym = get_symmetries(quiver)
        subgroups = full_sym.subgroups(nodes)
        matched = _lookup_subgroup_by_alias(subgroups, group, ambient=full_sym)
        if matched is not None:
            return list(matched) if len(matched) > 0 else [[]]

        avail = sorted({sg.name for sg in subgroups})
        raise ValueError(
            f"Unknown or unavailable wreathing subgroup {group!r} for quiver; "
            f"available isomorphism classes: {avail}."
        )

    if isinstance(group, Sequence):
        if len(group) == 0:
            return [[]]
        if all(isinstance(x, (int, np.integer)) for x in group):
            cyc = tuple(int(x) for x in group)
            return list(
                generate_subgroup([[cyc]] if len(cyc) > 1 else [[]], nodes)
            )
        if all(
            isinstance(c, (tuple, list))
            and len(c) > 0
            and all(isinstance(x, (int, np.integer)) for x in c)
            for c in group
        ):
            flat = [int(x) for c in group for x in c]
            if len(set(flat)) == len(flat):
                perm = _normalize_cycle_element(group)
                return list(generate_subgroup([perm], nodes))
            norm_gens = [_normalize_cycle_element([c]) for c in group]
            return list(generate_subgroup(norm_gens, nodes))
        return list(generate_subgroup(group, nodes))

    raise TypeError(f"Unsupported wreathing group specification: {group!r}")


def fold_quiver(
    quiver: Any,
    orbits: SymmetryGroup | Sequence[Sequence[int]],
    *,
    copy_quiver: bool = True,
    clear_folded_decoration: bool = False,
) -> Quiver:
    """Perform diagrammatic folding along disjoint node orbits of a quiver.

    Collapses each `k`-node orbit `O = (v_1, ..., v_k)` (`k >= 2`) of pairwise
    non-adjacent, identically typed nodes into a single representative node
    with `k`-times shorter root length relative to unfolded spectator nodes.
    Under the `mqtools` directed non-simply-laced charge convention
    `r_v / r_u = q_u / q_v` (where `r_u >= 1` is the short-root lacing factor),
    symmetric channels between an orbit `O_1` of size `k_1` and an orbit `O_2`
    of size `k_2` with per-node incident multiplicities `(M_1, M_2)` and
    charges `(q_1, q_2)` fold to `m_fold = gcd(M_1, M_2) * g_q` and
    `(q_1_new, q_2_new) = ((M_1 / gcd(M_1, M_2)) * q_1 / g_q,
    (M_2 / gcd(M_1, M_2)) * q_2 / g_q)`, where `g_q` reduces the folded charge
    pair by its greatest common divisor. In particular:

    * Folding the 3 outer `U(1)` legs of `D_4^(1)` produces `G_2^(1)` with a
      `(1, 3, 1)` triple bond from long `U(2)` to short `U(1)`.
    * Folding the two `U(2)` and two `U(1)` leg pairs of `E_6^(1)` produces
      `F_4^(1)` with a `(1, 2, 1)` double bond at the fold boundary and a
      simply-laced edge between the two size-2 orbits.

    Args:
        quiver (Quiver | CoreQuiver | str): Input quiver diagram (or linear
            quiver specification string) to fold.
        orbits (SymmetryGroup | Sequence[Sequence[int]]): `SymmetryGroup`
            (whose non-trivial `.legs` orbits are extracted) or disjoint
            non-trivial node orbits `[orbit_1, orbit_2, ...]`, each containing
            `k >= 2` distinct vertex indices of `quiver`.
        copy_quiver (bool, optional): If `True`, leave `quiver` unmodified and
            return a new `Quiver`; if `False` and `quiver` is a `CoreQuiver`,
            update `quiver` in place and return it. Defaults to `True`.
        clear_folded_decoration (bool, optional): If `True`, clear any
            `decoration` tag on collapsed multi-node orbits; if `False`,
            propagate a common orbit decoration to the folded representative.
            Defaults to `False`.

    Returns:
        Quiver: Folded quiver re-indexed consecutively on `0 .. n_new - 1`
        with recomputed node excesses and connected components.

    Raises:
        TypeError: If `quiver` or `orbits` has an unsupported type, or if any
            orbit index is a boolean or non-integer.
        ValueError: If an orbit has fewer than 2 nodes, contains duplicate or
            unknown vertex indices, overlaps another orbit, mixes incompatible
            node attributes/self-loops, contains intra-orbit edges, violates
            orbit symmetry on inter-orbit edges, or touches a multi-node
            hyperedge.
    """
    import copy

    from .core import _remap_hs_kwargs, _require_int_not_bool
    from .quiver import Quiver as _Quiver

    if isinstance(quiver, str):
        src_q: CoreQuiver = _Quiver(quiver)
    elif isinstance(quiver, CoreQuiver):
        src_q = quiver
    else:
        raise TypeError(
            f"quiver must be a Quiver, CoreQuiver, or str, got "
            f"{type(quiver).__name__}."
        )

    if isinstance(orbits, SymmetryGroup):
        orbits = orbits.legs

    if isinstance(orbits, (str, bytes)) or not isinstance(orbits, Sequence):
        raise TypeError(
            f"orbits must be a SymmetryGroup or sequence of integer node "
            f"sequences, got {type(orbits).__name__}."
        )

    if len(orbits) == 0:
        if isinstance(src_q, _Quiver):
            return src_q.copy() if copy_quiver else src_q
        return _Quiver(src_q.to_dict())

    parsed_orbits: list[tuple[int, ...]] = []
    seen_orbit_nodes: set[int] = set()

    for orb in orbits:
        if isinstance(orb, (str, bytes)) or not isinstance(orb, Sequence):
            raise TypeError(
                f"Each orbit must be a sequence of integer node indices, got "
                f"{orb!r}."
            )
        orb_ids = tuple(_require_int_not_bool(u, "orbit node") for u in orb)
        if len(orb_ids) < 2:
            raise ValueError(
                f"Each folding orbit must contain at least 2 distinct nodes, "
                f"got {orb!r}."
            )
        if len(set(orb_ids)) != len(orb_ids):
            raise ValueError(
                f"Duplicate node index in folding orbit {orb!r}."
            )
        for u in orb_ids:
            if u not in src_q.graph:
                raise ValueError(
                    f"Folding orbit node {u} does not exist in quiver."
                )
            if u in seen_orbit_nodes:
                raise ValueError(
                    f"Folding orbits must be pairwise disjoint; node {u} "
                    "appears in multiple orbits."
                )
            seen_orbit_nodes.add(u)

        ref_nd = src_q.graph.nodes[orb_ids[0]]["data"]
        ref_key = _canonical_quiver_node_key(
            ref_nd, include_rebalancing=False, include_decoration=True
        )
        for u in orb_ids[1:]:
            u_key = _canonical_quiver_node_key(
                src_q.graph.nodes[u]["data"],
                include_rebalancing=False,
                include_decoration=True,
            )
            if u_key != ref_key:
                raise ValueError(
                    f"Nodes in folding orbit {orb_ids} do not share identical "
                    "algebra, rank, dimension, flavor, or decoration metadata."
                )

        for idx_a, u_a in enumerate(orb_ids):
            for u_b in orb_ids[idx_a + 1 :]:
                if src_q.graph.has_edge(u_a, u_b):
                    raise ValueError(
                        f"Folding orbit {orb_ids} contains an intra-orbit "
                        f"edge ({u_a}, {u_b}); orbit vertices must be "
                        "non-adjacent."
                    )

        alg_ref = ref_nd.algebra
        sl_sigs = {
            _canonicalize_self_loop_channels(
                src_q.graph.edges[u, u].get("weight", 1), alg_ref
            )
            if src_q.graph.has_edge(u, u)
            else ()
            for u in orb_ids
        }
        if len(sl_sigs) > 1:
            raise ValueError(
                f"Nodes in folding orbit {orb_ids} carry inconsistent "
                "self-loop channels."
            )

        parsed_orbits.append(tuple(sorted(orb_ids)))

    classes: list[tuple[int, ...]] = list(parsed_orbits)
    for u in sorted(src_q.graph.nodes()):
        if u not in seen_orbit_nodes:
            classes.append((int(u),))
    classes.sort(key=lambda c: c[0])

    node_to_class: dict[int, int] = {}
    for c_idx, cls_nodes in enumerate(classes):
        for u in cls_nodes:
            node_to_class[u] = c_idx

    new_nodes: list[Any] = []
    new_edges: list[tuple[int, int, Any]] = []
    for c_idx, cls_nodes in enumerate(classes):
        rep_u = cls_nodes[0]
        nd_cp = copy.deepcopy(src_q.graph.nodes[rep_u]["data"])
        nd_cp.is_rebalancing = any(
            src_q.graph.nodes[u]["data"].is_rebalancing for u in cls_nodes
        )
        if len(cls_nodes) >= 2 and clear_folded_decoration:
            nd_cp.decoration = None
        new_nodes.append(nd_cp)
        if src_q.graph.has_edge(rep_u, rep_u):
            new_edges.append(
                (
                    c_idx,
                    c_idx,
                    copy.deepcopy(
                        src_q.graph.edges[rep_u, rep_u].get("weight", 1)
                    ),
                )
            )

    n_classes = len(classes)
    for c1 in range(n_classes):
        cls_1 = classes[c1]
        is_fl_1 = new_nodes[c1].is_flavor
        for c2 in range(c1 + 1, n_classes):
            cls_2 = classes[c2]
            is_fl_2 = new_nodes[c2].is_flavor
            per_a: dict[int, dict[tuple[int, int], int]] = {
                a: {} for a in cls_1
            }
            per_b: dict[int, dict[tuple[int, int], int]] = {
                b: {} for b in cls_2
            }
            any_edge = False
            for a in cls_1:
                for b in cls_2:
                    if not src_q.graph.has_edge(a, b):
                        continue
                    w_ab = src_q.graph.edges[a, b].get("weight", 1)
                    chans_ab = _canonicalize_two_node_channels(
                        w_ab, a, b, is_fl_1, is_fl_2
                    )
                    for m_e, q_1, q_2 in chans_ab:
                        if m_e <= 0:
                            continue
                        any_edge = True
                        q_pair = (q_1, q_2)
                        per_a[a][q_pair] = per_a[a].get(q_pair, 0) + m_e
                        per_b[b][q_pair] = per_b[b].get(q_pair, 0) + m_e
            if not any_edge:
                continue

            ref_a_map = per_a[cls_1[0]]
            if any(per_a[a] != ref_a_map for a in cls_1[1:]):
                raise ValueError(
                    f"Asymmetric edge couplings from orbit {cls_1} to "
                    f"{cls_2}; folding requires orbit-invariant incidence."
                )
            ref_b_map = per_b[cls_2[0]]
            if any(per_b[b] != ref_b_map for b in cls_2[1:]):
                raise ValueError(
                    f"Asymmetric edge couplings from {cls_1} into orbit "
                    f"{cls_2}; folding requires orbit-invariant incidence."
                )

            folded_channels: list[tuple[int, int, int]] = []
            for (q_1, q_2), m_1_sum in sorted(ref_a_map.items()):
                m_2_sum = ref_b_map[(q_1, q_2)]
                m_base = math.gcd(m_1_sum, m_2_sum)
                s_1 = m_1_sum // m_base
                s_2 = m_2_sum // m_base
                raw_q1 = s_1 * q_1
                raw_q2 = s_2 * q_2
                g_q = math.gcd(abs(raw_q1), abs(raw_q2))
                m_fold = m_base * g_q
                q1_fold = raw_q1 // g_q
                q2_fold = raw_q2 // g_q
                folded_channels.append((m_fold, q1_fold, q2_fold))

            if len(folded_channels) == 1:
                mf, qf1, qf2 = folded_channels[0]
                w_out: Any = mf if (qf1 == 1 and qf2 == 1) else (mf, qf1, qf2)
            else:
                w_out = tuple(folded_channels)
            new_edges.append((c1, c2, w_out))

    new_hes: list[dict[str, Any]] = []
    for he in src_q.hyperedges:
        he_nodes = tuple(he.get("nodes", ()))
        if any(u in seen_orbit_nodes for u in he_nodes):
            raise ValueError(
                "Diagrammatic folding across multi-node hyperedges incident "
                f"to folded orbit nodes {he_nodes} is not supported."
            )
        he_cp = copy.deepcopy(he)
        he_cp["nodes"] = tuple(node_to_class[u] for u in he_nodes)
        new_hes.append(he_cp)

    rep_map = {cls_nodes[0]: c_idx for c_idx, cls_nodes in enumerate(classes)}
    new_hs_kw = (
        _remap_hs_kwargs(src_q.hs_kwargs, rep_map) if src_q.hs_kwargs else None
    )

    new_dec_groups: list[dict[str, Any]] = []
    for grp in src_q.decoration_groups:
        mapped_g = tuple(
            sorted(
                {
                    node_to_class[u]
                    for u in grp.get("nodes", ())
                    if u in node_to_class
                    and new_nodes[node_to_class[u]].decoration is not None
                }
            )
        )
        if mapped_g:
            new_dec_groups.append(
                {
                    "id": str(grp["id"]),
                    "nodes": mapped_g,
                    "color": grp.get("color"),
                }
            )

    folded_q = _Quiver(
        new_nodes,
        new_edges,
        graph_type=src_q.graph_type,
        hyperedges=new_hes or None,
        hs_kwargs=new_hs_kw or None,
        free_hypers=src_q.free_hypers,
    )
    folded_q.graph.graph["decoration_groups"] = new_dec_groups
    folded_q.compute_excess()
    folded_q.compute_connection()

    if not copy_quiver and isinstance(quiver, CoreQuiver):
        quiver.graph = folded_q.graph
        quiver.graph_type = folded_q.graph_type
        if isinstance(quiver, _Quiver):
            quiver.compute_excess()
            quiver.compute_connection()
            return quiver

    return folded_q
