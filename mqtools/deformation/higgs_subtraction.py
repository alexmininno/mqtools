"""Direct Higgs-branch quiver subtraction and Namikawa-Weyl groups.

Implements the direct electric Higgs-branch subtraction algorithm (Local Rules
1--3, decoration inheritance, monodromy folding, and cone unions) and
codimension-1 Namikawa-Weyl reflection group extraction for unitary 3d N=4
quivers following Bennett et al. (arXiv:2409.16356).
"""

from __future__ import annotations

import copy
import math
import re
from collections import deque
from collections.abc import Generator, Iterable, Sequence
from typing import Any

import networkx as nx

from ..analysis import fold_quiver
from ..core import QuiverNode
from ..generation.dynkin import AffineDynkinQuivers
from ..generation.slices import identify_elementary_slice
from ..physics import (
    _get_quiver_hyperedges,
    _unpack_edge_channels,
    _unpack_self_loop_channels,
)
from ..physics import dim_hb as _dim_hb
from ..quiver import Quiver
from .base import (
    BaseDeformer,
    SubtractionMatch,
    SubtractionMatchList,
    _canonical_slice_algebra,
    _find_match_by_name,
    _normalize_slice_token,
)
from .subquiver import SubQuiver
from .subtraction import QuiverSubtraction


__all__ = [
    "HiggsBranchSubtraction",
    "available_higgs_subtractions",
    "higgs_subtract",
    "namikawa_weyl_group",
]

_KLEINIAN_SLICE_RE = re.compile(r"^(?:(\d+)\s*)?([A-Za-z])_?(\d+)$")


def _coerce_unitary_quiver(quiver: Quiver | str) -> Quiver:
    """Coerce a `Quiver` or quiver string and verify unitary node algebras.

    Args:
        quiver (Quiver | str): Input `Quiver` instance or quiver string.

    Returns:
        Quiver: Validated unitary `Quiver` instance.

    Raises:
        TypeError: If `quiver` is neither a `Quiver` nor a `str`.
        ValueError: If any node in `quiver` does not have algebra `"U"`.
    """
    if isinstance(quiver, str):
        q = Quiver(quiver)
    elif isinstance(quiver, Quiver):
        q = quiver
    else:
        raise TypeError(
            f"Expected Quiver instance or quiver string, "
            f"got {type(quiver).__name__}."
        )
    for idx in sorted(q.graph.nodes()):
        nd = q.graph.nodes[idx]["data"]
        if nd.algebra != "U":
            raise ValueError(
                f"HiggsBranchSubtraction requires a unitary ('U') quiver; "
                f"node {idx} has algebra {nd.algebra!r}."
            )
    return q


def _extract_simply_laced_multiplicity(
    weight: Any,
    u: int,
    v: int,
    is_fl_u: bool,
    is_fl_v: bool,
) -> int | None:
    """Extract total integer bifundamental multiplicity on a two-node edge.

    Returns `None` if any channel carries non-unit `(p, q)` charges.

    Args:
        weight (Any): Raw edge weight stored on `quiver.graph`.
        u (int): First endpoint vertex index.
        v (int): Second endpoint vertex index.
        is_fl_u (bool): Whether `u` is a flavor node.
        is_fl_v (bool): Whether `v` is a flavor node.

    Returns:
        int | None: Positive integer bifundamental multiplicity, or `None` if
        non-simply-laced charges are present.
    """
    channels = _unpack_edge_channels(weight, u, v, is_fl_u, is_fl_v)
    total = 0
    for m_e, q_u, q_v in channels:
        if m_e <= 0:
            continue
        if abs(q_u) != 1 or abs(q_v) != 1:
            return None
        total += int(m_e)
    return total


def _extract_adjoint_loop_count(weight: Any) -> int | None:
    """Extract total integer adjoint loop multiplicity on a unitary self-loop.

    Args:
        weight (Any): Raw self-loop edge weight stored on `quiver.graph`.

    Returns:
        int | None: Non-negative integer count of adjoint hypermultiplet loops,
        or `None` if non-adjoint self-loop representations are present.
    """
    channels = _unpack_self_loop_channels(weight, "U")
    total = 0
    for m_e, q_self, rep, traceless in channels:
        if m_e <= 0:
            continue
        if traceless or rep not in (None, "adjoint") or abs(q_self) != 1:
            return None
        total += int(m_e)
    return total


def _unframe_simply_laced_unitary(
    quiver: Quiver,
) -> tuple[Quiver, dict[int, int], dict[int, list[int]], int | None] | None:
    """Unframe a simply-laced unitary quiver via Crawley-Boevey absorption.

    Merges all flavor boxes `[U(N_f)]` into a single `U(1)` Crawley-Boevey
    gauge node while preserving gauge node ranks, adjoint loops, and node
    decorations. Returns `None` if `quiver` contains multi-node hyperedges,
    non-simply-laced bonds, or non-adjoint self-loops.

    Args:
        quiver (Quiver): Input unitary `Quiver` instance.

    Returns:
        tuple[Quiver, dict[int, int], dict[int, list[int]], int | None] | None:
        Tuple `(unframed_q, unframed_to_orig_gauge, gauge_to_orig_flavors,
        cb_node_idx)`, or `None` if `quiver` is not simply-laced / adjoint-only.
    """
    if _get_quiver_hyperedges(quiver):
        return None

    sorted_ids = sorted(quiver.graph.nodes())
    gauge_orig = [
        i for i in sorted_ids if not quiver.graph.nodes[i]["data"].is_flavor
    ]
    flavor_orig = [
        i for i in sorted_ids if quiver.graph.nodes[i]["data"].is_flavor
    ]
    orig_to_unf: dict[int, int] = {
        orig_u: new_u for new_u, orig_u in enumerate(gauge_orig)
    }
    unf_to_orig: dict[int, int] = {
        new_u: orig_u for orig_u, new_u in orig_to_unf.items()
    }

    nodes: list[QuiverNode] = []
    for orig_u in gauge_orig:
        nd = quiver.graph.nodes[orig_u]["data"]
        nodes.append(
            QuiverNode(
                rank=nd.rank,
                algebra="U",
                is_flavor=False,
                is_rebalancing=nd.is_rebalancing,
                decoration=nd.decoration,
            )
        )

    edge_mults: dict[tuple[int, int], int] = {}
    loop_mults: dict[int, int] = {}
    cb_mults: dict[int, int] = {}
    gauge_to_flavors: dict[int, list[int]] = {
        new_u: [] for new_u in range(len(gauge_orig))
    }

    for u, v, data in quiver.graph.edges(data=True):
        w = data.get("weight", 1)
        nd_u = quiver.graph.nodes[u]["data"]
        nd_v = quiver.graph.nodes[v]["data"]
        if u == v:
            if nd_u.is_flavor:
                continue
            l_cnt = _extract_adjoint_loop_count(w)
            if l_cnt is None:
                return None
            if l_cnt > 0:
                u_new = orig_to_unf[u]
                loop_mults[u_new] = loop_mults.get(u_new, 0) + l_cnt
            continue

        if nd_u.is_flavor and nd_v.is_flavor:
            continue
        mult = _extract_simply_laced_multiplicity(
            w, u, v, nd_u.is_flavor, nd_v.is_flavor
        )
        if mult is None:
            return None
        if mult == 0:
            continue

        if nd_u.is_flavor or nd_v.is_flavor:
            fl_id = u if nd_u.is_flavor else v
            ga_id = v if nd_u.is_flavor else u
            fl_rank = quiver.graph.nodes[fl_id]["data"].rank
            if fl_rank > 0:
                ga_new = orig_to_unf[ga_id]
                cb_mults[ga_new] = cb_mults.get(ga_new, 0) + mult * fl_rank
                if fl_id not in gauge_to_flavors[ga_new]:
                    gauge_to_flavors[ga_new].append(fl_id)
        else:
            ua, vb = orig_to_unf[u], orig_to_unf[v]
            lo, hi = (ua, vb) if ua < vb else (vb, ua)
            edge_mults[(lo, hi)] = edge_mults.get((lo, hi), 0) + mult

    cb_idx: int | None = None
    if flavor_orig and cb_mults:
        cb_idx = len(nodes)
        nodes.append(QuiverNode(rank=1, algebra="U", is_flavor=False))
        for ga_new, tot_f in sorted(cb_mults.items()):
            if tot_f > 0:
                edge_mults[(ga_new, cb_idx)] = tot_f

    edges: list[tuple[int, int, int]] = [
        (u_i, v_i, m_val)
        for (u_i, v_i), m_val in sorted(edge_mults.items())
        if m_val > 0
    ]
    for u_i, l_val in sorted(loop_mults.items()):
        if l_val > 0:
            edges.append((u_i, u_i, l_val))

    unf_q = Quiver(nodes, edges, free_hypers=quiver.free_hypers)
    copied_hulls: list[dict[str, Any]] = []
    for grp in quiver.graph.graph.get("decoration_groups", []):
        mapped_nodes = tuple(
            sorted(
                orig_to_unf[u]
                for u in grp.get("nodes", ())
                if u in orig_to_unf
            )
        )
        if len(mapped_nodes) >= 2:
            copied_hulls.append(
                {
                    "id": str(grp["id"]),
                    "nodes": mapped_nodes,
                    "color": grp.get("color"),
                }
            )
    if copied_hulls:
        unf_q.graph.graph["decoration_groups"] = copied_hulls
    return unf_q, unf_to_orig, gauge_to_flavors, cb_idx


def _next_decoration_tag(existing_tags: Iterable[str | None]) -> str:
    """Choose the smallest unused positive integer string decoration tag.

    Args:
        existing_tags (Iterable[str | None]): Active decoration tags on the
            parent quiver.

    Returns:
        str: Fresh string decoration identifier (e.g. `"1"`, `"2"`).
    """
    used = {str(t) for t in existing_tags if t is not None}
    idx = 1
    while str(idx) in used:
        idx += 1
    return str(idx)


def _cleanup_singleton_decorations(
    nodes: Sequence[QuiverNode],
    hull_groups: Sequence[dict[str, Any]] = (),
) -> None:
    """Clear decoration tags appearing on only a single surviving node.

    A single isolated decorated node carries a trivial `S_1` permutation orbit
    and introduces no global monodromy unless paired with a surviving
    subquiver-hull decoration (`2409.16356`, Section 3.1).

    Args:
        nodes (Sequence[QuiverNode]): Mutable sequence of surviving nodes.
        hull_groups (Sequence[dict[str, Any]], optional): Active multi-node
            subquiver-hull decoration groups. Defaults to `()`.
    """
    counts: dict[str, int] = {}
    for nd in nodes:
        if nd.decoration is not None:
            counts[nd.decoration] = counts.get(nd.decoration, 0) + 1
    for grp in hull_groups:
        g_id = str(grp.get("id", ""))
        if g_id and len(grp.get("nodes", ())) >= 2:
            counts[g_id] = counts.get(g_id, 0) + 1
    for nd in nodes:
        if nd.decoration is not None and counts.get(nd.decoration, 0) < 2:
            nd.decoration = None


def _finalize_higgs_child(
    nodes: list[QuiverNode],
    edge_mults: dict[tuple[int, int], int],
    loop_mults: dict[int, int],
    *,
    cb_candidate: int | None,
    should_reframe: bool,
    keep_free_loops: bool,
    free_hypers: int = 0,
    hull_groups: Sequence[dict[str, Any]] = (),
) -> Quiver:
    """Clean, strip free `U(1)` loops, and optionally re-frame a child quiver.

    Args:
        nodes (list[QuiverNode]): Candidate gauge nodes (some possibly rank 0).
        edge_mults (dict[tuple[int, int], int]): Undirected `(u, v)` (`u < v`)
            bifundamental multiplicities.
        loop_mults (dict[int, int]): Per-node adjoint self-loop multiplicities.
        cb_candidate (int | None): Index of the surviving or newly contracted
            Crawley-Boevey `U(1)` node eligible for re-framing.
        should_reframe (bool): Whether to restore flavor boxes around
            `cb_candidate` when valid.
        keep_free_loops (bool): If `False`, remove decoupled free `U(1)`
            adjoint loops and isolated degree-0 `U(1)` nodes.
        free_hypers (int, optional): Inherited `free_hypers` metadata when
            `keep_free_loops=True`. Defaults to `0`.
        hull_groups (Sequence[dict[str, Any]], optional): Multi-node subquiver
            hull decoration groups to propagate. Defaults to `()`.

    Returns:
        Quiver: Finalized residual `Quiver` instance.
    """
    live_ids = [idx for idx, nd in enumerate(nodes) if nd.rank > 0]
    if not live_ids:
        return Quiver([], [])

    id_map = {old_i: new_i for new_i, old_i in enumerate(live_ids)}
    live_nodes = [copy.deepcopy(nodes[old_i]) for old_i in live_ids]
    live_hulls: list[dict[str, Any]] = []
    for grp in hull_groups:
        orig_grp_nodes = tuple(grp.get("nodes", ()))
        if orig_grp_nodes and all(u in id_map for u in orig_grp_nodes):
            live_hulls.append(
                {
                    "id": str(grp["id"]),
                    "nodes": tuple(sorted(id_map[u] for u in orig_grp_nodes)),
                    "color": grp.get("color"),
                }
            )

    live_edges: dict[tuple[int, int], int] = {}
    for (u, v), mult in edge_mults.items():
        if mult > 0 and u in id_map and v in id_map:
            ua, vb = id_map[u], id_map[v]
            lo, hi = (ua, vb) if ua < vb else (vb, ua)
            live_edges[(lo, hi)] = live_edges.get((lo, hi), 0) + mult

    live_loops: dict[int, int] = {}
    for old_i, l_cnt in loop_mults.items():
        if l_cnt > 0 and old_i in id_map:
            new_i = id_map[old_i]
            if live_nodes[new_i].rank == 1 and not keep_free_loops:
                continue
            live_loops[new_i] = l_cnt

    _cleanup_singleton_decorations(live_nodes, live_hulls)

    eff_cb = id_map.get(cb_candidate) if cb_candidate is not None else None
    cb_in_hull = eff_cb is not None and any(
        eff_cb in grp["nodes"] for grp in live_hulls
    )
    if (
        should_reframe
        and eff_cb is not None
        and not cb_in_hull
        and live_nodes[eff_cb].rank == 1
        and live_nodes[eff_cb].decoration is None
        and live_loops.get(eff_cb, 0) == 0
    ):
        rem_ids = [i for i in range(len(live_nodes)) if i != eff_cb]
        if not rem_ids:
            return Quiver([], [])
        rem_map = {old_i: new_i for new_i, old_i in enumerate(rem_ids)}
        framed_nodes = [live_nodes[old_i] for old_i in rem_ids]
        rem_hulls = [
            {
                "id": grp["id"],
                "nodes": tuple(rem_map[u] for u in grp["nodes"]),
                "color": grp.get("color"),
            }
            for grp in live_hulls
            if all(u in rem_map for u in grp["nodes"])
        ]
        _cleanup_singleton_decorations(framed_nodes, rem_hulls)
        framed_edges: list[tuple[int, int, int]] = []
        for (u, v), mult in sorted(live_edges.items()):
            if u == eff_cb or v == eff_cb:
                continue
            framed_edges.append((rem_map[u], rem_map[v], mult))
        for old_i, l_cnt in sorted(live_loops.items()):
            if old_i != eff_cb and l_cnt > 0:
                framed_edges.append((rem_map[old_i], rem_map[old_i], l_cnt))
        for old_i in rem_ids:
            lo, hi = (old_i, eff_cb) if old_i < eff_cb else (eff_cb, old_i)
            fl_rank = live_edges.get((lo, hi), 0)
            if fl_rank > 0:
                fl_idx = len(framed_nodes)
                framed_nodes.append(
                    QuiverNode(rank=fl_rank, algebra="U", is_flavor=True)
                )
                framed_edges.append((rem_map[old_i], fl_idx, 1))
        out_q = Quiver(
            framed_nodes,
            framed_edges,
            free_hypers=free_hypers if keep_free_loops else 0,
        )
        if rem_hulls:
            out_q.graph.graph["decoration_groups"] = rem_hulls
        return _drop_trivial_isolated_u1(
            out_q, keep_free_loops=keep_free_loops
        )

    raw_edges: list[tuple[int, int, int]] = [
        (u, v, mult) for (u, v), mult in sorted(live_edges.items())
    ]
    for u, l_cnt in sorted(live_loops.items()):
        if l_cnt > 0:
            raw_edges.append((u, u, l_cnt))
    out_q = Quiver(
        live_nodes,
        raw_edges,
        free_hypers=free_hypers if keep_free_loops else 0,
    )
    if live_hulls:
        out_q.graph.graph["decoration_groups"] = live_hulls
    return _drop_trivial_isolated_u1(out_q, keep_free_loops=keep_free_loops)


def _drop_trivial_isolated_u1(
    quiver: Quiver,
    *,
    keep_free_loops: bool,
) -> Quiver:
    """Drop matter-free degree-0 `U(1)` gauge nodes when `not keep_free_loops`.

    Args:
        quiver (Quiver): Candidate residual quiver.
        keep_free_loops (bool): Whether free `U(1)` sectors are retained.

    Returns:
        Quiver: Cleaned `Quiver` with isolated trivial `U(1)` nodes removed.
    """
    if keep_free_loops or quiver.n == 0:
        return quiver
    keep_ids: list[int] = []
    for idx in sorted(quiver.graph.nodes()):
        nd = quiver.graph.nodes[idx]["data"]
        deg = quiver.graph.degree(idx)
        if not nd.is_flavor and nd.rank == 1 and deg == 0:
            continue
        if nd.is_flavor and deg == 0:
            continue
        keep_ids.append(idx)
    if not keep_ids:
        return Quiver([], [])
    if len(keep_ids) == quiver.n:
        return quiver
    remap = {old_i: new_i for new_i, old_i in enumerate(keep_ids)}
    new_nodes = [
        copy.deepcopy(quiver.graph.nodes[old_i]["data"]) for old_i in keep_ids
    ]
    rem_hulls = [
        {
            "id": str(grp["id"]),
            "nodes": tuple(sorted(remap[u] for u in grp.get("nodes", ()))),
            "color": grp.get("color"),
        }
        for grp in quiver.graph.graph.get("decoration_groups", [])
        if grp.get("nodes") and all(u in remap for u in grp["nodes"])
    ]
    _cleanup_singleton_decorations(new_nodes, rem_hulls)
    new_edges = [
        (remap[u], remap[v], data.get("weight", 1))
        for u, v, data in quiver.graph.edges(data=True)
        if u in remap and v in remap
    ]
    out_q = Quiver(new_nodes, new_edges)
    if rem_hulls:
        out_q.graph.graph["decoration_groups"] = rem_hulls
    return out_q


def _resolve_ade_monodromy_slice(
    base_ade_name: str,
    template: Quiver,
    t_to_q: dict[int, int],
    parent_unframed: Quiver,
) -> str:
    """Resolve the global Kleinian slice label under decoration monodromy.

    Applies diagrammatic folding (`fold_quiver`) on decorated outer
    automorphism orbits of the finite ADE subdiagram (`2409.16356`, Section
    3.2, Tables 2--3) to detect `A_{2n-1} -> B_n` (`C_2` at `n = 2`),
    `D_{n+1} -> C_n`, `D_4 -> G_2`, and `E_6 -> F_4` monodromy reductions.

    Args:
        base_ade_name (str): Local untwisted Kleinian label (`"A1"`, `"A3"`,
            `"D4"`, `"E6"`, etc.).
        template (Quiver): Affine ADE template quiver (`A_k^(1)`, `D_k^(1)`,
            `E_{6,7,8}^(1)`).
        t_to_q (dict[int, int]): Mapping `{template_node_idx: parent_node_idx}`.
        parent_unframed (Quiver): Unframed parent quiver carrying decorations.

    Returns:
        str: Global Kleinian slice name (`"A_k"`, `"B_k"`, `"C_k"`, `"D_k"`,
        `"E_k"`, `"F4"`, or `"G2"`).
    """
    t_decs: dict[int, str | None] = {
        t_i: parent_unframed.graph.nodes[q_i]["data"].decoration
        for t_i, q_i in t_to_q.items()
    }
    by_tag: dict[str, list[int]] = {}
    for t_i, tag in t_decs.items():
        if tag is not None:
            by_tag.setdefault(tag, []).append(t_i)
    if not any(len(v) >= 2 for v in by_tag.values()):
        return base_ade_name

    fam = base_ade_name[0]
    rk = int(base_ade_name[1:])

    if fam == "D" and rk >= 4:
        # Rank-1 external legs of D_k^(1)
        legs = [
            t_i
            for t_i in range(template.n)
            if template.graph.nodes[t_i]["data"].rank == 1
        ]
        if rk == 4:
            for grp in by_tag.values():
                leg_grp = [u for u in grp if u in legs]
                if len(leg_grp) >= 3:
                    folded = fold_quiver(template, [leg_grp[:3]])
                    if identify_elementary_slice(folded) == "g2":
                        return "G2"
        # Group legs by their adjacent rank-2 fork hub
        fork_groups: dict[int, list[int]] = {}
        for leg in legs:
            hubs = list(template.graph.neighbors(leg))
            if hubs:
                fork_groups.setdefault(hubs[0], []).append(leg)
        for pair in fork_groups.values():
            if (
                len(pair) == 2
                and t_decs[pair[0]] is not None
                and t_decs[pair[0]] == t_decs[pair[1]]
            ):
                folded = fold_quiver(template, [pair])
                if identify_elementary_slice(folded) == f"b{rk - 1}":
                    return f"C{rk - 1}"
        return base_ade_name

    if fam == "A" and rk >= 3 and rk % 2 == 1:
        # Cycle of length 2n = rk + 1: check reflection across opposite nodes
        n_half = (rk + 1) // 2
        cyc_len = rk + 1
        if rk == 3:
            for u in (0, 1):
                opp = (u + 2) % 4
                if t_decs[u] is not None and t_decs[u] == t_decs[opp]:
                    folded = fold_quiver(template, [[u, opp]])
                    if identify_elementary_slice(folded) == "c2":
                        return "C2"
            return base_ade_name
        for pivot in range(n_half):
            orbits = [
                [(pivot + d) % cyc_len, (pivot - d) % cyc_len]
                for d in range(1, n_half)
            ]
            if all(
                t_decs[a] is not None and t_decs[a] == t_decs[b]
                for a, b in orbits
            ):
                folded = fold_quiver(template, orbits)
                if identify_elementary_slice(folded) == f"c{n_half}":
                    return f"B{n_half}"
        return base_ade_name

    if base_ade_name == "E6":
        hub = next(
            t_i
            for t_i in range(template.n)
            if template.graph.nodes[t_i]["data"].rank == 3
        )
        arms: list[tuple[int, int]] = []
        for mid in sorted(template.graph.neighbors(hub)):
            tips = [
                nb
                for nb in template.graph.neighbors(mid)
                if nb != hub
            ]
            if len(tips) == 1:
                arms.append((mid, tips[0]))
        for idx_a in range(len(arms)):
            for idx_b in range(idx_a + 1, len(arms)):
                m1, p1 = arms[idx_a]
                m2, p2 = arms[idx_b]
                if (
                    t_decs[m1] is not None
                    and t_decs[m1] == t_decs[m2]
                    and t_decs[p1] is not None
                    and t_decs[p1] == t_decs[p2]
                ):
                    folded = fold_quiver(template, [[p1, p2], [m1, m2]])
                    if identify_elementary_slice(folded) == "f4":
                        return "F4"
        return base_ade_name

    return base_ade_name


def _decoration_automorphisms(quiver_unframed: Quiver) -> list[dict[int, int]]:
    """Compute automorphisms of `quiver_unframed` fixing undecorated nodes.

    Finds all graph automorphisms that preserve node ranks, self-loop counts,
    edge multiplicities, and decoration tags while fixing every node with
    `decoration is None`. These represent residual Weyl permutations of split
    gauge factors (`2409.16356`, Section 3.2).

    Args:
        quiver_unframed (Quiver): Unframed simply-laced unitary quiver.

    Returns:
        list[dict[int, int]]: Node permutation mappings `{u: g(u)}`.
    """
    has_dup_dec = False
    by_dec: dict[str, int] = {}
    for idx in quiver_unframed.graph.nodes():
        dec = quiver_unframed.graph.nodes[idx]["data"].decoration
        if dec is not None:
            by_dec[dec] = by_dec.get(dec, 0) + 1
            if by_dec[dec] >= 2:
                has_dup_dec = True
    if not has_dup_dec:
        return [{u: u for u in quiver_unframed.graph.nodes()}]

    g_nx = nx.Graph()
    for u in sorted(quiver_unframed.graph.nodes()):
        nd = quiver_unframed.graph.nodes[u]["data"]
        l_w = (
            quiver_unframed.graph.edges[u, u].get("weight", 1)
            if quiver_unframed.graph.has_edge(u, u)
            else 0
        )
        pin = u if nd.decoration is None else -1
        g_nx.add_node(
            u,
            key=(nd.rank, nd.decoration, l_w, pin),
        )
    for u, v, data in quiver_unframed.graph.edges(data=True):
        if u != v:
            g_nx.add_edge(u, v, weight=data.get("weight", 1))

    matcher = nx.isomorphism.GraphMatcher(
        g_nx,
        g_nx,
        node_match=lambda a, b: a["key"] == b["key"],
        edge_match=lambda a, b: a["weight"] == b["weight"],
    )
    return list(matcher.isomorphisms_iter())


def _slice_matches_filter(
    slice_name: str,
    algebra: str | list[str] | None,
) -> bool:
    """Check whether a Higgs-branch slice label passes an optional filter.

    Args:
        slice_name (str): Candidate slice label (e.g. `"a3"`, `"A2"`, `"C2"`,
            `"m"`, `"2A1"`).
        algebra (str | list[str] | None): Optional user filter string or list.

    Returns:
        bool: `True` if `slice_name` matches `algebra`.
    """
    if algebra is None:
        return True
    tokens = [algebra] if isinstance(algebra, str) else list(algebra)
    stripped = re.sub(r"^\d+", "", slice_name.strip())
    norm_s = _normalize_slice_token(stripped)
    canon_s = _canonical_slice_algebra(stripped)
    for tok in tokens:
        t_clean = tok.strip()
        if t_clean == slice_name or t_clean.replace("_", "") == slice_name:
            return True
        if len(t_clean) == 1 and stripped.upper().startswith(t_clean.upper()):
            return True
        if _normalize_slice_token(t_clean) == norm_s:
            return True
        if _canonical_slice_algebra(t_clean) == canon_s:
            return True
    return False


def _find_higgs_match_by_name(
    matches: Iterable[SubtractionMatch],
    query: str,
) -> SubtractionMatch:
    """Locate a `SubtractionMatch` by slice name with case-sensitive priority.

    Distinguishes lowercase minimal nilpotent orbit closures (`"a3"`, `"c2"`)
    from uppercase Kleinian surface singularities (`"A3"`, `"C2"`) before
    falling back to case-insensitive / alias matching (`"c1" -> "A1"`,
    `"m1" -> "m"`).

    Args:
        matches (Iterable[SubtractionMatch]): Candidate Higgs matches.
        query (str): Target slice name string.

    Returns:
        SubtractionMatch: First matching `SubtractionMatch`.

    Raises:
        ValueError: If no match corresponds to `query`.
    """
    match_list = list(matches)
    q_raw = query.strip()
    q_no_us = q_raw.replace("_", "")
    aliases = {
        "a1": "A1",
        "c1": "A1",
        "A1^(1)": "A1",
        "m1": "m",
    }
    q_alias = aliases.get(q_no_us, q_no_us)

    for m in match_list:
        m_no_us = m.name.strip().replace("_", "")
        if m.name.strip() == q_raw or m_no_us in (q_no_us, q_alias):
            return m

    return _find_match_by_name(match_list, query)


class HiggsBranchSubtraction(BaseDeformer):
    """Engine for direct Higgs-branch quiver subtraction on unitary quivers.

    Implements Local Rules 1--3 (adjoint splitting, multi-edge bifundamental
    Higgsing, and affine ADE Higgsing) together with global decoration
    inheritance, monodromy folding (`C_n`, `B_n`, `F_4`, `G_2`, `a_g+`), and
    Weyl-orbit cone unions following Bennett et al. (`arXiv:2409.16356`).
    """

    def __init__(
        self,
        quiver: Quiver | str,
        rebalancing_mode: str = "unitary",
        *,
        warn: bool = True,
    ) -> None:
        """Initialize `HiggsBranchSubtraction` on a unitary quiver.

        Args:
            quiver (Quiver | str): Input unitary `Quiver` instance or quiver
                specification string.
            rebalancing_mode (str, optional): Rebalancing convention label.
                Defaults to `"unitary"`.
            warn (bool, optional): Whether to emit diagnostic warnings.
                Defaults to `True`.
        """
        coerced = _coerce_unitary_quiver(quiver)
        super().__init__(coerced, rebalancing_mode=rebalancing_mode, warn=warn)

    def _iter_raw_candidates(
        self,
        unf_q: Quiver,
        unf_to_orig: dict[int, int],
        gauge_to_flavors: dict[int, list[int]],
        cb_idx: int | None,
        *,
        rank_limit: int | None,
        keep_connected: bool,
        keep_free_loops: bool,
        should_reframe: bool,
    ) -> Generator[dict[str, Any]]:
        """Yield raw un-grouped Higgs-branch transition candidates on `unf_q`.

        Args:
            unf_q (Quiver): Unframed simply-laced unitary quiver.
            unf_to_orig (dict[int, int]): Map `{unf_gauge_idx: orig_node_idx}`.
            gauge_to_flavors (dict[int, list[int]]): Map from unframed gauge
                indices to attached original flavor node indices.
            cb_idx (int | None): Crawley-Boevey `U(1)` node index in `unf_q`,
                or `None` if `self.quiver` was unframed.
            rank_limit (int | None): Optional maximum ADE template rank.
            keep_connected (bool): If `True`, discard disconnected results.
            keep_free_loops (bool): If `True`, keep free `U(1)` self-loops.
            should_reframe (bool): Whether to re-frame child quivers.

        Yields:
            dict[str, Any]: Candidate transition dictionary.
        """
        n_unf = unf_q.n
        if n_unf == 0:
            return

        base_nodes = [
            copy.deepcopy(unf_q.graph.nodes[i]["data"]) for i in range(n_unf)
        ]
        base_edges: dict[tuple[int, int], int] = {}
        base_loops: dict[int, int] = {}
        for u, v, data in unf_q.graph.edges(data=True):
            w = int(data.get("weight", 1))
            if u == v:
                base_loops[u] = w
            else:
                lo, hi = (u, v) if u < v else (v, u)
                base_edges[(lo, hi)] = w

        base_hulls: list[dict[str, Any]] = [
            copy.deepcopy(grp)
            for grp in unf_q.graph.graph.get("decoration_groups", [])
        ]
        all_tags: list[str | None] = [nd.decoration for nd in base_nodes] + [
            str(grp.get("id")) for grp in base_hulls if grp.get("id")
        ]

        def resolve_contracted_decoration(
            sub_vertices: tuple[int, ...],
            surv_ranks: Sequence[int],
        ) -> tuple[str | None, list[dict[str, Any]]]:
            """Determine `(w_decoration, updated_hulls)` for Rule 2 / Rule 3.

            Args:
                sub_vertices (tuple[int, ...]): Sorted matched vertex indices.
                surv_ranks (Sequence[int]): Post-subtraction ranks on `unf_q`.

            Returns:
                tuple[str | None, list[dict[str, Any]]]: Decoration tag for the
                contracted `U(m)` node and updated hull decoration groups.
            """
            hulls_cp = copy.deepcopy(base_hulls)
            matched_hull_id: str | None = None
            for grp in hulls_cp:
                if tuple(sorted(grp.get("nodes", ()))) == sub_vertices:
                    matched_hull_id = str(grp["id"])
                    break

            all_survive = all(surv_ranks[u] > 0 for u in sub_vertices)
            if matched_hull_id is not None:
                return matched_hull_id, hulls_cp

            non_none_decs = sorted(
                {
                    str(base_nodes[u].decoration)
                    for u in sub_vertices
                    if base_nodes[u].decoration is not None
                }
            )
            has_unmatched_none = any(
                base_nodes[u].decoration is None for u in sub_vertices
            )
            if len(non_none_decs) == 1 and not has_unmatched_none:
                w_dec: str | None = non_none_decs[0]
            elif len(non_none_decs) >= 2 and not has_unmatched_none:
                w_dec = "+".join(non_none_decs)
            elif all_survive:
                w_dec = _next_decoration_tag(all_tags)
                hulls_cp.append({"id": w_dec, "nodes": sub_vertices})
            else:
                w_dec = None
            return w_dec, hulls_cp

        def build_parent_subquiver(
            unf_subset: Sequence[int],
            unf_to_t: dict[int, int],
        ) -> SubQuiver:
            """Map an unframed vertex subset back to `self.quiver`.

            Args:
                unf_subset (Sequence[int]): Matched vertices in `unf_q`.
                unf_to_t (dict[int, int]): Template mapping `{unf_u: t_u}`.

            Returns:
                SubQuiver: Induced `SubQuiver` on `self.quiver`.
            """
            orig_ids: list[int] = []
            orig_map: dict[int, int] = {}
            has_cb = cb_idx is not None and cb_idx in unf_subset
            matched_gauges = [u for u in unf_subset if u in unf_to_orig]
            for u in matched_gauges:
                orig_u = unf_to_orig[u]
                if orig_u not in orig_ids:
                    orig_ids.append(orig_u)
                orig_map[orig_u] = unf_to_t[u]
            if has_cb and cb_idx is not None:
                cb_t = unf_to_t[cb_idx]
                added_fl = False
                for u in matched_gauges:
                    for fl_orig in gauge_to_flavors.get(u, []):
                        if fl_orig not in orig_ids:
                            orig_ids.append(fl_orig)
                        if not added_fl:
                            orig_map[fl_orig] = cb_t
                            added_fl = True
            orig_ids.sort()
            sub_g = self.quiver.graph.subgraph(orig_ids).copy()
            sub = SubQuiver(self.quiver, orig_ids, sub_g)
            sub.mapping = orig_map
            return sub

        # 1. Local Rule 1: Adjoint Higgsing U(n) -> U(n - m) x U(m)
        for v_idx in range(n_unf):
            n_rank = base_nodes[v_idx].rank
            g_loops = base_loops.get(v_idx, 0)
            if n_rank < 2 or g_loops < 1:
                continue
            for m_val in range(1, n_rank // 2 + 1):
                if n_rank == 2 * m_val:
                    s_name = "A1" if g_loops == 1 else f"c{g_loops}"
                else:
                    s_name = "m" if g_loops == 1 else f"m_{g_loops}"

                new_nodes = copy.deepcopy(base_nodes)
                new_edges = dict(base_edges)
                new_loops = dict(base_loops)

                dec_tag = new_nodes[v_idx].decoration
                if dec_tag is None:
                    dec_tag = _next_decoration_tag(all_tags)
                new_nodes[v_idx].rank = n_rank - m_val
                new_nodes[v_idx].decoration = dec_tag

                split_idx = len(new_nodes)
                new_nodes.append(
                    QuiverNode(
                        rank=m_val,
                        algebra="U",
                        is_flavor=False,
                        decoration=dec_tag,
                    )
                )
                new_loops[v_idx] = g_loops
                new_loops[split_idx] = g_loops
                if 2 * g_loops - 2 > 0:
                    new_edges[(v_idx, split_idx)] = 2 * g_loops - 2

                for bg in range(n_unf):
                    if bg == v_idx:
                        continue
                    lo, hi = (bg, v_idx) if bg < v_idx else (v_idx, bg)
                    ext_w = base_edges.get((lo, hi), 0)
                    if ext_w > 0:
                        new_edges[(bg, split_idx)] = ext_w

                child_q = _finalize_higgs_child(
                    new_nodes,
                    new_edges,
                    new_loops,
                    cb_candidate=cb_idx,
                    should_reframe=should_reframe,
                    keep_free_loops=keep_free_loops,
                    free_hypers=unf_q.free_hypers,
                    hull_groups=base_hulls,
                )
                if keep_connected and child_q.n > 0 and child_q.ncc > 1:
                    continue

                tmpl_r1 = Quiver(
                    [QuiverNode(rank=1)], [(0, 0, g_loops)]
                )
                sub_r1 = build_parent_subquiver([v_idx], {v_idx: 0})
                yield {
                    "rule": 1,
                    "base_name": s_name,
                    "m": m_val,
                    "unf_sig": ((v_idx, m_val),),
                    "unf_nodes": (v_idx,),
                    "subquiver": sub_r1,
                    "template": tmpl_r1,
                    "child": child_q,
                }

        # 2. Local Rule 2: Multi-edge Bifundamental Higgsing (g >= 2; g == 1
        # is A1^(1) and is handled identically by Rule 3 without duplication)
        for (u_a, u_b), mult_ab in sorted(base_edges.items()):
            if mult_ab < 3:
                continue
            g_val = mult_ab - 1
            n_a = base_nodes[u_a].rank
            n_b = base_nodes[u_b].rank
            n_max = min(n_a, n_b)
            if n_max < 1:
                continue
            k_a = base_loops.get(u_a, 0)
            k_b = base_loops.get(u_b, 0)
            if (k_a > 0 and n_a > n_max) or (k_b > 0 and n_b > n_max):
                continue
            m_values = (
                [n_max] if (k_a > 0 or k_b > 0) else list(range(1, n_max + 1))
            )

            dec_a = base_nodes[u_a].decoration
            dec_b = base_nodes[u_b].decoration
            same_non_none = dec_a is not None and dec_a == dec_b
            s_name = f"a{g_val}+" if same_non_none else f"a{g_val}"

            for m_val in m_values:
                new_nodes = copy.deepcopy(base_nodes)
                new_edges = dict(base_edges)
                new_loops = dict(base_loops)

                new_nodes[u_a].rank = n_a - m_val
                new_nodes[u_b].rank = n_b - m_val
                w_dec, next_hulls = resolve_contracted_decoration(
                    (u_a, u_b), [nd.rank for nd in new_nodes]
                )

                w_idx = len(new_nodes)
                new_nodes.append(
                    QuiverNode(
                        rank=m_val,
                        algebra="U",
                        is_flavor=False,
                        decoration=w_dec,
                    )
                )
                new_loops[w_idx] = g_val + k_a + k_b
                if g_val - 1 > 0:
                    if new_nodes[u_a].rank > 0:
                        new_edges[(u_a, w_idx)] = g_val - 1
                    if new_nodes[u_b].rank > 0:
                        new_edges[(u_b, w_idx)] = g_val - 1

                for bg in range(n_unf):
                    if bg in (u_a, u_b):
                        continue
                    lo_a, hi_a = (bg, u_a) if bg < u_a else (u_a, bg)
                    lo_b, hi_b = (bg, u_b) if bg < u_b else (u_b, bg)
                    inh_w = base_edges.get((lo_a, hi_a), 0) + base_edges.get(
                        (lo_b, hi_b), 0
                    )
                    if inh_w > 0:
                        new_edges[(bg, w_idx)] = inh_w

                cb_cand: int | None = cb_idx
                if (
                    cb_idx in (u_a, u_b)
                    and new_nodes[cb_idx].rank == 0
                    and m_val == 1
                ):
                    cb_cand = w_idx

                child_q = _finalize_higgs_child(
                    new_nodes,
                    new_edges,
                    new_loops,
                    cb_candidate=cb_cand,
                    should_reframe=should_reframe,
                    keep_free_loops=keep_free_loops,
                    free_hypers=unf_q.free_hypers,
                    hull_groups=next_hulls,
                )
                if keep_connected and child_q.n > 0 and child_q.ncc > 1:
                    continue

                tmpl_r2 = Quiver(
                    [QuiverNode(rank=1), QuiverNode(rank=1)],
                    [(0, 1, mult_ab)],
                )
                sub_r2 = build_parent_subquiver(
                    [u_a, u_b], {u_a: 0, u_b: 1}
                )
                yield {
                    "rule": 2,
                    "base_name": s_name,
                    "m": m_val,
                    "unf_sig": ((u_a, m_val), (u_b, m_val)),
                    "unf_nodes": (u_a, u_b),
                    "subquiver": sub_r2,
                    "template": tmpl_r2,
                    "child": child_q,
                }

        # 3. Local Rule 3: Affine ADE Higgsing (A_k^(1) k >= 1, D_k^(1) k >= 4,
        # E_6^(1), E_7^(1), E_8^(1))
        eff_limit = (
            max(8, n_unf) if rank_limit is None else max(1, int(rank_limit))
        )
        ade_templates: list[tuple[str, Quiver]] = []
        for r_a in range(1, min(eff_limit, max(1, n_unf - 1)) + 1):
            ade_templates.append((f"A{r_a}", AffineDynkinQuivers.get_an(r_a)))
        for r_d in range(4, min(eff_limit, max(0, n_unf - 1)) + 1):
            d_q = AffineDynkinQuivers.get_dn(r_d)
            if d_q is not None:
                ade_templates.append((f"D{r_d}", d_q))
        if eff_limit >= 6 and n_unf >= 7:
            ade_templates.append(("E6", AffineDynkinQuivers.get_e6()))
        if eff_limit >= 7 and n_unf >= 8:
            ade_templates.append(("E7", AffineDynkinQuivers.get_e7()))
        if eff_limit >= 8 and n_unf >= 9:
            ade_templates.append(("E8", AffineDynkinQuivers.get_e8()))

        if not ade_templates:
            return

        # Build clean loop-free graph of unf_q for induced ADE matching
        clean_g = nx.Graph()
        for u in range(n_unf):
            clean_g.add_node(u)
        for (u, v), mult in base_edges.items():
            clean_g.add_edge(u, v, weight=mult)

        templates_by_sig: dict[
            tuple[int, int, tuple[int, ...]], list[tuple[str, Quiver]]
        ] = {}
        min_tn = n_unf + 1
        max_tn = 0
        for b_name, t_q in ade_templates:
            tn = t_q.n
            if tn > n_unf:
                continue
            min_tn = min(min_tn, tn)
            max_tn = max(max_tn, tn)
            deg_sig = tuple(sorted(d for _, d in t_q.graph.degree()))
            t_sig = (tn, t_q.graph.number_of_edges(), deg_sig)
            templates_by_sig.setdefault(t_sig, []).append((b_name, t_q))

        if not templates_by_sig or min_tn > max_tn:
            return

        seen_r3_sigs: set[tuple[str, tuple[tuple[int, int], ...]]] = set()
        visited_subsets: set[frozenset[int]] = {
            frozenset([u]) for u in range(n_unf)
        }
        current_layer: list[frozenset[int]] = [
            frozenset([u]) for u in range(n_unf)
        ]

        size = 1
        while size <= max_tn and current_layer:
            next_layer: list[frozenset[int]] = []
            for subset in current_layer:
                if size >= min_tn:
                    sub_view = clean_g.subgraph(subset)
                    sub_sig = (
                        size,
                        sub_view.number_of_edges(),
                        tuple(sorted(d for _, d in sub_view.degree())),
                    )
                    cand_tmpls = templates_by_sig.get(sub_sig)
                    if cand_tmpls:
                        for b_name, t_q in cand_tmpls:
                            t_nx = nx.Graph()
                            for t_u in range(t_q.n):
                                t_nx.add_node(t_u)
                            for tu, tv, td in t_q.graph.edges(data=True):
                                t_nx.add_edge(
                                    tu, tv, weight=int(td.get("weight", 1))
                                )
                            gm = nx.isomorphism.GraphMatcher(
                                sub_view,
                                t_nx,
                                edge_match=lambda a, b: (
                                    a["weight"] == b["weight"]
                                ),
                            )
                            for q_to_t in gm.isomorphisms_iter():
                                n_max = min(
                                    base_nodes[q_u].rank
                                    // t_q.graph.nodes[t_u]["data"].rank
                                    for q_u, t_u in q_to_t.items()
                                )
                                if n_max < 1:
                                    continue

                                rank_sig = tuple(
                                    sorted(
                                        (
                                            q_u,
                                            t_q.graph.nodes[t_u]["data"].rank,
                                        )
                                        for q_u, t_u in q_to_t.items()
                                    )
                                )
                                dedup_key = (b_name, rank_sig)
                                if dedup_key in seen_r3_sigs:
                                    continue
                                seen_r3_sigs.add(dedup_key)

                                loop_ok = True
                                has_loop = False
                                total_inh_loops = 0
                                for q_u, t_u in q_to_t.items():
                                    k_u = base_loops.get(q_u, 0)
                                    if k_u > 0:
                                        has_loop = True
                                        total_inh_loops += k_u
                                        h_u = t_q.graph.nodes[t_u][
                                            "data"
                                        ].rank
                                        if (
                                            h_u > 1
                                            or base_nodes[q_u].rank != n_max
                                        ):
                                            loop_ok = False
                                            break
                                if not loop_ok:
                                    continue

                                t_to_q = {
                                    t_u: q_u for q_u, t_u in q_to_t.items()
                                }
                                resolved_name = _resolve_ade_monodromy_slice(
                                    b_name, t_q, t_to_q, unf_q
                                )
                                m_values = (
                                    [n_max]
                                    if has_loop
                                    else list(range(1, n_max + 1))
                                )

                                for m_val in m_values:
                                    new_nodes = copy.deepcopy(base_nodes)
                                    new_edges = dict(base_edges)
                                    new_loops = dict(base_loops)

                                    for q_u, t_u in q_to_t.items():
                                        h_u = t_q.graph.nodes[t_u][
                                            "data"
                                        ].rank
                                        new_nodes[q_u].rank -= m_val * h_u

                                    w_dec, next_hulls = (
                                        resolve_contracted_decoration(
                                            tuple(sorted(subset)),
                                            [nd.rank for nd in new_nodes],
                                        )
                                    )

                                    w_idx = len(new_nodes)
                                    new_nodes.append(
                                        QuiverNode(
                                            rank=m_val,
                                            algebra="U",
                                            is_flavor=False,
                                            decoration=w_dec,
                                        )
                                    )
                                    new_loops[w_idx] = 1 + total_inh_loops

                                    for bg in range(n_unf):
                                        if bg in subset:
                                            continue
                                        inh_w = 0
                                        for q_u, t_u in q_to_t.items():
                                            lo, hi = (
                                                (bg, q_u)
                                                if bg < q_u
                                                else (q_u, bg)
                                            )
                                            e_w = base_edges.get((lo, hi), 0)
                                            if e_w > 0:
                                                h_u = t_q.graph.nodes[t_u][
                                                    "data"
                                                ].rank
                                                inh_w += e_w * h_u
                                        if inh_w > 0:
                                            new_edges[(bg, w_idx)] = inh_w

                                    cb_cand = cb_idx
                                    if (
                                        cb_idx is not None
                                        and cb_idx in subset
                                        and new_nodes[cb_idx].rank == 0
                                        and m_val == 1
                                    ):
                                        cb_cand = w_idx

                                    child_q = _finalize_higgs_child(
                                        new_nodes,
                                        new_edges,
                                        new_loops,
                                        cb_candidate=cb_cand,
                                        should_reframe=should_reframe,
                                        keep_free_loops=keep_free_loops,
                                        free_hypers=unf_q.free_hypers,
                                        hull_groups=next_hulls,
                                    )
                                    if (
                                        keep_connected
                                        and child_q.n > 0
                                        and child_q.ncc > 1
                                    ):
                                        continue

                                    sub_r3 = build_parent_subquiver(
                                        sorted(subset), q_to_t
                                    )
                                    sub_sig_m = tuple(
                                        (q_u, m_val * h_u)
                                        for q_u, h_u in rank_sig
                                    )
                                    yield {
                                        "rule": 3,
                                        "base_name": resolved_name,
                                        "m": m_val,
                                        "unf_sig": sub_sig_m,
                                        "unf_nodes": tuple(sorted(subset)),
                                        "subquiver": sub_r3,
                                        "template": t_q,
                                        "child": child_q,
                                    }

                if size < max_tn:
                    expansions: set[int] = set()
                    for u in subset:
                        for nb in clean_g.neighbors(u):
                            if nb not in subset:
                                expansions.add(nb)
                    for nb in expansions:
                        nf = subset | {nb}
                        if nf not in visited_subsets:
                            visited_subsets.add(nf)
                            next_layer.append(nf)
            current_layer = next_layer
            size += 1

    def find_subtractions(
        self,
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        *,
        keep_free_loops: bool = False,
        reframe: bool | None = None,
    ) -> SubtractionMatchList:
        """Find all minimal Higgs-branch subtractions on `self.quiver`.

        Args:
            rank_limit (int | None, optional): Maximum affine ADE rank to scan
                in Rule 3 (`None` scales automatically with `self.quiver.n`).
                Defaults to `None`.
            algebra (str | list[str] | None, optional): Optional slice or
                algebra filter (e.g. `"a3"`, `"A2"`, `"C2"`, `"m"`). Defaults
                to `None`.
            keep_connected (bool, optional): If `True`, retain only transitions
                whose residual quiver is connected (or empty). Defaults to
                `False`.
            keep_free_loops (bool, optional): If `True`, retain decoupled free
                `U(1)` adjoint loops on residual quivers; if `False`, strip
                free `U(1)` loops so `child.dim_hb` reflects the residual
                singular Higgs branch (`delta_hb == dim_H(slice)`). Defaults
                to `False`.
            reframe (bool | None, optional): Whether to restore flavor framing
                from the Crawley-Boevey `U(1)` node (`None` re-frames if and
                only if `self.quiver` was framed). Defaults to `None`.

        Returns:
            SubtractionMatchList: List of valid `SubtractionMatch` transitions
            (`mode="higgs_subtract"`).
        """
        if self.quiver.n == 0:
            return SubtractionMatchList()
        if _dim_hb(self.quiver, warn=False) is None:
            return SubtractionMatchList()

        unframed_info = _unframe_simply_laced_unitary(self.quiver)
        if unframed_info is None:
            return SubtractionMatchList()
        unf_q, unf_to_orig, gauge_to_flavors, cb_idx = unframed_info

        was_framed = any(nd.is_flavor for nd in self.quiver.nodes)
        should_reframe = was_framed if reframe is None else bool(reframe)

        raw_list = list(
            self._iter_raw_candidates(
                unf_q,
                unf_to_orig,
                gauge_to_flavors,
                cb_idx,
                rank_limit=rank_limit,
                keep_connected=keep_connected,
                keep_free_loops=keep_free_loops,
                should_reframe=should_reframe,
            )
        )
        if not raw_list:
            return SubtractionMatchList()

        # Collapse candidates related by decoration-only automorphisms into
        # union transitions `k * slice` (`2409.16356`, Section 3.2 bullet 2)
        dec_auts = _decoration_automorphisms(unf_q)
        grouped_matches: list[SubtractionMatch] = []
        used_indices: set[int] = set()

        for idx, cand in enumerate(raw_list):
            if idx in used_indices:
                continue
            orbit_sigs = {
                tuple(sorted((perm[u], rk_d) for u, rk_d in cand["unf_sig"]))
                for perm in dec_auts
            }
            orbit_members = [idx]
            used_indices.add(idx)
            for jdx in range(idx + 1, len(raw_list)):
                if jdx in used_indices:
                    continue
                other = raw_list[jdx]
                if (
                    other["rule"] == cand["rule"]
                    and other["base_name"] == cand["base_name"]
                    and other["m"] == cand["m"]
                    and other["unf_sig"] in orbit_sigs
                ):
                    orbit_members.append(jdx)
                    used_indices.add(jdx)

            k_union = len(orbit_members)
            final_name = (
                f"{k_union}{cand['base_name']}"
                if k_union > 1
                else cand["base_name"]
            )
            if not _slice_matches_filter(final_name, algebra):
                continue

            sub_arg: Any = (
                [raw_list[m_i]["subquiver"] for m_i in orbit_members]
                if k_union > 1
                else cand["subquiver"]
            )
            grouped_matches.append(
                SubtractionMatch(
                    (final_name, sub_arg, cand["template"]),
                    mode="higgs_subtract",
                    deformer=self,
                    multiplicity=int(cand["m"]),
                    result=cand["child"],
                )
            )

        return SubtractionMatchList(grouped_matches)

    def apply_subtraction(
        self,
        target: SubtractionMatch | str | int,
        *,
        rank_limit: int | None = None,
        keep_connected: bool = False,
        keep_free_loops: bool = False,
        reframe: bool | None = None,
    ) -> Quiver:
        """Apply a Higgs-branch subtraction transition and return the child.

        Args:
            target (SubtractionMatch | str | int): `SubtractionMatch` object,
                slice name (e.g. `"a3"`, `"A1"`, `"C2"`), or 0-based match
                index.
            rank_limit (int | None, optional): Maximum affine ADE rank scanned
                when resolving `target`. Defaults to `None`.
            keep_connected (bool, optional): Connectivity filter when resolving
                `target`. Defaults to `False`.
            keep_free_loops (bool, optional): Whether to retain free `U(1)`
                adjoint self-loops on the child quiver. Defaults to `False`.
            reframe (bool | None, optional): Whether to re-frame the residual
                quiver (`None` preserves parent framing mode). Defaults to
                `None`.

        Returns:
            Quiver: Resulting child electric `Quiver`.

        Raises:
            TypeError: If `target` has an unsupported type.
            ValueError: If no Higgs-branch subtraction matches `target`.
            IndexError: If `target` is an out-of-range integer index.
        """
        if isinstance(target, SubtractionMatch):
            if (
                target._deformer is self
                and target._result is not None
                and not keep_free_loops
                and reframe is None
                and not keep_connected
            ):
                return target._result
            matches = self.find_subtractions(
                rank_limit=rank_limit,
                keep_connected=keep_connected,
                keep_free_loops=keep_free_loops,
                reframe=reframe,
            )
            for cand in matches:
                if (
                    cand.name == target.name
                    and cand.nodes == target.nodes
                    and cand.multiplicity == target.multiplicity
                ):
                    res = cand.result
                    if res is not None:
                        return res
            matched = _find_higgs_match_by_name(matches, target.name)
            res = matched.result
            if res is None:
                raise ValueError(
                    f"Failed to evaluate Higgs subtraction {target.name!r}."
                )
            return res

        if isinstance(target, int) and not isinstance(target, bool):
            matches = self.find_subtractions(
                rank_limit=rank_limit,
                keep_connected=keep_connected,
                keep_free_loops=keep_free_loops,
                reframe=reframe,
            )
            res = matches[target].result
            if res is None:
                raise ValueError(
                    f"Failed to evaluate Higgs subtraction at index {target}."
                )
            return res

        if isinstance(target, str):
            matches = self.find_subtractions(
                rank_limit=rank_limit,
                keep_connected=keep_connected,
                keep_free_loops=keep_free_loops,
                reframe=reframe,
            )
            matched = _find_higgs_match_by_name(matches, target)
            res = matched.result
            if res is None:
                raise ValueError(
                    f"Failed to evaluate Higgs subtraction {target!r}."
                )
            return res

        raise TypeError(
            f"Unsupported Higgs subtraction target of type "
            f"{type(target).__name__}: {target!r}."
        )


def available_higgs_subtractions(
    quiver: Quiver | str,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    keep_free_loops: bool = False,
    reframe: bool | None = None,
    warn: bool = True,
) -> SubtractionMatchList:
    """Return all minimal Higgs-branch subtractions on a unitary `quiver`.

    Args:
        quiver (Quiver | str): Parent unitary quiver or quiver string.
        rank_limit (int | None, optional): Maximum affine ADE rank scanned in
            Rule 3. Defaults to `None`.
        algebra (str | list[str] | None, optional): Optional slice filter.
            Defaults to `None`.
        keep_connected (bool, optional): If `True`, retain only connected (or
            empty) residual quivers. Defaults to `False`.
        keep_free_loops (bool, optional): If `True`, keep decoupled free `U(1)`
            adjoint loops on residual quivers. Defaults to `False`.
        reframe (bool | None, optional): Framing restoration override (`None`
            matches the input framing style). Defaults to `None`.
        warn (bool, optional): Whether to emit diagnostic warnings. Defaults
            to `True`.

    Returns:
        SubtractionMatchList: List of `SubtractionMatch` items with
        `mode="higgs_subtract"`.
    """
    engine = HiggsBranchSubtraction(quiver, warn=warn)
    return engine.find_subtractions(
        rank_limit=rank_limit,
        algebra=algebra,
        keep_connected=keep_connected,
        keep_free_loops=keep_free_loops,
        reframe=reframe,
    )


def higgs_subtract(
    quiver: Quiver | str,
    target: SubtractionMatch | str | int | None = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    keep_free_loops: bool = False,
    reframe: bool | None = None,
    warn: bool = True,
) -> Quiver | list[tuple[str, Quiver]]:
    """Perform a direct Higgs-branch subtraction on a unitary `quiver`.

    Args:
        quiver (Quiver | str): Parent unitary quiver or quiver string.
        target (SubtractionMatch | str | int | None, optional): Specific slice
            name (e.g. `"a3"`, `"A2"`, `"C2"`), match index, or
            `SubtractionMatch`. When `None`, evaluates all available
            `(slice_name, child_quiver)` pairs. Defaults to `None`.
        rank_limit (int | None, optional): Maximum affine ADE rank scanned in
            Rule 3. Defaults to `None`.
        algebra (str | list[str] | None, optional): Optional slice filter when
            `target` is `None`. Defaults to `None`.
        keep_connected (bool, optional): If `True`, retain only connected (or
            empty) residual quivers. Defaults to `False`.
        keep_free_loops (bool, optional): If `True`, retain free `U(1)` adjoint
            loops on residual quivers. Defaults to `False`.
        reframe (bool | None, optional): Framing restoration override. Defaults
            to `None`.
        warn (bool, optional): Whether to emit diagnostic warnings. Defaults
            to `True`.

    Returns:
        Quiver | list[tuple[str, Quiver]]: Single residual `Quiver` when
        `target` is specified, or list of `(slice_name, child_quiver)` pairs
        when `target` is `None`.
    """
    engine = HiggsBranchSubtraction(quiver, warn=warn)
    if target is None:
        matches = engine.find_subtractions(
            rank_limit=rank_limit,
            algebra=algebra,
            keep_connected=keep_connected,
            keep_free_loops=keep_free_loops,
            reframe=reframe,
        )
        return [
            (m.name, m.result)
            for m in matches
            if m.result is not None
        ]
    return engine.apply_subtraction(
        target,
        rank_limit=rank_limit,
        keep_connected=keep_connected,
        keep_free_loops=keep_free_loops,
        reframe=reframe,
    )


def _kleinian_weyl_info(token: str) -> tuple[str, str, int] | None:
    """Parse a codimension-1 Kleinian surface token into Weyl group data.

    Maps normal codimension-1 surface singularities (`A_k`, `B_k`, `C_k`,
    `D_k`, `E_{6,7,8}`, `F_4`, `G_2`, plus `a_1` / `c_1` / `A_1^(1)`) to
    `(canonical_slice, weyl_group_label, weyl_group_order)`. Non-surface slices
    (`a_{k>=2}`, `b_k`, `c_{k>=2}`, `d_k`, `e_k`, `f_4`, `g_2`, `m_g`) and
    multi-cone unions (`2A1`) return `None`.

    Args:
        token (str): Candidate slice name string.

    Returns:
        tuple[str, str, int] | None: `(slice_name, weyl_label, order)` for a
        normal codimension-1 Kleinian surface slice, else `None`.
    """
    s = token.strip()
    if s in ("A1^(1)", "a1", "a_1", "c1", "c_1"):
        return ("A1", "S2", 2)
    if "^(" in s or s.endswith("+"):
        return None
    m = _KLEINIAN_SLICE_RE.match(s)
    if m is None:
        return None
    mult_prefix, letter, rk_str = m.group(1), m.group(2), m.group(3)
    if mult_prefix is not None and int(mult_prefix) != 1:
        return None
    if not letter.isupper():
        return None
    rk = int(rk_str)
    if letter == "A" and rk >= 1:
        return (f"A{rk}", f"S{rk + 1}", math.factorial(rk + 1))
    if letter in ("B", "C") and rk >= 1:
        if rk == 1:
            return ("A1", "S2", 2)
        return (
            f"{letter}{rk}",
            f"Z2^{rk} : S{rk}",
            (2**rk) * math.factorial(rk),
        )
    if letter == "D" and rk >= 3:
        if rk == 3:
            return ("A3", "S4", 24)
        return (
            f"D{rk}",
            f"Z2^{rk - 1} : S{rk}",
            (2 ** (rk - 1)) * math.factorial(rk),
        )
    if letter == "G" and rk == 2:
        return ("G2", "D6", 12)
    if letter == "F" and rk == 4:
        return ("F4", "W(F4)", 1152)
    if letter == "E" and rk in (6, 7, 8):
        orders = {6: 51840, 7: 2903040, 8: 696729600}
        return (f"E{rk}", f"W(E{rk})", orders[rk])
    return None


def _combine_lineage(
    weighted_lineages: Sequence[tuple[tuple[tuple[int, int], ...], int]],
) -> tuple[tuple[int, int], ...]:
    """Combine node lineages with positive integer dual-Coxeter weights.

    Args:
        weighted_lineages (Sequence[tuple[tuple[tuple[int, int], ...], int]]):
            Pairs `(node_lineage, weight)` being contracted into a new node.

    Returns:
        tuple[tuple[int, int], ...]: Sorted canonical `(orig_node, coeff)`
        lineage tuple.
    """
    acc: dict[int, int] = {}
    for lin, mult in weighted_lineages:
        for orig_u, coeff in lin:
            acc[orig_u] = acc.get(orig_u, 0) + coeff * mult
    return tuple(sorted((u, c) for u, c in acc.items() if c > 0))


def _top_higgs_kleinian_slices(
    quiver: Quiver,
    *,
    rank_limit: int | None = None,
) -> list[str]:
    """Extract all codimension-1 Kleinian slices at the top of the Higgs Hasse.

    Tracks the conjugacy class of the unbroken gauge subgroup via node lineages
    on the unframed quiver so distinct commuting factors (such as `A_1 x A_1`)
    retain distinct penultimate leaves while different ordering paths to the
    same unbroken subgroup merge cleanly.

    Args:
        quiver (Quiver): Unitary electric `Quiver` instance.
        rank_limit (int | None, optional): Maximum affine ADE rank scanned in
            Rule 3. Defaults to `None`.

    Returns:
        list[str]: Ordered list of codimension-1 Kleinian slice labels.
    """
    if quiver.n == 0 or _dim_hb(quiver, warn=False) is None:
        return []
    unf_info = _unframe_simply_laced_unitary(quiver)
    if unf_info is None:
        return []
    root_unf, _, _, _ = unf_info
    if root_unf.n == 0:
        return []

    init_lineages: tuple[tuple[tuple[int, int], ...], ...] = tuple(
        ((u, 1),) for u in range(root_unf.n)
    )

    def state_signature(
        q_u: Quiver,
        lins: tuple[tuple[tuple[int, int], ...], ...],
    ) -> tuple[Any, ...]:
        """Build a conjugation-invariant state key for `(q_u, lins)`.

        Args:
            q_u (Quiver): Current unframed residual quiver.
            lins (tuple): Per-node lineage tuples on `q_u`.

        Returns:
            tuple[Any, ...]: Hashable state signature.
        """
        wl = q_u.get_wl_hash(include_rebalancing=False)
        node_bag = tuple(
            sorted(
                (
                    lins[i],
                    q_u.graph.nodes[i]["data"].rank,
                    q_u.graph.edges[i, i].get("weight", 1)
                    if q_u.graph.has_edge(i, i)
                    else 0,
                )
                for i in range(q_u.n)
            )
        )
        edge_bag = tuple(
            sorted(
                (
                    tuple(sorted((lins[u], lins[v]))),
                    int(d.get("weight", 1)),
                )
                for u, v, d in q_u.graph.edges(data=True)
                if u != v
            )
        )
        return (wl, node_bag, edge_bag)

    root_key = state_signature(root_unf, init_lineages)
    visited: set[tuple[Any, ...]] = {root_key}
    queue: deque[tuple[Quiver, Any, Any]] = deque(
        [(root_unf, init_lineages, root_key)]
    )
    terminal_keys: set[tuple[Any, ...]] = set()
    incoming_kleinian: dict[
        tuple[Any, ...], list[tuple[tuple[Any, ...], str]]
    ] = {}

    while queue:
        cur_q, cur_lins, cur_key = queue.popleft()
        eng = HiggsBranchSubtraction(cur_q, warn=False)
        raw_cands = list(
            eng._iter_raw_candidates(
                cur_q,
                {i: i for i in range(cur_q.n)},
                {i: [] for i in range(cur_q.n)},
                None,
                rank_limit=rank_limit,
                keep_connected=False,
                keep_free_loops=False,
                should_reframe=False,
            )
        )
        if not raw_cands:
            terminal_keys.add(cur_key)
            continue

        dec_auts = _decoration_automorphisms(cur_q)
        used_cands: set[int] = set()

        for idx, cand in enumerate(raw_cands):
            if idx in used_cands:
                continue
            orbit_sigs = {
                tuple(sorted((perm[u], rk_d) for u, rk_d in cand["unf_sig"]))
                for perm in dec_auts
            }
            orbit_members = [idx]
            used_cands.add(idx)
            for jdx in range(idx + 1, len(raw_cands)):
                if jdx in used_cands:
                    continue
                other = raw_cands[jdx]
                if (
                    other["rule"] == cand["rule"]
                    and other["base_name"] == cand["base_name"]
                    and other["m"] == cand["m"]
                    and other["unf_sig"] in orbit_sigs
                ):
                    orbit_members.append(jdx)
                    used_cands.add(jdx)

            k_union = len(orbit_members)
            s_name = (
                f"{k_union}{cand['base_name']}"
                if k_union > 1
                else cand["base_name"]
            )

            # Reconstruct exact node lineages matching _finalize_higgs_child
            rule_id = cand["rule"]
            m_val = int(cand["m"])
            cand_ranks = [
                cur_q.graph.nodes[i]["data"].rank for i in range(cur_q.n)
            ]
            cand_lins: list[tuple[tuple[int, int], ...]] = list(cur_lins)
            cand_edges: dict[tuple[int, int], int] = {
                (min(u, v), max(u, v)): int(d.get("weight", 1))
                for u, v, d in cur_q.graph.edges(data=True)
                if u != v and int(d.get("weight", 1)) > 0
            }
            cand_loops: dict[int, int] = {
                u: int(d.get("weight", 1))
                for u, v, d in cur_q.graph.edges(data=True)
                if u == v and int(d.get("weight", 1)) > 0
            }

            if rule_id == 1:
                v_i = cand["unf_nodes"][0]
                g_l = cand_loops.get(v_i, 0)
                cand_ranks[v_i] -= m_val
                sp_i = len(cand_ranks)
                cand_ranks.append(m_val)
                cand_lins.append(cur_lins[v_i])
                cand_loops[sp_i] = g_l
                if 2 * g_l - 2 > 0:
                    cand_edges[(v_i, sp_i)] = 2 * g_l - 2
                for bg in range(cur_q.n):
                    if bg != v_i:
                        ew = cand_edges.get((min(bg, v_i), max(bg, v_i)), 0)
                        if ew > 0:
                            cand_edges[(bg, sp_i)] = ew
            elif rule_id == 2:
                u_a, u_b = cand["unf_nodes"]
                g_v = cand_edges.get((min(u_a, u_b), max(u_a, u_b)), 1) - 1
                cand_ranks[u_a] -= m_val
                cand_ranks[u_b] -= m_val
                w_i = len(cand_ranks)
                cand_ranks.append(m_val)
                cand_lins.append(
                    _combine_lineage([(cur_lins[u_a], 1), (cur_lins[u_b], 1)])
                )
                cand_loops[w_i] = (
                    g_v + cand_loops.get(u_a, 0) + cand_loops.get(u_b, 0)
                )
                if g_v - 1 > 0:
                    if cand_ranks[u_a] > 0:
                        cand_edges[(u_a, w_i)] = g_v - 1
                    if cand_ranks[u_b] > 0:
                        cand_edges[(u_b, w_i)] = g_v - 1
                for bg in range(cur_q.n):
                    if bg not in (u_a, u_b):
                        ew = cand_edges.get(
                            (min(bg, u_a), max(bg, u_a)), 0
                        ) + cand_edges.get((min(bg, u_b), max(bg, u_b)), 0)
                        if ew > 0:
                            cand_edges[(bg, w_i)] = ew
            else:
                t_q = cand["template"]
                q_to_t = cand["subquiver"].mapping
                w_pairs: list[tuple[tuple[tuple[int, int], ...], int]] = []
                tot_l = 0
                for q_u, t_u in q_to_t.items():
                    h_u = t_q.graph.nodes[t_u]["data"].rank
                    cand_ranks[q_u] -= m_val * h_u
                    w_pairs.append((cur_lins[q_u], h_u))
                    tot_l += cand_loops.get(q_u, 0)
                w_i = len(cand_ranks)
                cand_ranks.append(m_val)
                cand_lins.append(_combine_lineage(w_pairs))
                cand_loops[w_i] = 1 + tot_l
                for bg in range(cur_q.n):
                    if bg not in q_to_t:
                        ew = sum(
                            cand_edges.get((min(bg, q_u), max(bg, q_u)), 0)
                            * t_q.graph.nodes[t_u]["data"].rank
                            for q_u, t_u in q_to_t.items()
                        )
                        if ew > 0:
                            cand_edges[(bg, w_i)] = ew

            child_q: Quiver = cand["child"]
            live_ids = [i for i, rk_v in enumerate(cand_ranks) if rk_v > 0]
            live_set = set(live_ids)
            kept_lins: list[tuple[tuple[int, int], ...]] = []
            for i in live_ids:
                has_edge = any(
                    (u == i or v == i) and u in live_set and v in live_set
                    for (u, v), w_e in cand_edges.items()
                    if w_e > 0
                )
                has_nonfree_loop = (
                    cand_ranks[i] > 1 and cand_loops.get(i, 0) > 0
                )
                if cand_ranks[i] > 1 or has_edge or has_nonfree_loop:
                    kept_lins.append(cand_lins[i])
            child_lins = tuple(kept_lins)

            child_key = state_signature(child_q, child_lins)
            k_info = _kleinian_weyl_info(s_name)
            if k_info is not None:
                edge_rec = (cur_key, k_info[0])
                existing_in = incoming_kleinian.setdefault(child_key, [])
                if edge_rec not in existing_in:
                    existing_in.append(edge_rec)

            if child_key not in visited:
                visited.add(child_key)
                queue.append((child_q, child_lins, child_key))

    top_slices: list[str] = []
    for t_key in terminal_keys:
        for _src_key, k_slice in incoming_kleinian.get(t_key, []):
            top_slices.append(k_slice)
    return top_slices


def namikawa_weyl_group(
    quiver_or_top_slices: Any,
    *,
    branch: str = "higgs",
    rank_limit: int | None = None,
) -> dict[str, Any]:
    """Compute the Namikawa-Weyl reflection group from codimension-1 slices.

    Evaluates the product `W = prod_i W(Gamma_i)` over all normal quaternionic
    codimension-1 Kleinian surface singularities (`A_k`, `B_k`, `C_k`, `D_k`,
    `E_{6,7,8}`, `F_4`, `G_2`) at the top of the Higgs-branch (or
    Coulomb-branch) Hasse diagram (`arXiv:2409.16356`, Namikawa 2010).

    Args:
        quiver_or_top_slices (Any): Input unitary `Quiver`, quiver string
            (e.g. `"(1)-(2)-[3]"`), `HasseDiagram`, `SubtractionMatchList`, or
            sequence of top slice names (e.g. `["A2"]`, `["A1", "C2"]`).
        branch (str, optional): Target moduli branch when a `Quiver` or quiver
            string is passed (`"higgs"` or `"coulomb"`). Defaults to `"higgs"`.
        rank_limit (int | None, optional): Optional maximum rank bound passed
            to the subtraction engine. Defaults to `None`.

    Returns:
        dict[str, Any]: Structured dictionary with keys:
            - `"factors"` (`list[str]`): Weyl group factor labels (e.g.
              `["S3"]`, `["Z2^2 : S2"]`).
            - `"slices"` (`list[str]`): Canonical codimension-1 Kleinian slice
              names (e.g. `["A2"]`, `["C2"]`).
            - `"order"` (`int`): Total finite group order (`1` when trivial).
            - `"label"` (`str`): Direct-product group label (`"1"` when
              trivial).

    Raises:
        TypeError: If `quiver_or_top_slices` has an unsupported type.
        ValueError: If `branch` is not `"higgs"` or `"coulomb"`.
    """
    b_mode = branch.strip().lower()
    if b_mode not in ("higgs", "coulomb"):
        raise ValueError(
            f"branch must be 'higgs' or 'coulomb', got {branch!r}."
        )

    raw_tokens: list[str] = []

    if isinstance(quiver_or_top_slices, Quiver):
        q_in = quiver_or_top_slices
        if b_mode == "higgs":
            raw_tokens = _top_higgs_kleinian_slices(
                q_in, rank_limit=rank_limit
            )
        else:
            q_prep, _ = q_in._prepare_for_deformation_with_map()
            sub_eng = QuiverSubtraction(q_prep, warn=False)
            cb_matches = sub_eng.find_subtractions(
                rank_limit=rank_limit, include_kleinian=True
            )
            raw_tokens = [
                m.name for m in cb_matches if m.delta_cb == 1
            ]
    elif isinstance(quiver_or_top_slices, str):
        s_in = quiver_or_top_slices.strip()
        k_single = _kleinian_weyl_info(s_in)
        if k_single is not None and "(" not in s_in and "[" not in s_in:
            raw_tokens = [k_single[0]]
        elif (
            "(" in s_in
            or "[" in s_in
            or "-" in s_in
            or "=" in s_in
            or s_in == ""
        ):
            q_in = Quiver(s_in) if s_in else Quiver([], [])
            return namikawa_weyl_group(
                q_in, branch=b_mode, rank_limit=rank_limit
            )
        else:
            raw_tokens = [s_in]
    elif hasattr(quiver_or_top_slices, "graph") and isinstance(
        quiver_or_top_slices.graph, nx.DiGraph
    ):
        # HasseDiagram instance (top-down from root node 0)
        hd_g = quiver_or_top_slices.graph
        roots = [u for u in hd_g.nodes() if hd_g.in_degree(u) == 0]
        for r_u in roots:
            for _u, _v, edata in hd_g.out_edges(r_u, data=True):
                for tok in edata.get("types", []):
                    raw_tokens.append(str(tok))
    elif isinstance(quiver_or_top_slices, Iterable) and not isinstance(
        quiver_or_top_slices, (bytes, bytearray)
    ):
        for item in quiver_or_top_slices:
            if isinstance(item, SubtractionMatch):
                if item.mode == "subtract" and item.delta_cb not in (None, 1):
                    continue
                if (
                    item.mode == "higgs_subtract"
                    and item.delta_hb not in (None, 1)
                ):
                    continue
                raw_tokens.append(item.name)
            elif isinstance(item, str):
                raw_tokens.append(item)
            else:
                raise TypeError(
                    f"Unsupported slice element type {type(item).__name__} in "
                    "namikawa_weyl_group."
                )
    else:
        raise TypeError(
            f"Unsupported input type {type(quiver_or_top_slices).__name__} "
            "for namikawa_weyl_group."
        )

    parsed_items: list[tuple[str, str, int]] = []
    for tok in raw_tokens:
        info = _kleinian_weyl_info(tok)
        if info is not None:
            parsed_items.append(info)

    parsed_items.sort(key=lambda item: (-item[2], item[0]))
    factors = [w_lbl for _, w_lbl, _ in parsed_items]
    slices = [s_lbl for s_lbl, _, _ in parsed_items]
    total_order = 1
    for _, _, ord_i in parsed_items:
        total_order *= ord_i
    label = " x ".join(factors) if factors else "1"
    return {
        "factors": factors,
        "slices": slices,
        "order": total_order,
        "label": label,
    }
