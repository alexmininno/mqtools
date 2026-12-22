"""Decorated quiver subtraction for repeated slices, loops, and NSL junctions.

Implements the decorated quiver subtraction and node-merging algorithms of
Bourget--Grimminger (`2202.01218`, `2209.15016`), Bourget et al.
(`2010.05889`), and Akhond--Bourget--Grimminger--Mininno (`2411.02491`),
handling cone-union transitions `(k + 1) * S`, decorated `U(1)` and `U(r)@`
node merging into `(k + 1) * A_1` and `(k + 1) * m`, sub-multiplicity loop
tolerance, and non-simply-laced valence-shift rebalancing.
"""

from __future__ import annotations

import copy
import math
import re
import warnings
from collections.abc import Generator, Iterable
from contextlib import nullcontext
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import networkx as nx

from .. import utils
from ..physics import (
    _compute_gauge_lacing_ratios,
    _find_parity_anomalous_nodes,
    _unpack_edge_channels,
)
from ..quiver import Quiver, QuiverNode
from ..utils import MqtoolsWarning
from .base import (
    SubtractionMatch,
    SubtractionMatchList,
    _find_match_by_name,
)
from .subquiver import SubQuiver
from .subtraction import (
    QuiverSubtraction,
    _count_adjoint_self_loops,
    _is_orthosymplectic_quiver,
    _non_loop_graph_signature,
)


@dataclass(frozen=True)
class _MergeSpec:
    """Internal specification of a Rule 3 decorated node-merging operation.

    Attributes:
        kind (str): Merge category (`"internal_loop"`, `"mixed_loop_u1"`, or
            `"pair_u1"`).
        nodes (tuple[int, ...]): Active parent node indices (`(u,)` or
            `(u1, u2)`).
        base_slice (str): Base elementary slice (`"A1"` or `"m"`).
        multiplicity (int): Cone-union multiplicity `k + 1 >= 1`.
    """

    kind: str
    nodes: tuple[int, ...]
    base_slice: str
    multiplicity: int


def _coerce_input_quiver(quiver: Quiver | str) -> Quiver:
    """Coerce a `Quiver` instance or quiver string into a `Quiver`.

    Args:
        quiver (Quiver | str): Input `Quiver` object or string specification.

    Returns:
        Quiver: Validated `Quiver` instance.

    Raises:
        TypeError: If `quiver` is neither a `Quiver` nor a `str`.
    """
    if isinstance(quiver, str):
        return Quiver(quiver)
    if not isinstance(quiver, Quiver):
        raise TypeError(
            f"Expected Quiver instance or quiver string, "
            f"got {type(quiver).__name__}."
        )
    return quiver


def _incident_edge_profile(
    quiver: Quiver,
    node_idx: int,
    *,
    active_only: bool = False,
) -> dict[int, tuple[int, int, int]] | None:
    """Extract single-channel external edges `(mult, q_node, q_nbr)` of a node.

    Args:
        quiver (Quiver): Quiver containing `node_idx`.
        node_idx (int): Target vertex index.
        active_only (bool, optional): If `True`, skip neighbors whose defining
            dimension `N` is `0`. Defaults to `False`.

    Returns:
        dict[int, tuple[int, int, int]] | None: Mapping
            `{neighbor_idx: (mult, q_node, q_nbr)}`, or `None` if `node_idx`
            touches an active hyperedge or a multi-channel edge.
    """
    if QuiverSubtraction._nodes_touch_hyperedge(quiver, (node_idx,)):
        return None
    profile: dict[int, tuple[int, int, int]] = {}
    for nbr in quiver.graph.neighbors(node_idx):
        if nbr == node_idx:
            continue
        if active_only and quiver.graph.nodes[nbr]["data"].N <= 0:
            continue
        raw_w = quiver.graph[node_idx][nbr].get("weight", 1)
        channels = _unpack_edge_channels(raw_w, node_idx, nbr)
        if len(channels) != 1:
            return None
        profile[int(nbr)] = channels[0]
    return profile


def _format_merged_edge_spec(
    a_val: int, f_val: int
) -> tuple[int, tuple[int, int], int]:
    """Compute `(mult, (q_u, q_v), gcd_val)` from `a_val` and `f_val`.

    Args:
        a_val (int): Invariant `m * q_u` product on the merged node side.
        f_val (int): Summed `m_1 * q_{v,1} + m_2 * q_{v,2}` flavor weight on
            the spectator neighbor side.

    Returns:
        tuple[int, tuple[int, int], int]: `(mult, (q_u, q_v), g_val)` ready for
            `quiver.add_edge(u, v, mult, charges=(q_u, q_v))`.
    """
    g_val = math.gcd(a_val, f_val)
    return g_val, (a_val // g_val, f_val // g_val), g_val


def _profiles_compatible_for_merge(
    prof_1: dict[int, tuple[int, int, int]],
    prof_2: dict[int, tuple[int, int, int]],
) -> Fraction | None:
    """Check whether two external edge profiles can merge under Rule 3.

    Args:
        prof_1 (dict[int, tuple[int, int, int]]): External edge profile of the
            first node.
        prof_2 (dict[int, tuple[int, int, int]]): External edge profile of the
            second node.

    Returns:
        Fraction | None: Constant positive shortness ratio `n_1 / n_2` across
            all external neighbors when compatible, else `None`.
    """
    if not prof_1 or set(prof_1.keys()) != set(prof_2.keys()):
        return None
    common_ratio: Fraction | None = None
    for nbr, (m_1, q_u1, q_v1) in prof_1.items():
        m_2, q_u2, q_v2 = prof_2[nbr]
        if m_1 * q_u1 != m_2 * q_u2:
            return None
        cur_ratio = Fraction(m_1 * q_v1, m_2 * q_v2)
        if common_ratio is None:
            common_ratio = cur_ratio
        elif cur_ratio != common_ratio:
            return None
    return common_ratio


def _merged_target_profile(
    prof_1: dict[int, tuple[int, int, int]],
    prof_2: dict[int, tuple[int, int, int]],
) -> dict[int, tuple[int, int, int]]:
    """Compute the post-merge external edge profile of merging two profiles.

    Args:
        prof_1 (dict[int, tuple[int, int, int]]): First node's edge profile.
        prof_2 (dict[int, tuple[int, int, int]]): Second node's edge profile.

    Returns:
        dict[int, tuple[int, int, int]]: Target `{nbr: (mult, q_u, q_v)}` map.
    """
    target: dict[int, tuple[int, int, int]] = {}
    for nbr, (m_1, q_u1, q_v1) in prof_1.items():
        m_2, _q_u2, q_v2 = prof_2[nbr]
        a_val = m_1 * q_u1
        f_val = m_1 * q_v1 + m_2 * q_v2
        mult, (q_u, q_v), _ = _format_merged_edge_spec(a_val, f_val)
        target[nbr] = (mult, q_u, q_v)
    return target


def _next_unused_decoration_id(quiver: Quiver) -> str:
    """Allocate the smallest positive integer decoration tag unused in `quiver`.

    Args:
        quiver (Quiver): Target quiver whose active decorations are inspected.

    Returns:
        str: Fresh string decoration identifier (`"1"`, `"2"`, ...).
    """
    used = set(quiver.decorations.values())
    idx = 1
    while str(idx) in used:
        idx += 1
    return str(idx)


def _violates_decorated_singleton_exclusivity(
    quiver: Quiver, matched_nodes: Iterable[int]
) -> bool:
    """Check if `matched_nodes` spans `>= 2` singleton nodes of one decoration.

    Two singleton decorated components sharing a decoration tag represent
    Weyl-identified constituents of a single adjoint-loop gauge group (`U(k)@`)
    and therefore cannot be consumed as independent nodes of a single
    elementary slice template (`2010.05889` Appendix C, `2202.01218` Eq. 3.13).

    Args:
        quiver (Quiver): Parent quiver being inspected.
        matched_nodes (Iterable[int]): Matched parent vertex indices.

    Returns:
        bool: `True` if `matched_nodes` contains two or more isolated singleton
            components of the same decoration tag.
    """
    matched_set = set(matched_nodes)
    dec_nodes: dict[str, list[int]] = {}
    for nid in quiver.graph.nodes():
        dec = quiver.graph.nodes[nid]["data"].decoration
        if dec is not None:
            dec_nodes.setdefault(dec, []).append(nid)

    for _dec, members in dec_nodes.items():
        if len(members) < 2:
            continue
        member_set = set(members)
        singleton_hits = 0
        for u in members:
            if u not in matched_set:
                continue
            has_same_dec_nbr = any(
                nb != u and nb in member_set
                for nb in quiver.graph.neighbors(u)
            )
            if not has_same_dec_nbr:
                singleton_hits += 1
                if singleton_hits >= 2:
                    return True
    return False


def _cleanup_and_canonicalize_decorations(quiver: Quiver) -> None:
    """Prune redundant decoration groups and renumber active tags `"1"..`.

    A decoration tag remains active if and only if its decorated vertices span
    at least two disconnected components in the induced undirected subgraph
    (either multiple non-adjacent `U(1)` / `U(r)@` nodes awaiting Rule 3
    merging or rebalancing `U(1)` node(s) linked across spectator nodes to a
    repeatable residual subquiver).

    Args:
        quiver (Quiver): Quiver mutated in place.
    """
    by_dec: dict[str, list[int]] = {}
    for nid in sorted(quiver.graph.nodes()):
        dec = quiver.graph.nodes[nid]["data"].decoration
        if dec is not None:
            by_dec.setdefault(dec, []).append(nid)

    color_by_dec = {
        grp["id"]: grp.get("color") for grp in quiver.decoration_groups
    }
    quiver.clear_decorations()

    kept_groups: list[tuple[list[int], str | None]] = []
    for dec, nodes in by_dec.items():
        if len(nodes) < 2:
            continue
        undir = nx.Graph()
        undir.add_nodes_from(nodes)
        node_set = set(nodes)
        for u in nodes:
            for nb in quiver.graph.neighbors(u):
                if nb != u and nb in node_set:
                    undir.add_edge(u, nb)
        if nx.number_connected_components(undir) >= 2:
            kept_groups.append((sorted(nodes), color_by_dec.get(dec)))

    kept_groups.sort(key=lambda pair: tuple(pair[0]))
    for new_idx, (nodes, col) in enumerate(kept_groups, start=1):
        quiver.set_decoration(nodes, str(new_idx), color=col)


def _remap_collapsed_merge_bonds(
    source_quiver: Quiver,
    raw_result: Quiver,
    consumed_nodes: set[int],
    extra_bonds: dict[tuple[int, int], int] | None = None,
) -> dict[tuple[int, int], int]:
    """Remap `_collapsed_merge_mult` bond metadata across `drop_zeros()`.

    Args:
        source_quiver (Quiver): Pre-operation quiver.
        raw_result (Quiver): Post-operation quiver prior to `drop_zeros()`,
            where surviving node indices still align with `source_quiver` (plus
            any newly appended vertices).
        consumed_nodes (set[int]): Parent vertices modified or consumed by the
            current operation.
        extra_bonds (dict[tuple[int, int], int] | None, optional): Newly
            created collapsed bonds in `raw_result`'s pre-`drop_zeros` indexing.
            Defaults to `None`.

    Returns:
        dict[tuple[int, int], int]: Remapped collapsed bond multiplicity map in
            post-`drop_zeros` vertex indexing.
    """
    surviving_ids = [
        nid
        for nid in sorted(raw_result.graph.nodes())
        if raw_result.graph.nodes[nid]["data"].is_flavor
        or raw_result.graph.nodes[nid]["data"].N > 0
    ]
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(surviving_ids)}

    out: dict[tuple[int, int], int] = {}
    prev_map = source_quiver.graph.graph.get("_collapsed_merge_mult", {})
    if isinstance(prev_map, dict):
        for pair, mult in prev_map.items():
            if not isinstance(pair, tuple) or len(pair) != 2:
                continue
            u_a, u_b = int(pair[0]), int(pair[1])
            if u_a in consumed_nodes or u_b in consumed_nodes:
                continue
            if u_a in old_to_new and u_b in old_to_new:
                nu, nv = old_to_new[u_a], old_to_new[u_b]
                lo, hi = (nu, nv) if nu <= nv else (nv, nu)
                out[(lo, hi)] = int(mult)

    if extra_bonds:
        for (u_a, u_b), mult in extra_bonds.items():
            if u_a in old_to_new and u_b in old_to_new:
                nu, nv = old_to_new[u_a], old_to_new[u_b]
                lo, hi = (nu, nv) if nu <= nv else (nv, nu)
                out[(lo, hi)] = int(mult)

    return out


def _merge_matches_algebra(
    eff_name: str,
    base_slice: str,
    algebra: str | list[str] | None,
) -> bool:
    """Check whether a Rule 3 merge transition matches an `algebra` filter.

    Args:
        eff_name (str): Full transition label (e.g. `"A1"`, `"2A1"`, `"m"`).
        base_slice (str): Base slice label (`"A1"` or `"m"`).
        algebra (str | list[str] | None): Optional user filter.

    Returns:
        bool: `True` if permitted by `algebra`.
    """
    if algebra is None:
        return True
    tokens = [algebra] if isinstance(algebra, str) else list(algebra)
    eff_clean = eff_name.replace("_", "").replace(" ", "")
    for tok in tokens:
        t_raw = tok.strip()
        t_clean = t_raw.replace("_", "").replace(" ", "")
        if t_clean == eff_clean or t_clean.lower() == eff_clean.lower():
            return True
        stripped_mult = re.sub(r"^\d+\*?", "", t_clean)
        if base_slice == "A1" and stripped_mult in ("A1", "A", "a1", "A1^(1)"):
            return True
        if base_slice == "m" and stripped_mult.lower() in ("m", "a0"):
            return True
    return False


def _canonicalize_decorated_query(query: str) -> list[str]:
    """Build ordered candidate tokens for case-aware decorated slice lookup.

    Preserves case distinction between Kleinian `"A{n}"` and minimal nilpotent
    orbit `"a{n}"` while translating affine aliases such as `"A2^(1)" -> "a2"`,
    `"D3^(2)" -> "d3"`, and `"E6^(2)" -> "af4"`.

    Args:
        query (str): User transition query string.

    Returns:
        list[str]: Ordered normalized candidate strings.
    """
    raw = query.strip()
    m_mult = re.match(r"^(\d+)\s*\*?\s*(.+)$", raw)
    prefix = m_mult.group(1) if m_mult else ""
    body = m_mult.group(2).strip() if m_mult else raw
    body_clean = (
        body.replace("_", "").replace("{", "").replace("}", "").replace(" ", "")
    )
    low_body = body_clean.lower()

    aliases: list[str] = [f"{prefix}{body_clean}"]
    aff_1 = re.match(r"^([A-Za-z]+)(\d+)\^\(1\)$", body_clean)
    if aff_1:
        fam_1 = aff_1.group(1).lower()
        rk_1 = int(aff_1.group(2))
        if fam_1 == "a" and rk_1 == 1:
            aliases.append(f"{prefix}A1")
        elif fam_1 == "a" and rk_1 == 0:
            aliases.append(f"{prefix}m")
        else:
            aliases.append(f"{prefix}{fam_1}{rk_1}")
    elif low_body in ("a3^(2)", "d3^(2)"):
        aliases.append(f"{prefix}d3")
    elif low_body == "a4^(2)":
        aliases.append(f"{prefix}cf4")
    elif low_body == "e6^(2)":
        aliases.append(f"{prefix}af4")
    elif low_body == "d4^(3)":
        aliases.append(f"{prefix}ae6")
    elif low_body == "chi":
        aliases.append(f"{prefix}ag2")
    elif low_body in ("a2+", "a2^+"):
        aliases.append(f"{prefix}cg2")
    elif low_body == "tau":
        aliases.append(f"{prefix}Y(4)")
    elif low_body == "a0":
        aliases.append(f"{prefix}m")
    return aliases


def _find_decorated_match_by_name(
    matches: Iterable[SubtractionMatch], query: str
) -> SubtractionMatch:
    """Resolve a `SubtractionMatch` by name with `A_m` vs `a_n` disambiguation.

    Args:
        matches (Iterable[SubtractionMatch]): Available decorated matches.
        query (str): Target slice name (e.g. `"a2"`, `"2a2"`, `"A2"`, `"m"`).

    Returns:
        SubtractionMatch: First matching decorated subtraction transition.

    Raises:
        ValueError: If no match corresponds to `query`.
    """
    match_list = list(matches)
    candidates = _canonicalize_decorated_query(query)

    # 1. Case-sensitive exact match (distinguishing `A2` from `a2`)
    for cand in candidates:
        for m in match_list:
            m_clean = (
                m.name.strip()
                .replace("_", "")
                .replace("{", "")
                .replace("}", "")
                .replace(" ", "")
            )
            if m_clean == cand:
                return m

    # 2. Unmultiplied query fallback to `(k+1) * S` when case-sensitive base
    #    slice matches (e.g. `"a2"` matching `"2a2"` when `"a2"` is absent)
    if not re.match(r"^\d+", query.strip()):
        for cand in candidates:
            for m in match_list:
                m_clean = (
                    m.name.strip()
                    .replace("_", "")
                    .replace("{", "")
                    .replace("}", "")
                    .replace(" ", "")
                )
                m_base = re.sub(r"^\d+", "", m_clean)
                if m_base == cand:
                    return m

    return _find_match_by_name(match_list, query)


class DecoratedQuiverSubtraction(QuiverSubtraction):
    """Engine for decorated, cone-union, loop, and NSL quiver subtractions.

    Extends `QuiverSubtraction` with the four rules of decorated quiver
    subtraction (`2010.05889`, `2202.01218`, `2209.15016`, `2411.02491`):

    1. **Rule 1 (Standard & Exotic Elementary Slices)**: Subtracts untwisted
       and twisted affine Dynkin, Kleinian, and ICSS elementary slices with
       loop-tolerant `U(1)` matching and NSL long-root `U(1)` rebalancing.
    2. **Rule 2 (Repeated Identical Slice Cone Unions)**: When a slice `D` can
       be subtracted repeatedly from the same node support, links the residual
       subquiver and every unmerged (`shortness == 1`) rebalancing `U(1)` node
       with a shared decoration tag, labeling successive transitions
       `(k + 1) * D` (`multiplicity = k + 1`).
    3. **Rule 3 (Decorated `U(1)` & `U(r)@` Node Merging)**: Merges pairs of
       identically decorated `U(1)` nodes (or constituent units of `U(r)@`
       adjoint-loop nodes) of shortness `1 / n_1` and `1 / n_2` into a single
       node of shortness `1 / (n_1 + n_2)`, emitting `(k + 1) * A_1` when
       `n_1 == n_2` and `(k + 1) * m` when `n_1 != n_2`.
    4. **Rule 4 (NSL Valence-Shift & Collapsed-Bond Multiplicity)**: Conserves
       directed flavor charges across non-simply-laced merges and tracks
       collapsed NSL merge bonds (`g / m_0 > 1`) for cone-union Kleinian
       transitions such as `2A1`.
    """

    def _apply_merge_spec(
        self,
        spec: _MergeSpec,
        *,
        allow_bad_quivers: bool = False,
    ) -> Quiver:
        """Execute a `_MergeSpec` on `self.quiver` and return the child quiver.

        Args:
            spec (_MergeSpec): Merge specification to execute.
            allow_bad_quivers (bool, optional): If `False`, raise `ValueError`
                if the parent or resulting quiver is `"Bad"`. Defaults to
                `False`.

        Returns:
            Quiver: Post-merge decorated `Quiver`.

        Raises:
            ValueError: If `spec` is invalid on `self.quiver` or produces a
                `"Bad"` quiver when `allow_bad_quivers=False`.
        """
        if not allow_bad_quivers and self.quiver.classify_quiver() == "Bad":
            raise ValueError(
                "Parent quiver is classified as 'Bad'; pass "
                "allow_bad_quivers=True to perform decorated merging on bad "
                "quivers."
            )

        raw = copy.deepcopy(self.quiver)
        extra_collapsed: dict[tuple[int, int], int] = {}
        consumed: set[int] = set(spec.nodes)

        if spec.kind == "internal_loop":
            u = spec.nodes[0]
            u_node = raw.graph.nodes[u]["data"]
            prof_u = _incident_edge_profile(raw, u)
            if (
                u_node.is_flavor
                or u_node.algebra != "U"
                or u_node.rank < 2
                or _count_adjoint_self_loops(raw.graph, u) != 1
                or not prof_u
            ):
                raise ValueError(
                    f"Node {u} is not a mergeable U(r>=2)@ adjoint-loop node."
                )

            r_orig = u_node.rank
            dec_id = u_node.decoration
            if dec_id is None and r_orig > 2:
                dec_id = _next_unused_decoration_id(raw)

            u_m = raw.n
            merged_node = QuiverNode(
                rank=1,
                algebra="U",
                is_rebalancing=True,
                decoration=dec_id,
            )
            raw.graph.add_node(u_m, data=merged_node)
            for nbr, (m_1, q_u, q_v) in prof_u.items():
                a_val = m_1 * q_u
                f_val = 2 * m_1 * q_v
                mult, charges, g_val = _format_merged_edge_spec(a_val, f_val)
                raw.add_edge(u_m, nbr, mult, charges=charges)
                if g_val > m_1:
                    lo, hi = (u_m, nbr) if u_m <= nbr else (nbr, u_m)
                    extra_collapsed[(lo, hi)] = g_val // m_1

            if r_orig == 2:
                u_node.rank = 0
                if raw.graph.has_edge(u, u):
                    raw.graph.remove_edge(u, u)
            elif r_orig == 3:
                u_node.rank = 1
                u_node.decoration = dec_id
                if raw.graph.has_edge(u, u):
                    raw.graph.remove_edge(u, u)
            else:
                u_node.rank = r_orig - 2
                u_node.decoration = dec_id

        elif spec.kind == "mixed_loop_u1":
            u, w = spec.nodes
            u_node = raw.graph.nodes[u]["data"]
            w_node = raw.graph.nodes[w]["data"]
            prof_u = _incident_edge_profile(raw, u)
            prof_w = _incident_edge_profile(raw, w)
            if (
                u_node.decoration is None
                or u_node.decoration != w_node.decoration
                or u_node.rank < 2
                or w_node.rank != 1
                or raw.graph.has_edge(u, w)
                or prof_u is None
                or prof_w is None
                or _profiles_compatible_for_merge(prof_u, prof_w) is None
            ):
                raise ValueError(
                    f"Nodes {(u, w)} are not compatible for mixed decorated "
                    "merging."
                )

            for nbr in list(prof_w.keys()):
                raw.graph.remove_edge(w, nbr)
            for nbr, (m_u, q_uu, q_vu) in prof_u.items():
                m_w, _q_ww, q_vw = prof_w[nbr]
                a_val = m_u * q_uu
                f_val = m_u * q_vu + m_w * q_vw
                mult, charges, g_val = _format_merged_edge_spec(a_val, f_val)
                raw.add_edge(w, nbr, mult, charges=charges)
                base_m = math.gcd(m_u, m_w)
                if base_m > 0 and g_val > base_m:
                    lo, hi = (w, nbr) if w <= nbr else (nbr, w)
                    extra_collapsed[(lo, hi)] = g_val // base_m

            w_node.is_rebalancing = True
            u_node.rank -= 1
            if u_node.rank == 1 and raw.graph.has_edge(u, u):
                raw.graph.remove_edge(u, u)

        elif spec.kind == "pair_u1":
            u_1, u_2 = spec.nodes
            n_1 = raw.graph.nodes[u_1]["data"]
            n_2 = raw.graph.nodes[u_2]["data"]
            prof_1 = _incident_edge_profile(raw, u_1)
            prof_2 = _incident_edge_profile(raw, u_2)
            if (
                n_1.decoration is None
                or n_1.decoration != n_2.decoration
                or n_1.rank != 1
                or n_2.rank != 1
                or raw.graph.has_edge(u_1, u_2)
                or prof_1 is None
                or prof_2 is None
                or _profiles_compatible_for_merge(prof_1, prof_2) is None
            ):
                raise ValueError(
                    f"Nodes {(u_1, u_2)} are not compatible for decorated "
                    "U(1) merging."
                )

            for nbr in list(prof_1.keys()):
                raw.graph.remove_edge(u_1, nbr)
            for nbr, (m_1, q_u1, q_v1) in prof_1.items():
                m_2, _q_u2, q_v2 = prof_2[nbr]
                a_val = m_1 * q_u1
                f_val = m_1 * q_v1 + m_2 * q_v2
                mult, charges, g_val = _format_merged_edge_spec(a_val, f_val)
                raw.add_edge(u_1, nbr, mult, charges=charges)
                base_m = math.gcd(m_1, m_2)
                if base_m > 0 and g_val > base_m:
                    lo, hi = (u_1, nbr) if u_1 <= nbr else (nbr, u_1)
                    extra_collapsed[(lo, hi)] = g_val // base_m

            n_1.is_rebalancing = True
            n_2.rank = 0
            if raw.graph.has_edge(u_2, u_2):
                raw.graph.remove_edge(u_2, u_2)
        else:
            raise ValueError(f"Unknown merge specification kind {spec.kind!r}.")

        remapped_collapsed = _remap_collapsed_merge_bonds(
            self.quiver, raw, consumed, extra_bonds=extra_collapsed
        )
        raw.drop_zeros()
        if remapped_collapsed:
            raw.graph.graph["_collapsed_merge_mult"] = remapped_collapsed
        elif "_collapsed_merge_mult" in raw.graph.graph:
            del raw.graph.graph["_collapsed_merge_mult"]

        _cleanup_and_canonicalize_decorations(raw)
        raw.compute_excess()
        raw.compute_connection()

        if not allow_bad_quivers and raw.classify_quiver() == "Bad":
            raise ValueError(
                "Resulting quiver after decorated node merging is classified "
                "as 'Bad'; pass allow_bad_quivers=True to retain bad results."
            )
        return raw

    def _count_matching_decorated_u1(
        self,
        dec_id: str | None,
        target_profile: dict[int, tuple[int, int, int]],
        excluded_nodes: set[int],
        *,
        active_only_on: Quiver | None = None,
    ) -> int:
        """Count same-decoration `U(1)` units matching `target_profile`.

        Args:
            dec_id (str | None): Decoration tag to match (`None` returns `0`).
            target_profile (dict[int, tuple[int, int, int]]): Target external
                edge profile `{nbr: (mult, q_u, q_nbr)}`.
            excluded_nodes (set[int]): Vertex indices excluded from counting.
            active_only_on (Quiver | None, optional): Optional quiver whose
                surviving `N > 0` nodes restrict neighbor profile extraction.
                Defaults to `None`.

        Returns:
            int: Count `k` of matching decorated `U(1)` units.
        """
        if dec_id is None:
            return 0
        src_q = active_only_on if active_only_on is not None else self.quiver
        count = 0
        for wid in sorted(self.quiver.graph.nodes()):
            if wid in excluded_nodes:
                continue
            w_node = self.quiver.graph.nodes[wid]["data"]
            if (
                w_node.is_flavor
                or w_node.decoration != dec_id
                or w_node.algebra != "U"
            ):
                continue
            w_loops = _count_adjoint_self_loops(self.quiver.graph, wid)
            if w_node.rank == 1 and w_loops <= 1:
                w_prof = _incident_edge_profile(
                    src_q, wid, active_only=active_only_on is not None
                )
                if w_prof == target_profile:
                    count += 1
            elif w_node.rank >= 2 and w_loops == 1:
                w_prof = _incident_edge_profile(
                    src_q, wid, active_only=active_only_on is not None
                )
                if w_prof == target_profile:
                    count += w_node.rank
        return count

    def _iter_decorated_merges(
        self,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        *,
        allow_bad_quivers: bool = False,
    ) -> Generator[SubtractionMatch]:
        """Yield Rule 3 decorated `U(1)` and `U(r)@` node-merging matches.

        Args:
            algebra (str | list[str] | None, optional): Optional slice filter.
                Defaults to `None`.
            keep_connected (bool, optional): If `True`, discard disconnected
                results. Defaults to `False`.
            allow_bad_quivers (bool, optional): If `False`, discard `"Bad"`
                results. Defaults to `False`.

        Yields:
            SubtractionMatch: Valid Rule 3 decorated node-merging match.
        """
        if _is_orthosymplectic_quiver(self.quiver):
            return

        g = self.quiver.graph
        candidates: list[tuple[_MergeSpec, list[int], Quiver]] = []

        # Case M1: internal pair merge inside U(r>=2)@
        for u in sorted(g.nodes()):
            nd = g.nodes[u]["data"]
            if (
                nd.is_flavor
                or nd.algebra != "U"
                or nd.rank < 2
                or _count_adjoint_self_loops(g, u) != 1
            ):
                continue
            prof_u = _incident_edge_profile(self.quiver, u)
            if not prof_u:
                continue
            target_prof = _merged_target_profile(prof_u, prof_u)
            k_existing = self._count_matching_decorated_u1(
                nd.decoration, target_prof, {u}
            )
            spec = _MergeSpec(
                kind="internal_loop",
                nodes=(u,),
                base_slice="A1",
                multiplicity=k_existing + 1,
            )
            tmpl_m1 = Quiver([QuiverNode(rank=2)], [(0, 0, 1)])
            candidates.append((spec, [u], tmpl_m1))

        # Group decorated unitary nodes by decoration tag
        dec_buckets: dict[str, list[int]] = {}
        for nid in sorted(g.nodes()):
            nd = g.nodes[nid]["data"]
            if not nd.is_flavor and nd.algebra == "U" and nd.decoration:
                dec_buckets.setdefault(nd.decoration, []).append(nid)

        tmpl_pair = Quiver([QuiverNode(rank=1), QuiverNode(rank=1)], [])
        for dec_id, members in dec_buckets.items():
            u1_nodes = [
                u
                for u in members
                if g.nodes[u]["data"].rank == 1
                and _count_adjoint_self_loops(g, u) <= 1
            ]
            loop_nodes = [
                u
                for u in members
                if g.nodes[u]["data"].rank >= 2
                and _count_adjoint_self_loops(g, u) == 1
            ]

            # Case M2: mixed 1 unit from U(r>=2)@{dec} + U(1){dec}
            for u in loop_nodes:
                prof_u = _incident_edge_profile(self.quiver, u)
                if not prof_u:
                    continue
                for w in u1_nodes:
                    if g.has_edge(u, w):
                        continue
                    prof_w = _incident_edge_profile(self.quiver, w)
                    if not prof_w:
                        continue
                    ratio_uw = _profiles_compatible_for_merge(prof_u, prof_w)
                    if ratio_uw is None:
                        continue
                    base_s = "A1" if ratio_uw == Fraction(1, 1) else "m"
                    target_prof = _merged_target_profile(prof_u, prof_w)
                    k_existing = self._count_matching_decorated_u1(
                        dec_id, target_prof, {u, w}
                    )
                    spec_m2 = _MergeSpec(
                        kind="mixed_loop_u1",
                        nodes=(u, w),
                        base_slice=base_s,
                        multiplicity=k_existing + 1,
                    )
                    candidates.append((spec_m2, sorted([u, w]), tmpl_pair))

            # Case M3: pair of distinct U(1){dec} nodes
            for idx_a, u_1 in enumerate(u1_nodes):
                prof_1 = _incident_edge_profile(self.quiver, u_1)
                if not prof_1:
                    continue
                for u_2 in u1_nodes[idx_a + 1 :]:
                    if g.has_edge(u_1, u_2):
                        continue
                    prof_2 = _incident_edge_profile(self.quiver, u_2)
                    if not prof_2:
                        continue
                    ratio_12 = _profiles_compatible_for_merge(prof_1, prof_2)
                    if ratio_12 is None:
                        continue
                    base_s = "A1" if ratio_12 == Fraction(1, 1) else "m"
                    target_prof = _merged_target_profile(prof_1, prof_2)
                    k_existing = self._count_matching_decorated_u1(
                        dec_id, target_prof, {u_1, u_2}
                    )
                    spec_m3 = _MergeSpec(
                        kind="pair_u1",
                        nodes=(u_1, u_2),
                        base_slice=base_s,
                        multiplicity=k_existing + 1,
                    )
                    candidates.append((spec_m3, [u_1, u_2], tmpl_pair))

        seen_merge_results: set[tuple[str, str]] = set()
        for spec, active_indices, tmpl in candidates:
            eff_name = (
                f"{spec.multiplicity}{spec.base_slice}"
                if spec.multiplicity > 1
                else spec.base_slice
            )
            if not _merge_matches_algebra(eff_name, spec.base_slice, algebra):
                continue

            res_cand = self._apply_merge_spec(spec, allow_bad_quivers=True)
            if keep_connected and res_cand.ncc > 1:
                continue
            if not allow_bad_quivers and res_cand.classify_quiver() == "Bad":
                continue

            dedup_key = (
                eff_name,
                res_cand.get_wl_hash(include_rebalancing=False),
            )
            if dedup_key in seen_merge_results:
                continue
            seen_merge_results.add(dedup_key)

            mp = {q_id: t_id for t_id, q_id in enumerate(active_indices)}
            sub_obj = SubQuiver(self.quiver, active_indices, mapping=mp)
            match = SubtractionMatch(
                (eff_name, sub_obj, tmpl),
                mode="subtract",
                deformer=self,
                multiplicity=spec.multiplicity,
                result=res_cand,
            )
            match._merge_spec = spec
            yield match

    def _apply_decorated_slice(
        self,
        base_name: str,
        node_map: dict[int, int],
        template: Quiver,
        *,
        include_submultiplicity: bool = True,
        allow_bad_quivers: bool = False,
    ) -> tuple[str, int, Quiver]:
        """Apply an elementary slice subtraction with Rule 2 decoration logic.

        Args:
            base_name (str): Base elementary slice label (e.g. `"a2"`, `"af4"`).
            node_map (dict[int, int]): Mapping `{parent_node_idx: t_node_idx}`.
            template (Quiver): Elementary slice template quiver.
            include_submultiplicity (bool, optional): Allow loop-tolerant
                `U(1)` subtraction on `U(k)@` parent nodes. Defaults to `True`.
            allow_bad_quivers (bool, optional): If `False`, raise `ValueError`
                if the parent or resulting quiver is `"Bad"`. Defaults to
                `False`.

        Returns:
            tuple[str, int, Quiver]: `(transition_name, cone_multiplicity,
                child_quiver)`.

        Raises:
            TypeError: If `template` is not a `Quiver` instance.
            ValueError: If mapping validation fails or `allow_bad_quivers=False`
                on a `"Bad"` parent or child quiver.
        """
        if not allow_bad_quivers and self.quiver.classify_quiver() == "Bad":
            raise ValueError(
                "Parent quiver is classified as 'Bad'; pass "
                "allow_bad_quivers=True to perform decorated subtraction on "
                "bad quivers."
            )
        if not isinstance(template, Quiver):
            raise TypeError(
                f"Expected template Quiver, got {type(template).__name__}."
            )
        if not node_map:
            raise ValueError("Subtraction node mapping cannot be empty.")
        if len(set(node_map.values())) != len(node_map):
            raise ValueError(
                "Subtraction node mapping must be injective on template nodes."
            )

        for q_idx, t_idx in node_map.items():
            if q_idx not in self.quiver.graph:
                raise ValueError(
                    f"Node index {q_idx} not found in parent quiver."
                )
            if t_idx not in template.graph:
                raise ValueError(
                    f"Template node index {t_idx} not found in template quiver."
                )
            q_check = self.quiver.graph.nodes[q_idx]["data"]
            t_check = template.graph.nodes[t_idx]["data"]
            if self.quiver.graph.has_edge(
                q_idx, q_idx
            ) and not template.graph.has_edge(t_idx, t_idx):
                can_tol = (
                    include_submultiplicity
                    and q_check.algebra == "U"
                    and t_check.algebra == "U"
                    and t_check.rank == 1
                )
                if not can_tol:
                    raise ValueError(
                        f"Kraft--Procesi subtraction cannot act on node "
                        f"{q_idx} carrying a self-loop."
                    )
            if q_check.is_flavor or t_check.is_flavor:
                raise ValueError(
                    f"Kraft--Procesi subtraction cannot act on flavor node "
                    f"{q_idx}."
                )
            if q_check.algebra != t_check.algebra:
                raise ValueError(
                    f"Algebra mismatch at node {q_idx}: parent "
                    f"{q_check.algebra!r} vs template {t_check.algebra!r}."
                )
            if q_check.algebra in ("SO", "USp"):
                if q_check.N < t_check.N:
                    raise ValueError(
                        f"Insufficient defining dimension at node {q_idx}: "
                        f"{q_check.label} < {t_check.label}."
                    )
            elif q_check.rank < t_check.rank:
                raise ValueError(
                    f"Insufficient rank at node {q_idx}: "
                    f"{q_check.label} < {t_check.label}."
                )

        if self._nodes_touch_hyperedge(self.quiver, node_map.keys()):
            raise ValueError(
                "Kraft--Procesi subtraction cannot act on nodes incident to "
                "an active multi-node hyperedge."
            )
        if _violates_decorated_singleton_exclusivity(
            self.quiver, node_map.keys()
        ):
            raise ValueError(
                "Elementary slice subtraction cannot simultaneously consume "
                "two or more singleton components of the same decoration "
                "group; merge them via decorated node merging instead."
            )

        is_os = _is_orthosymplectic_quiver(self.quiver)

        # Check collapsed NSL merge bond multiplicity on 2-node Kleinian slices
        collapsed_mult = 1
        if len(node_map) == 2 and re.match(r"^A\d+$", base_name):
            u_lo, u_hi = sorted(node_map.keys())
            cmap = self.quiver.graph.graph.get("_collapsed_merge_mult", {})
            if isinstance(cmap, dict) and (u_lo, u_hi) in cmap:
                collapsed_mult = int(cmap[(u_lo, u_hi)])

        can_repeat = not is_os and all(
            (
                self.quiver.graph.nodes[qi]["data"].rank
                - template.graph.nodes[ti]["data"].rank
            )
            >= template.graph.nodes[ti]["data"].rank
            and _count_adjoint_self_loops(self.quiver.graph, qi)
            == _count_adjoint_self_loops(template.graph, ti)
            for qi, ti in node_map.items()
        )
        matched_decs = {
            self.quiver.graph.nodes[qi]["data"].decoration for qi in node_map
        }
        shared_dec = (
            next(iter(matched_decs)) if len(matched_decs) == 1 else None
        )

        pre_ratios, _, pre_comps = _compute_gauge_lacing_ratios(self.quiver)
        eff_ratios = {
            u: pre_ratios[u]
            for comp_nodes, c_ok in pre_comps
            if c_ok
            for u in comp_nodes
        } or None
        result = copy.deepcopy(self.quiver)
        pre_n = result.n

        loop_u2_to_u1_adj: dict[int, int] = {}
        for q_idx, t_idx in node_map.items():
            q_node = result.graph.nodes[q_idx]["data"]
            t_node = template.graph.nodes[t_idx]["data"]
            if q_node.algebra in ("SO", "USp"):
                new_n = q_node.N - t_node.N
                if new_n == 0:
                    q_node.global_form = None
                    q_node.discrete_theta = None
                elif new_n == 1:
                    if q_node.global_form in ("Spin", "Pin+", "Pin-"):
                        q_node.global_form = {
                            "Spin": None,
                            "Pin+": "O+",
                            "Pin-": "O-",
                        }[q_node.global_form]
                    if q_node.global_form is None:
                        q_node.discrete_theta = None
                q_node.N = new_n
            else:
                pre_rk = q_node.rank
                post_rk = pre_rk - t_node.rank
                if (
                    include_submultiplicity
                    and pre_rk >= 2
                    and post_rk == 1
                    and result.graph.has_edge(q_idx, q_idx)
                    and not template.graph.has_edge(t_idx, t_idx)
                ):
                    g_loops = _count_adjoint_self_loops(result.graph, q_idx)
                    if g_loops >= 1:
                        loop_u2_to_u1_adj[q_idx] = 2 * g_loops
                    if g_loops == 1:
                        result.graph.remove_edge(q_idx, q_idx)
                q_node.rank = post_rk

        remaining_nodes = [
            i
            for i in result.graph.nodes()
            if not result.graph.nodes[i]["data"].is_flavor
        ]
        result.compute_excess()
        original_excess = {
            i: (
                self.quiver.graph.nodes[i]["data"].excess_number
                - loop_u2_to_u1_adj.get(i, 0)
            )
            for i in remaining_nodes
        }

        self._rebalance(
            result,
            remaining_nodes,
            original_excess,
            pre_ratios=eff_ratios,
        )

        cone_mult = 1
        reb_added = not is_os and result.n == pre_n + 1
        if reb_added:
            reb_idx = pre_n
            reb_prof = _incident_edge_profile(
                result, reb_idx, active_only=True
            )
            if shared_dec is not None and reb_prof is not None:
                has_ext_partner = any(
                    wid not in node_map
                    and self.quiver.graph.nodes[wid]["data"].decoration
                    == shared_dec
                    for wid in self.quiver.graph.nodes()
                )
                k_prev = self._count_matching_decorated_u1(
                    shared_dec,
                    reb_prof,
                    set(node_map.keys()) | {reb_idx},
                    active_only_on=result,
                )
                if has_ext_partner or can_repeat:
                    result.graph.nodes[reb_idx]["data"].decoration = shared_dec
                    cone_mult = k_prev + 1
                if not can_repeat:
                    for qi in node_map:
                        result.graph.nodes[qi]["data"].decoration = None
            elif can_repeat:
                new_dec = _next_unused_decoration_id(result)
                for qi in node_map:
                    result.graph.nodes[qi]["data"].decoration = new_dec
                result.graph.nodes[reb_idx]["data"].decoration = new_dec

        cone_mult = max(cone_mult, collapsed_mult)
        eff_name = f"{cone_mult}{base_name}" if cone_mult > 1 else base_name

        remapped_collapsed = _remap_collapsed_merge_bonds(
            self.quiver, result, set(node_map.keys())
        )
        result.drop_zeros()
        if remapped_collapsed:
            result.graph.graph["_collapsed_merge_mult"] = remapped_collapsed
        elif "_collapsed_merge_mult" in result.graph.graph:
            del result.graph.graph["_collapsed_merge_mult"]

        _cleanup_and_canonicalize_decorations(result)
        result.compute_excess()
        result.compute_connection()

        if not allow_bad_quivers and result.classify_quiver() == "Bad":
            raise ValueError(
                "Resulting quiver after decorated subtraction is classified "
                "as 'Bad'; pass allow_bad_quivers=True to retain bad results."
            )

        return eff_name, cone_mult, result

    def _iter_decorated_subtractions(
        self,
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        *,
        templates: (
            Quiver
            | list[tuple[str, Quiver]]
            | list[Quiver]
            | str
            | list[str]
            | None
        ) = None,
        include_kleinian: bool = True,
        include_submultiplicity: bool = True,
        include_exotic_slices: bool = True,
        include_node_merging: bool = True,
        allow_bad_quivers: bool = False,
    ) -> Generator[SubtractionMatch]:
        """Yield all valid decorated slice subtractions and node merges.

        Args:
            rank_limit (int | None, optional): Maximum rank bound for template
                generation (`None` scales automatically). Defaults to `None`.
            algebra (str | list[str] | None, optional): Optional slice/algebra
                filter (supports multiplied queries such as `"2a2"` and
                `"2A1"`). Defaults to `None`.
            keep_connected (bool, optional): If `True`, retain only connected
                child quivers. Defaults to `False`.
            templates (Quiver | list | str | None, optional): Explicit custom
                templates overriding the default slice catalog. Defaults to
                `None`.
            include_kleinian (bool, optional): Include Kleinian surface
                singularity slices (`A_m`, `D_m`). Defaults to `True`.
            include_submultiplicity (bool, optional): Enable loop-tolerant
                `U(1)` matching and NSL multi-edge Kleinian matching. Defaults
                to `True`.
            include_exotic_slices (bool, optional): Include twisted affine and
                ICSS slices from `ElementarySliceQuivers`. Defaults to `True`.
            include_node_merging (bool, optional): Include Rule 3 decorated
                `U(1)` and `U(r)@` node merges (`(k + 1) * A_1`, `(k + 1) * m`).
                Defaults to `True`.
            allow_bad_quivers (bool, optional): If `False`, exclude `"Bad"`
                parents and children. Defaults to `False`.

        Yields:
            SubtractionMatch: Decorated subtraction or node-merging match.
        """
        if self.quiver.n < 1:
            return
        if not allow_bad_quivers and self.quiver.classify_quiver() == "Bad":
            return

        # Strip optional leading cone multiplicity `k` from `algebra` filter
        # when fetching base slice templates, then enforce exact filter on emit
        base_alg_filter: str | list[str] | None = None
        if algebra is not None:
            raw_toks = [algebra] if isinstance(algebra, str) else list(algebra)
            stripped_toks: list[str] = []
            for tok in raw_toks:
                m_lead = re.match(r"^\s*\d+\s*\*?\s*(.+?)\s*$", tok)
                stripped_toks.append(m_lead.group(1) if m_lead else tok.strip())
            base_alg_filter = (
                stripped_toks[0]
                if isinstance(algebra, str)
                else stripped_toks
            )

        is_os = _is_orthosymplectic_quiver(self.quiver)
        multi_weights: set[int] = set()
        for u, v, d in self.quiver.graph.edges(data=True):
            if u == v:
                continue
            w_raw = d.get("weight", 1)
            if (
                isinstance(w_raw, int)
                and not isinstance(w_raw, bool)
                and w_raw >= 2
            ):
                multi_weights.add(w_raw)
            elif include_submultiplicity:
                for m_ch, q_u, q_v in _unpack_edge_channels(w_raw, u, v):
                    if m_ch >= 2 and 1 in (q_u, q_v):
                        multi_weights.add(m_ch)

        max_klein = max((w - 1 for w in multi_weights), default=0)
        max_os_rk = (
            max(
                (n.rank for n in self.quiver.nodes if not n.is_flavor),
                default=0,
            )
            if is_os
            else 0
        )
        eff_limit = (
            max(
                10,
                self.quiver.n,
                max_os_rk,
                max_klein if include_kleinian else 0,
            )
            if rank_limit is None
            else rank_limit
        )

        sub_chain_names: set[str] = set()
        if is_os and templates is None:
            resolved_templates, sub_chain_names = (
                self._resolve_builtin_os_templates(
                    eff_limit,
                    base_alg_filter,
                    include_kleinian=include_kleinian,
                )
            )
        elif (
            not is_os
            and templates is None
            and include_exotic_slices
        ):
            base_aff = self._get_templates(
                eff_limit,
                base_alg_filter,
                include_affine=True,
                include_finite=False,
                templates=None,
            )
            resolved_templates = self._extend_with_exotic_slices(
                base_aff,
                eff_limit,
                base_alg_filter,
                include_kleinian=include_kleinian,
                include_submultiplicity=include_submultiplicity,
                prefer_slice_names=True,
            )
        else:
            resolved_templates = self._get_templates(
                eff_limit,
                base_alg_filter,
                include_affine=True,
                include_finite=False,
                templates=templates,
            )
            if include_kleinian and templates is None and multi_weights:
                existing_names = {nm for nm, _ in resolved_templates}
                for w in sorted(multi_weights):
                    rk = w - 1
                    if 1 <= rk <= max(eff_limit, max_klein):
                        k_name = f"A{rk}"
                        if k_name not in existing_names:
                            k_tmpl = Quiver(
                                [QuiverNode(rank=1), QuiverNode(rank=1)],
                                [(0, 1, w)],
                            )
                            resolved_templates.append((k_name, k_tmpl))
                            existing_names.add(k_name)

        g = self.quiver.graph
        gauge_vertices = [
            idx for idx in g.nodes() if not g.nodes[idx]["data"].is_flavor
        ]
        gauge_set = set(gauge_vertices)

        if resolved_templates and gauge_vertices:
            templates_by_sig: dict[
                tuple[int, int, tuple[int, ...]], list[tuple[str, Quiver]]
            ] = {}
            min_t_n = self.quiver.n + 1
            max_t_n = 0
            for name, template in resolved_templates:
                tn = template.n
                if tn > self.quiver.n:
                    continue
                min_t_n = min(min_t_n, tn)
                max_t_n = max(max_t_n, tn)
                t_sig = (
                    _non_loop_graph_signature(template.graph)
                    if include_submultiplicity
                    else (
                        tn,
                        template.graph.number_of_edges(),
                        tuple(sorted(d for _, d in template.graph.degree())),
                    )
                )
                templates_by_sig.setdefault(t_sig, []).append((name, template))

            if templates_by_sig and min_t_n <= max_t_n and (
                len(gauge_vertices) >= min_t_n
            ):
                seen_subs: set[tuple[str, tuple[tuple[int, int], ...]]] = set()
                seen_dec_equiv: set[tuple[str, str]] = set()
                visited_subsets: set[frozenset[int]] = set()
                current_layer: list[frozenset[int]] = []
                for idx in gauge_vertices:
                    fs = frozenset([idx])
                    current_layer.append(fs)
                    visited_subsets.add(fs)

                size = 1
                while size <= max_t_n and current_layer:
                    next_layer: list[frozenset[int]] = []
                    for nodes_subset in current_layer:
                        if self._nodes_touch_hyperedge(
                            self.quiver, nodes_subset
                        ):
                            continue
                        if size >= min_t_n and (
                            size >= 2
                            or any(
                                not g.nodes[i]["data"].is_rebalancing
                                for i in nodes_subset
                            )
                        ):
                            sub_view = g.subgraph(nodes_subset)
                            sub_sig = (
                                _non_loop_graph_signature(sub_view)
                                if include_submultiplicity
                                else (
                                    size,
                                    sub_view.number_of_edges(),
                                    tuple(
                                        sorted(
                                            d for _, d in sub_view.degree()
                                        )
                                    ),
                                )
                            )
                            cand_templates = templates_by_sig.get(sub_sig)
                            if cand_templates:
                                indices = sorted(nodes_subset)
                                sub = SubQuiver(
                                    self.quiver, indices, sub_view.copy()
                                )
                                for name, template in cand_templates:
                                    yield from self._probe_decorated_template(
                                        name,
                                        sub,
                                        template,
                                        algebra=algebra,
                                        keep_connected=keep_connected,
                                        include_submultiplicity=(
                                            include_submultiplicity
                                        ),
                                        allow_bad_quivers=allow_bad_quivers,
                                        is_sub_chain=name in sub_chain_names,
                                        seen_subs=seen_subs,
                                        seen_dec_equiv=seen_dec_equiv,
                                    )

                        if size < max_t_n:
                            expansions: set[int] = set()
                            for node in nodes_subset:
                                for nb in g.neighbors(node):
                                    if (
                                        nb in gauge_set
                                        and nb not in nodes_subset
                                    ):
                                        expansions.add(nb)
                            for nb in expansions:
                                nf = nodes_subset | {nb}
                                if nf not in visited_subsets:
                                    visited_subsets.add(nf)
                                    next_layer.append(nf)

                    current_layer = next_layer
                    size += 1

        if include_node_merging and templates is None:
            yield from self._iter_decorated_merges(
                algebra=algebra,
                keep_connected=keep_connected,
                allow_bad_quivers=allow_bad_quivers,
            )

    def _probe_decorated_template(
        self,
        name: str,
        sub: SubQuiver,
        template: Quiver,
        *,
        algebra: str | list[str] | None,
        keep_connected: bool,
        include_submultiplicity: bool,
        allow_bad_quivers: bool,
        is_sub_chain: bool,
        seen_subs: set[tuple[str, tuple[tuple[int, int], ...]]],
        seen_dec_equiv: set[tuple[str, str]],
    ) -> Generator[SubtractionMatch]:
        """Validate mappings of `(name, template)` on `sub` and yield matches.

        Args:
            name (str): Base template name.
            sub (SubQuiver): Candidate parent subquiver.
            template (Quiver): Candidate slice template.
            algebra (str | list[str] | None): Optional user slice filter.
            keep_connected (bool): Connectivity filter flag.
            include_submultiplicity (bool): Sub-multiplicity matching flag.
            allow_bad_quivers (bool): Allow `"Bad"` results flag.
            is_sub_chain (bool): Whether `name` is an OS `*_sub` chain.
            seen_subs (set[tuple[str, tuple[tuple[int, int], ...]]]): Seen
                `(base_name, node_rank_signature)` pairs.
            seen_dec_equiv (set[tuple[str, str]]): Seen `(eff_name, wl_hash)`
                pairs for matches touching decorated nodes.

        Yields:
            SubtractionMatch: Validated decorated subtraction match.
        """
        g = self.quiver.graph
        t_is_os = template.graph_type == "OS" or any(
            n.algebra in ("SO", "USp") for n in template.nodes
        )
        t_has_edges = template.graph.number_of_edges() >= 1

        for mapping in self._match_subgraph_for_subtraction(
            sub,
            template,
            include_submultiplicity=include_submultiplicity,
        ):
            if _violates_decorated_singleton_exclusivity(
                self.quiver, mapping.keys()
            ):
                continue
            valid_ranks = True
            has_parity_flip = False
            signature: list[tuple[int, int]] = []
            for q_idx, t_idx in mapping.items():
                q_data = g.nodes[q_idx]["data"]
                t_data = template.graph.nodes[t_idx]["data"]
                if q_data.algebra != t_data.algebra:
                    valid_ranks = False
                    break
                if t_is_os:
                    if q_data.N < t_data.N:
                        valid_ranks = False
                        break
                    if (q_data.N - t_data.N) % 2 != 0:
                        if q_data.algebra != "SO" or not t_has_edges:
                            valid_ranks = False
                            break
                        has_parity_flip = True
                elif q_data.rank < t_data.rank:
                    valid_ranks = False
                    break
                signature.append(
                    (q_idx, t_data.N if t_is_os else t_data.rank)
                )

            if not valid_ranks:
                continue

            sig_key = (name, tuple(sorted(signature)))
            if sig_key in seen_subs:
                continue

            with warnings.catch_warnings(record=True) as probe_warns:
                warnings.simplefilter("always", MqtoolsWarning)
                eff_name, cone_mult, res_cand = self._apply_decorated_slice(
                    name,
                    mapping,
                    template,
                    include_submultiplicity=include_submultiplicity,
                    allow_bad_quivers=True,
                )

            if algebra is not None:
                req_toks = (
                    [algebra] if isinstance(algebra, str) else list(algebra)
                )
                explicit_mults = [
                    int(m_d.group(1))
                    for tok in req_toks
                    if (m_d := re.match(r"^\s*(\d+)\s*\*?\s*[A-Za-z]", tok))
                ]
                if explicit_mults and cone_mult not in explicit_mults:
                    continue

            if keep_connected and res_cand.ncc > 1:
                continue
            if not allow_bad_quivers and res_cand.classify_quiver() == "Bad":
                continue
            if (
                t_is_os
                and (
                    not allow_bad_quivers
                    or has_parity_flip
                    or is_sub_chain
                )
                and _find_parity_anomalous_nodes(res_cand)
            ):
                continue
            if has_parity_flip and res_cand.classify_quiver() == "Bad":
                continue
            if is_sub_chain:
                if probe_warns:
                    continue
                if int(self.quiver.dim_cb - res_cand.dim_cb) != int(
                    template.dim_cb
                ):
                    continue

            seen_subs.add(sig_key)
            touches_decorated = any(
                g.nodes[qi]["data"].decoration is not None for qi in mapping
            )
            if touches_decorated:
                dec_eq_key = (
                    eff_name,
                    res_cand.get_wl_hash(include_rebalancing=False),
                )
                if dec_eq_key in seen_dec_equiv:
                    continue
                seen_dec_equiv.add(dec_eq_key)

            sub_with_mapping = copy.copy(sub)
            sub_with_mapping.mapping = mapping
            cached_res = res_cand if not probe_warns else None
            yield SubtractionMatch(
                (eff_name, sub_with_mapping, template),
                mode="subtract",
                deformer=self,
                multiplicity=cone_mult,
                result=cached_res,
            )

    def find_subtractions(
        self,
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        *,
        templates: (
            Quiver
            | list[tuple[str, Quiver]]
            | list[Quiver]
            | str
            | list[str]
            | None
        ) = None,
        include_kleinian: bool = True,
        include_submultiplicity: bool = True,
        include_exotic_slices: bool = True,
        include_node_merging: bool = True,
        allow_bad_quivers: bool = False,
    ) -> SubtractionMatchList:
        """Return all valid decorated subtractions and node-merging transitions.

        Args:
            rank_limit (int | None, optional): Maximum rank size of templates
                to consider (`None` scales automatically). Defaults to `None`.
            algebra (str | list[str] | None, optional): Optional slice or
                algebra filter (e.g. `"a2"`, `"2a2"`, `"A1"`, `"2A1"`, `"m"`).
                Defaults to `None`.
            keep_connected (bool, optional): If `True`, retain only
                subtractions that keep the quiver connected. Defaults to
                `False`.
            templates (Quiver | list | str | None, optional): Optional explicit
                template quiver(s) overriding the built-in catalog. Defaults to
                `None`.
            include_kleinian (bool, optional): Include Kleinian surface
                singularities (`A_m`, `D_m`). Defaults to `True`.
            include_submultiplicity (bool, optional): Enable loop-tolerant
                `U(1)` matching on `U(k)@` nodes and NSL multi-edge Kleinian
                matching. Defaults to `True`.
            include_exotic_slices (bool, optional): Include twisted affine and
                ICSS slices from `ElementarySliceQuivers`. Defaults to `True`.
            include_node_merging (bool, optional): Include Rule 3 decorated
                `U(1)` and `U(r)@` node merges (`(k + 1) * A_1`,
                `(k + 1) * m`). Defaults to `True`.
            allow_bad_quivers (bool, optional): If `False`, exclude `"Bad"`
                parents and resulting child quivers. Defaults to `False`.

        Returns:
            SubtractionMatchList: List of valid `SubtractionMatch` transitions.
        """
        return SubtractionMatchList(
            self._iter_decorated_subtractions(
                rank_limit=rank_limit,
                algebra=algebra,
                keep_connected=keep_connected,
                templates=templates,
                include_kleinian=include_kleinian,
                include_submultiplicity=include_submultiplicity,
                include_exotic_slices=include_exotic_slices,
                include_node_merging=include_node_merging,
                allow_bad_quivers=allow_bad_quivers,
            )
        )

    def apply_subtraction(
        self,
        subquiver: (
            SubQuiver | Quiver | SubtractionMatch | dict[int, int] | str | int
        ),
        template: Quiver | None = None,
        *,
        mapping: dict[int, int] | None = None,
        rank_limit: int | None = None,
        keep_connected: bool = False,
        include_kleinian: bool = True,
        include_submultiplicity: bool = True,
        include_exotic_slices: bool = True,
        include_node_merging: bool = True,
        allow_bad_quivers: bool = False,
    ) -> Quiver:
        """Apply a decorated slice subtraction or decorated node merge.

        Args:
            subquiver (Any): Target transition specification
                (`SubtractionMatch`, `str`, `int`, `Quiver`, `dict`, or
                `SubQuiver`).
            template (Quiver | None, optional): Explicit template quiver when
                `subquiver` is a mapping `dict` or `SubQuiver`. Defaults to
                `None`.
            mapping (dict[int, int] | None, optional): Explicit node mapping
                `{q_idx: t_idx}` when `subquiver` is a standalone `Quiver`.
                Defaults to `None`.
            rank_limit (int | None, optional): Maximum rank bound when
                resolving by `str` or `int`. Defaults to `None`.
            keep_connected (bool, optional): Connectivity filter when resolving
                by `str` or `int`. Defaults to `False`.
            include_kleinian (bool, optional): Include Kleinian slices when
                resolving by `str` or `int`. Defaults to `True`.
            include_submultiplicity (bool, optional): Allow loop-tolerant
                `U(1)` subtraction on `U(k)@` nodes. Defaults to `True`.
            include_exotic_slices (bool, optional): Include exotic ICSS and
                twisted affine slices when resolving by `str` or `int`.
                Defaults to `True`.
            include_node_merging (bool, optional): Include Rule 3 decorated
                node merges when resolving by `str` or `int`. Defaults to
                `True`.
            allow_bad_quivers (bool, optional): If `False`, raise `ValueError`
                if the parent or resulting child quiver is `"Bad"`. Defaults to
                `False`.

        Returns:
            Quiver: Post-subtraction or post-merge decorated `Quiver`.

        Raises:
            TypeError: If `template` is not a `Quiver` instance.
            ValueError: If no matching subtraction is found or validation
                fails.
            IndexError: If an integer index is out of range.
        """
        if not allow_bad_quivers and self.quiver.classify_quiver() == "Bad":
            raise ValueError(
                "Parent quiver is classified as 'Bad'; pass "
                "allow_bad_quivers=True to perform decorated subtraction on "
                "bad quivers."
            )

        if isinstance(subquiver, SubtractionMatch):
            merge_spec = getattr(subquiver, "_merge_spec", None)
            if (
                subquiver._result is not None
                and subquiver._deformer is self
                and not self._nodes_touch_hyperedge(
                    self.quiver, subquiver.mapping.keys()
                )
                and (
                    allow_bad_quivers
                    or subquiver._result.classify_quiver() != "Bad"
                )
            ):
                return subquiver._result
            if isinstance(merge_spec, _MergeSpec):
                return self._apply_merge_spec(
                    merge_spec, allow_bad_quivers=allow_bad_quivers
                )
            base_nm = re.sub(r"^\d+", "", subquiver.name.strip()) or "custom"
            _, _, res_m = self._apply_decorated_slice(
                base_nm,
                subquiver.mapping,
                subquiver.template,
                include_submultiplicity=include_submultiplicity,
                allow_bad_quivers=allow_bad_quivers,
            )
            return res_m

        if isinstance(subquiver, int) and not isinstance(subquiver, bool):
            matches = self.find_subtractions(
                rank_limit=rank_limit,
                keep_connected=keep_connected,
                include_kleinian=include_kleinian,
                include_submultiplicity=include_submultiplicity,
                include_exotic_slices=include_exotic_slices,
                include_node_merging=include_node_merging,
                allow_bad_quivers=allow_bad_quivers,
            )
            return self.apply_subtraction(
                matches[subquiver],
                include_submultiplicity=include_submultiplicity,
                allow_bad_quivers=allow_bad_quivers,
            )

        if isinstance(subquiver, str):
            matches = self.find_subtractions(
                rank_limit=rank_limit,
                algebra=subquiver,
                keep_connected=keep_connected,
                include_kleinian=include_kleinian,
                include_submultiplicity=include_submultiplicity,
                include_exotic_slices=include_exotic_slices,
                include_node_merging=include_node_merging,
                allow_bad_quivers=allow_bad_quivers,
            )
            if not matches:
                matches = self.find_subtractions(
                    rank_limit=rank_limit,
                    keep_connected=keep_connected,
                    include_kleinian=include_kleinian,
                    include_submultiplicity=include_submultiplicity,
                    include_exotic_slices=include_exotic_slices,
                    include_node_merging=include_node_merging,
                    allow_bad_quivers=allow_bad_quivers,
                )
            matched = _find_decorated_match_by_name(matches, subquiver)
            return self.apply_subtraction(
                matched,
                include_submultiplicity=include_submultiplicity,
                allow_bad_quivers=allow_bad_quivers,
            )

        if isinstance(subquiver, dict):
            if template is None:
                raise ValueError(
                    "Template quiver must be provided when applying a mapping "
                    "dictionary."
                )
            _, _, res_d = self._apply_decorated_slice(
                "custom",
                subquiver,
                template,
                include_submultiplicity=include_submultiplicity,
                allow_bad_quivers=allow_bad_quivers,
            )
            return res_d

        if isinstance(subquiver, SubQuiver):
            if getattr(subquiver, "mapping", None) is None:
                raise ValueError(
                    "SubQuiver must have mapping. Use find_subtractions."
                )
            if template is None:
                raise ValueError(
                    "Template quiver must be provided when applying a "
                    "SubQuiver."
                )
            _, _, res_sq = self._apply_decorated_slice(
                "custom",
                subquiver.mapping,
                template,
                include_submultiplicity=include_submultiplicity,
                allow_bad_quivers=allow_bad_quivers,
            )
            return res_sq

        if isinstance(subquiver, Quiver):
            if mapping is not None:
                _, _, res_q = self._apply_decorated_slice(
                    "custom",
                    mapping,
                    subquiver,
                    include_submultiplicity=include_submultiplicity,
                    allow_bad_quivers=allow_bad_quivers,
                )
                return res_q
            matches = self.find_subtractions(
                templates=subquiver,
                keep_connected=keep_connected,
                include_submultiplicity=include_submultiplicity,
                include_node_merging=False,
                allow_bad_quivers=allow_bad_quivers,
            )
            if not matches:
                raise ValueError(
                    "No valid decorated subtraction found for the provided "
                    "template Quiver."
                )
            return self.apply_subtraction(
                matches[0],
                include_submultiplicity=include_submultiplicity,
                allow_bad_quivers=allow_bad_quivers,
            )

        raise ValueError(f"Unsupported subtraction target {subquiver!r}.")


def available_decorated_subtractions(
    quiver: Quiver | str,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    templates: Any = None,
    include_kleinian: bool = True,
    include_submultiplicity: bool = True,
    include_exotic_slices: bool = True,
    include_node_merging: bool = True,
    allow_bad_quivers: bool = False,
    rebalancing_mode: str = "unitary",
    warn: bool = True,
) -> SubtractionMatchList:
    """Return all valid decorated quiver subtractions and node merges.

    Automatically unframes eligible framed unitary quivers via Crawley--Boevey
    unframing before running `DecoratedQuiverSubtraction`.

    Args:
        quiver (Quiver | str): Parent magnetic quiver or linear quiver string.
        rank_limit (int | None, optional): Maximum Cartan rank of templates to
            consider (`None` scales automatically). Defaults to `None`.
        algebra (str | list[str] | None, optional): Optional slice or algebra
            filter (e.g. `"a2"`, `"2a2"`, `"A1"`, `"2A1"`, `"m"`). Defaults to
            `None`.
        keep_connected (bool, optional): If `True`, retain only transitions
            that keep the quiver connected. Defaults to `False`.
        templates (Any, optional): Optional custom template `Quiver` or list of
            `(name, Quiver)` pairs. Defaults to `None`.
        include_kleinian (bool, optional): Include Kleinian surface
            singularities (`A_m`, `D_m`). Defaults to `True`.
        include_submultiplicity (bool, optional): Enable loop-tolerant `U(1)`
            matching and NSL multi-edge Kleinian matching. Defaults to `True`.
        include_exotic_slices (bool, optional): Include twisted affine and ICSS
            elementary slices. Defaults to `True`.
        include_node_merging (bool, optional): Include Rule 3 decorated `U(1)`
            and `U(r)@` node merges. Defaults to `True`.
        allow_bad_quivers (bool, optional): If `False`, exclude `"Bad"` parents
            and children. Defaults to `False`.
        rebalancing_mode (str, optional): Rebalancing convention (`"unitary"`,
            `"orthosymplectic"`, or `"flavor"`). Defaults to `"unitary"`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
            notices. Defaults to `True`.

    Returns:
        SubtractionMatchList: List of valid `SubtractionMatch` transitions.
    """
    q = _coerce_input_quiver(quiver)
    ctx = nullcontext() if warn else utils.mute_warnings()
    with ctx:
        prepared = q._prepare_for_deformation()
        engine = DecoratedQuiverSubtraction(
            prepared, rebalancing_mode=rebalancing_mode, warn=warn
        )
        return engine.find_subtractions(
            rank_limit=rank_limit,
            algebra=algebra,
            keep_connected=keep_connected,
            templates=templates,
            include_kleinian=include_kleinian,
            include_submultiplicity=include_submultiplicity,
            include_exotic_slices=include_exotic_slices,
            include_node_merging=include_node_merging,
            allow_bad_quivers=allow_bad_quivers,
        )


def decorated_subtract(
    quiver: Quiver | str,
    target: Any = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    template: Quiver | None = None,
    mapping: dict[int, int] | None = None,
    templates: Any = None,
    include_kleinian: bool = True,
    include_submultiplicity: bool = True,
    include_exotic_slices: bool = True,
    include_node_merging: bool = True,
    allow_bad_quivers: bool = False,
    rebalancing_mode: str = "unitary",
    warn: bool = True,
) -> Quiver | list[tuple[str, Quiver]]:
    """Apply a decorated quiver subtraction or decorated node merge to `quiver`.

    When `target` is `None` (and `template` is `None`), evaluates and returns
    all available `(transition_name, child_quiver)` pairs. Otherwise applies
    the specified transition and returns the resulting `Quiver`.

    Args:
        quiver (Quiver | str): Parent magnetic quiver or linear quiver string.
        target (str | int | Quiver | SubtractionMatch | dict | None, optional):
            Target slice name (e.g. `"a2"`, `"2a2"`, `"A1"`, `"2A1"`, `"m"`),
            match index, template `Quiver`, mapping `dict`, or
            `SubtractionMatch`. Defaults to `None`.
        rank_limit (int | None, optional): Maximum Cartan rank bound. Defaults
            to `None`.
        algebra (str | list[str] | None, optional): Optional slice filter when
            `target` is `None`. Defaults to `None`.
        keep_connected (bool, optional): If `True`, retain only connected
            results. Defaults to `False`.
        template (Quiver | None, optional): Explicit template quiver when
            `target` is a mapping `dict` or `SubQuiver` (or when `target` is
            omitted and `mapping` is given). Defaults to `None`.
        mapping (dict[int, int] | None, optional): Explicit node mapping
            `{q_idx: t_idx}`. Defaults to `None`.
        templates (Any, optional): Optional custom template catalog when
            `target` is `None`. Defaults to `None`.
        include_kleinian (bool, optional): Include Kleinian slices. Defaults to
            `True`.
        include_submultiplicity (bool, optional): Enable loop-tolerant `U(1)`
            and NSL multi-edge matching. Defaults to `True`.
        include_exotic_slices (bool, optional): Include twisted affine and ICSS
            elementary slices. Defaults to `True`.
        include_node_merging (bool, optional): Include Rule 3 decorated node
            merges. Defaults to `True`.
        allow_bad_quivers (bool, optional): If `False`, reject `"Bad"` parents
            and children. Defaults to `False`.
        rebalancing_mode (str, optional): Rebalancing convention (`"unitary"`,
            `"orthosymplectic"`, or `"flavor"`). Defaults to `"unitary"`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
            notices. Defaults to `True`.

    Returns:
        Quiver | list[tuple[str, Quiver]]: Residual `Quiver` when `target` (or
            `template`) is provided, or list of `(transition_name,
            child_quiver)` pairs when `target` is `None`.
    """
    q = _coerce_input_quiver(quiver)
    ctx = nullcontext() if warn else utils.mute_warnings()
    with ctx:
        prepared, idx_map = q._prepare_for_deformation_with_map()
        remapped_mapping, _, remapped_target = q._remap_deformation_indices(
            idx_map,
            mapping=mapping,
            target=target,
        )
        engine = DecoratedQuiverSubtraction(
            prepared, rebalancing_mode=rebalancing_mode, warn=warn
        )
        if remapped_target is None and template is not None:
            return engine.apply_subtraction(
                template,
                mapping=remapped_mapping,
                keep_connected=keep_connected,
                include_kleinian=include_kleinian,
                include_submultiplicity=include_submultiplicity,
                include_exotic_slices=include_exotic_slices,
                include_node_merging=include_node_merging,
                allow_bad_quivers=allow_bad_quivers,
            )
        if remapped_target is None:
            matches = engine.find_subtractions(
                rank_limit=rank_limit,
                algebra=algebra,
                keep_connected=keep_connected,
                templates=templates,
                include_kleinian=include_kleinian,
                include_submultiplicity=include_submultiplicity,
                include_exotic_slices=include_exotic_slices,
                include_node_merging=include_node_merging,
                allow_bad_quivers=allow_bad_quivers,
            )
            return [
                (m.name, res)
                for m in matches
                if (res := m.apply(allow_bad_quivers=allow_bad_quivers))
                is not None
            ]
        return engine.apply_subtraction(
            remapped_target,
            template=template,
            mapping=remapped_mapping,
            rank_limit=rank_limit,
            keep_connected=keep_connected,
            include_kleinian=include_kleinian,
            include_submultiplicity=include_submultiplicity,
            include_exotic_slices=include_exotic_slices,
            include_node_merging=include_node_merging,
            allow_bad_quivers=allow_bad_quivers,
        )


__all__ = [
    "DecoratedQuiverSubtraction",
    "available_decorated_subtractions",
    "decorated_subtract",
]
