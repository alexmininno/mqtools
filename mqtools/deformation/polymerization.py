"""Quiver polymerization, quiver extension, unified quotients, and fusion.

Implements unitary, non-simply-laced (NSL), orthosymplectic (OS), mixed
`ON^0`, and `Spin(K)` chain and cyclic quiver polymerizations
(`arXiv:2406.11561`, `arXiv:2601.10826`, `arXiv:2608.06451`,
`arXiv:2608.11482`), incomplete-Higgsing quiver extension (`quiver_extend`),
flavor-node fusion (`fuse_quivers`), and the unified hyper-Kahler quotient
dispatcher (`hk_quotient`).
"""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import networkx as nx

from ..core import QuiverNode, _remap_hs_kwargs, _require_int_not_bool
from ..physics import (
    _compute_gauge_lacing_ratios,
    _get_quiver_hyperedges,
    _unpack_edge_channels,
    _unpack_self_loop_channels,
)
from ..quiver import Quiver


__all__ = [
    "PolymerizationLeg",
    "available_polymerizations",
    "chain_polymerize",
    "cyclic_polymerize",
    "find_maximal_legs",
    "fuse_quivers",
    "hk_quotient",
    "polymerize_quivers",
    "quiver_extend",
]


@dataclass(frozen=True)
class PolymerizationLeg:
    """External balanced leg candidate for chain or cyclic polymerization.

    Attributes:
        group (str): Canonical group supported by the leg (for example
            `"SU(3)"`, `"U(2)"`, `"SO(4)"`, `"SO(5)"`, `"USp(4)"`, or
            `"Spin(4)"`).
        family (str): Leg family classifier (`"unitary"`, `"os"`, or
            `"spin"`).
        nodes (tuple[int, ...]): Ordered vertex indices from the external leaf
            inward to `peak_node` (`nodes[-1] == peak_node`).
        ranks (tuple[int, ...]): Cartan ranks along `nodes`.
        peak_node (int): Innermost node index of the leg (`nodes[-1]`), which
            is superimposed during polymerization while `nodes[:-1]` are
            amputated.
        lacing_ratio (Fraction): Normalized positive root-length lacing ratio
            (`>= 1`) of the leg within its connected gauge component.
    """

    group: str
    family: str
    nodes: tuple[int, ...]
    ranks: tuple[int, ...]
    peak_node: int
    lacing_ratio: Fraction = Fraction(1, 1)



def _coerce_quiver(quiver: Quiver | str, name: str = "quiver") -> Quiver:
    """Coerce a `Quiver` instance or linear quiver string into a `Quiver`.

    Args:
        quiver (Quiver | str): Input `Quiver` object or string specification.
        name (str, optional): Parameter name for error reporting. Defaults to
            `"quiver"`.

    Returns:
        Quiver: Validated `Quiver` instance.

    Raises:
        TypeError: If `quiver` is neither a `Quiver` instance nor a `str`.
    """
    if isinstance(quiver, str):
        return Quiver(quiver)
    if not isinstance(quiver, Quiver):
        raise TypeError(
            f"Expected Quiver instance or quiver string for {name}, "
            f"got {type(quiver).__name__}."
        )
    return quiver


def _parse_polymerization_group(
    group: str,
) -> tuple[str, str, int]:
    """Parse a polymerization group token into `(canonical, kind, param)`.

    Args:
        group (str): Group specification such as `"SU(3)"`, `"U(2)"`,
            `"SO(4)"`, `"O(4)"`, `"SO(5)"`, `"USp(4)"`, `"Sp(2)"`,
            `"Spin(4)"`, `"A2"`, `"B2"`, `"C2"`, or `"D2"`.

    Returns:
        tuple[str, str, int]: Triple `(canonical_group, kind, param)` where
        `kind` is one of `"SU"`, `"U"`, `"SO_even"`, `"SO_odd"`, `"USp"`, or
        `"Spin"`, and `param` is `k` (for `SU(k)`/`U(k)`), `r` (for
        `SO(2r)`/`SO(2r+1)`/`USp(2r)`), or `K` (for `Spin(K)`).

    Raises:
        TypeError: If `group` is not a string.
        ValueError: If `group` is empty or does not match a supported Lie
            group token.
    """
    if not isinstance(group, str):
        raise TypeError(
            f"group must be a string, got {type(group).__name__}: {group!r}."
        )
    compact = re.sub(r"\s+", "", group.strip())
    if not compact:
        raise ValueError("group must be a non-empty Lie group string.")

    m_su = re.match(r"^SU\((\d+)\)$", compact, re.IGNORECASE)
    if m_su:
        k_val = int(m_su.group(1))
        if k_val < 1:
            raise ValueError(f"SU(k) requires k >= 1, got {group!r}.")
        return f"SU({k_val})", "SU", k_val

    m_u = re.match(r"^U\((\d+)\)$", compact, re.IGNORECASE)
    if m_u:
        k_val = int(m_u.group(1))
        if k_val < 1:
            raise ValueError(f"U(k) requires k >= 1, got {group!r}.")
        return f"U({k_val})", "U", k_val

    m_spin = re.match(r"^Spin\((\d+)\)$", compact, re.IGNORECASE)
    if m_spin:
        k_val = int(m_spin.group(1))
        if k_val < 2:
            raise ValueError(f"Spin(K) requires K >= 2, got {group!r}.")
        return f"Spin({k_val})", "Spin", k_val

    m_so = re.match(r"^S?O\((\d+)\)$", compact, re.IGNORECASE)
    if m_so:
        n_val = int(m_so.group(1))
        if n_val < 2:
            raise ValueError(f"SO(N) requires N >= 2, got {group!r}.")
        if n_val % 2 == 0:
            r_val = n_val // 2
            return f"SO({n_val})", "SO_even", r_val
        r_val = (n_val - 1) // 2
        return f"SO({n_val})", "SO_odd", r_val

    m_usp = re.match(r"^USp\((\d+)\)$", compact, re.IGNORECASE)
    if m_usp:
        n_val = int(m_usp.group(1))
        if n_val < 2 or n_val % 2 != 0:
            raise ValueError(
                f"USp(2r) requires positive even 2r, got {group!r}."
            )
        return f"USp({n_val})", "USp", n_val // 2

    m_sp = re.match(r"^Sp\((\d+)\)$", compact, re.IGNORECASE)
    if m_sp:
        r_val = int(m_sp.group(1))
        if r_val < 1:
            raise ValueError(f"Sp(r) requires r >= 1, got {group!r}.")
        return f"USp({2 * r_val})", "USp", r_val

    m_cartan = re.match(r"^([ABCD])_?(\d+)$", compact, re.IGNORECASE)
    if m_cartan:
        fam = m_cartan.group(1).upper()
        rk = int(m_cartan.group(2))
        if rk < 1:
            raise ValueError(f"Cartan rank must be >= 1, got {group!r}.")
        if fam == "A":
            return f"SU({rk + 1})", "SU", rk + 1
        if fam == "B":
            return f"SO({2 * rk + 1})", "SO_odd", rk
        if fam == "C":
            return f"USp({2 * rk})", "USp", rk
        return f"SO({2 * rk})", "SO_even", rk

    raise ValueError(
        f"Unsupported polymerization group {group!r}. Expected 'SU(k)', "
        "'U(k)', 'SO(N)', 'USp(2r)', or 'Spin(K)'."
    )


def _group_dimension(kind: str, param: int) -> int:
    """Return the Lie algebra dimension for parsed `(kind, param)`.

    Args:
        kind (str): Parsed group kind (`"SU"`, `"U"`, `"SO_even"`, `"SO_odd"`,
            `"USp"`, or `"Spin"`).
        param (int): Parsed integer group parameter.

    Returns:
        int: Dimension `dim(G)` of the Lie group.
    """
    if kind == "SU":
        return max(0, param * param - 1)
    if kind == "U":
        return param * param
    if kind == "SO_even":
        return param * (2 * param - 1)
    if kind in ("SO_odd", "USp"):
        return param * (2 * param + 1)
    # kind == "Spin": param is K in Spin(K)
    return param * (param - 1) // 2


def _is_unit_simply_laced_edge(quiver: Quiver, u: int, v: int) -> bool:
    """Check whether `(u, v)` is a single unit-charge simply-laced bond.

    Args:
        quiver (Quiver): Host quiver.
        u (int): First vertex index.
        v (int): Second vertex index.

    Returns:
        bool: `True` iff `(u, v)` exists with a single channel `(1, 1, 1)`.
    """
    if u == v or not quiver.graph.has_edge(u, v):
        return False
    w = quiver.graph.edges[u, v].get("weight", 1)
    nu = quiver.graph.nodes[u]["data"]
    nv = quiver.graph.nodes[v]["data"]
    channels = _unpack_edge_channels(w, u, v, nu.is_flavor, nv.is_flavor)
    return channels == [(1, 1, 1)]


def _non_self_neighbors(quiver: Quiver, u: int) -> list[int]:
    """Return sorted distinct neighbor indices `v != u` in `quiver.graph`.

    Args:
        quiver (Quiver): Host quiver.
        u (int): Vertex index.

    Returns:
        list[int]: Sorted neighbor indices excluding `u`.
    """
    return sorted(nb for nb in quiver.graph.neighbors(u) if nb != u)


def _discover_raw_maximal_legs(
    quiver: Quiver,
) -> list[tuple[str, str, tuple[int, ...], tuple[int, ...], Fraction]]:
    """Discover all raw maximal unitary and orthosymplectic external legs.

    Args:
        quiver (Quiver): Host quiver to scan.

    Returns:
        list[tuple[str, str, tuple[int, ...], tuple[int, ...], Fraction]]:
        Tuples `(raw_subtype, default_group, nodes, ranks, lacing_ratio)`
        where `raw_subtype` is `"unitary"`, `"os_even"`, or `"os_odd"`.
    """
    abs_ratios, _, _ = _compute_gauge_lacing_ratios(quiver)
    he_nodes = {
        u for he in _get_quiver_hyperedges(quiver) for u in he["nodes"]
    }
    raw_legs: list[
        tuple[str, str, tuple[int, ...], tuple[int, ...], Fraction]
    ] = []

    for leaf in sorted(quiver.graph.nodes()):
        nd = quiver.graph.nodes[leaf]["data"]
        if (
            nd.is_flavor
            or leaf in he_nodes
            or quiver.graph.has_edge(leaf, leaf)
        ):
            continue
        nbs = _non_self_neighbors(quiver, leaf)
        if any(quiver.graph.nodes[nb]["data"].is_flavor for nb in nbs):
            continue
        if len(nbs) > 1:
            continue

        # 1. Unitary external leg starting at U(1)
        if nd.algebra == "U" and nd.N == 1:
            path = [leaf]
            ranks = [1]
            curr = leaf
            prev = -1
            step = 1
            while True:
                c_nbs = [
                    nb
                    for nb in _non_self_neighbors(quiver, curr)
                    if nb != prev
                ]
                if (
                    curr in he_nodes
                    or quiver.graph.has_edge(curr, curr)
                    or len(c_nbs) != 1
                ):
                    break
                nxt = c_nbs[0]
                nxt_d = quiver.graph.nodes[nxt]["data"]
                if (
                    nxt_d.is_flavor
                    or nxt_d.algebra != "U"
                    or step + 1 != nxt_d.N
                    or not _is_unit_simply_laced_edge(quiver, curr, nxt)
                ):
                    break
                path.append(nxt)
                ranks.append(int(nxt_d.rank))
                prev = curr
                curr = nxt
                step += 1

            k_len = len(path)
            def_grp = "U(1)" if k_len == 1 else f"SU({k_len})"
            ratio = abs_ratios.get(path[-1], Fraction(1, 1))
            raw_legs.append(
                ("unitary", def_grp, tuple(path), tuple(ranks), ratio)
            )
            continue

        # 2. Even D-C orthosymplectic staircase starting at D_1 = SO(2)
        if nd.algebra == "SO" and nd.N == 2:
            path = [leaf]
            ranks = [int(nd.rank)]
            curr = leaf
            prev = -1
            s_idx = 0
            while True:
                c_nbs = [
                    nb
                    for nb in _non_self_neighbors(quiver, curr)
                    if nb != prev
                ]
                if (
                    curr in he_nodes
                    or quiver.graph.has_edge(curr, curr)
                    or len(c_nbs) != 1
                ):
                    break
                nxt = c_nbs[0]
                nxt_d = quiver.graph.nodes[nxt]["data"]
                next_s = s_idx + 1
                exp_alg = "SO" if next_s % 2 == 0 else "USp"
                exp_n = 2 * ((next_s // 2) + 1)
                if (
                    nxt_d.is_flavor
                    or nxt_d.algebra != exp_alg
                    or exp_n != nxt_d.N
                    or not _is_unit_simply_laced_edge(quiver, curr, nxt)
                ):
                    break
                path.append(nxt)
                ranks.append(int(nxt_d.rank))
                prev = curr
                curr = nxt
                s_idx = next_s

            peak_d = quiver.graph.nodes[path[-1]]["data"]
            if peak_d.algebra == "SO":
                def_grp = f"SO({peak_d.N})"
            else:
                def_grp = f"SO({peak_d.N + 1})"
            ratio = abs_ratios.get(path[-1], Fraction(1, 1))
            raw_legs.append(
                ("os_even", def_grp, tuple(path), tuple(ranks), ratio)
            )
            continue

        # 3. Odd B-C orthosymplectic staircase starting at SO(1)
        if nd.algebra == "SO" and nd.N == 1:
            path = [leaf]
            ranks = [0]
            curr = leaf
            prev = -1
            s_idx = 0
            while True:
                c_nbs = [
                    nb
                    for nb in _non_self_neighbors(quiver, curr)
                    if nb != prev
                ]
                if (
                    curr in he_nodes
                    or quiver.graph.has_edge(curr, curr)
                    or len(c_nbs) != 1
                ):
                    break
                nxt = c_nbs[0]
                nxt_d = quiver.graph.nodes[nxt]["data"]
                next_s = s_idx + 1
                exp_alg = "USp" if next_s % 2 == 1 else "SO"
                exp_n = (
                    2 * ((next_s + 1) // 2)
                    if exp_alg == "USp"
                    else 2 * (next_s // 2) + 1
                )
                if (
                    nxt_d.is_flavor
                    or nxt_d.algebra != exp_alg
                    or exp_n != nxt_d.N
                    or not _is_unit_simply_laced_edge(quiver, curr, nxt)
                ):
                    break
                path.append(nxt)
                ranks.append(int(nxt_d.rank))
                prev = curr
                curr = nxt
                s_idx = next_s

            if (
                len(path) >= 4
                and quiver.graph.nodes[path[-1]]["data"].algebra == "USp"
            ):
                path = path[:-1]
                ranks = ranks[:-1]
            if (
                len(path) >= 3
                and quiver.graph.nodes[path[-1]]["data"].algebra == "SO"
            ):
                r_usp = quiver.graph.nodes[path[-1]]["data"].rank
                def_grp = f"USp({2 * r_usp})"
                ratio = abs_ratios.get(path[-1], Fraction(1, 1))
                raw_legs.append(
                    ("os_odd", def_grp, tuple(path), tuple(ranks), ratio)
                )

    return raw_legs


def find_maximal_legs(
    quiver: Quiver | str,
    group: str | None = None,
) -> list[PolymerizationLeg]:
    """Find external balanced legs in `quiver` compatible with polymerization.

    When `group` is `None`, returns all maximal external unitary (`U(1) - U(2)
    - ... - U(k)`) and orthosymplectic (`SO(2) - USp(2) - SO(4) - ...` or
    `SO(1) - USp(2) - SO(3) - ... - SO(2r+1)`) legs together with their
    normalized root-length lacing ratios. When `group` is provided, filters
    and truncates each compatible external leg to the exact prefix required to
    gauge `group`.

    Args:
        quiver (Quiver | str): Input magnetic quiver or linear quiver string.
        group (str | None, optional): Optional Lie group filter (`"SU(k)"`,
            `"U(k)"`, `"SO(2r)"`, `"SO(2r+1)"`, `"USp(2r)"`, or `"Spin(K)"`).
            Defaults to `None`.

    Returns:
        list[PolymerizationLeg]: Discovered external `PolymerizationLeg`
        descriptors ordered by external leaf node index.

    Raises:
        TypeError: If `quiver` or `group` has an invalid type.
        ValueError: If `group` is not a recognized polymerization group.
    """
    q = _coerce_quiver(quiver)
    raw = _discover_raw_maximal_legs(q)
    if group is None:
        out: list[PolymerizationLeg] = []
        for subtype, def_grp, nodes, ranks, ratio in raw:
            fam = "unitary" if subtype == "unitary" else "os"
            out.append(
                PolymerizationLeg(
                    group=def_grp,
                    family=fam,
                    nodes=nodes,
                    ranks=ranks,
                    peak_node=nodes[-1],
                    lacing_ratio=ratio,
                )
            )
        return out

    canon_grp, kind, param = _parse_polymerization_group(group)
    matched: list[PolymerizationLeg] = []

    for subtype, _def_grp, nodes, ranks, ratio in raw:
        if kind in ("SU", "U") and subtype == "unitary":
            if len(nodes) >= param:
                sub_n = nodes[:param]
                sub_r = ranks[:param]
                matched.append(
                    PolymerizationLeg(
                        group=canon_grp,
                        family="unitary",
                        nodes=sub_n,
                        ranks=sub_r,
                        peak_node=sub_n[-1],
                        lacing_ratio=ratio,
                    )
                )
        elif kind == "SO_even" and subtype == "os_even":
            req_len = 2 * param - 1
            if len(nodes) >= req_len:
                sub_n = nodes[:req_len]
                sub_r = ranks[:req_len]
                matched.append(
                    PolymerizationLeg(
                        group=canon_grp,
                        family="os",
                        nodes=sub_n,
                        ranks=sub_r,
                        peak_node=sub_n[-1],
                        lacing_ratio=ratio,
                    )
                )
        elif kind == "SO_odd" and subtype == "os_even":
            req_len = 2 * param
            if len(nodes) >= req_len:
                sub_n = nodes[:req_len]
                sub_r = ranks[:req_len]
                matched.append(
                    PolymerizationLeg(
                        group=canon_grp,
                        family="os",
                        nodes=sub_n,
                        ranks=sub_r,
                        peak_node=sub_n[-1],
                        lacing_ratio=ratio,
                    )
                )
        elif kind == "USp" and subtype == "os_odd":
            req_len = 2 * param + 1
            if len(nodes) >= req_len:
                sub_n = nodes[:req_len]
                sub_r = ranks[:req_len]
                matched.append(
                    PolymerizationLeg(
                        group=canon_grp,
                        family="os",
                        nodes=sub_n,
                        ranks=sub_r,
                        peak_node=sub_n[-1],
                        lacing_ratio=ratio,
                    )
                )
        elif kind == "Spin" and subtype == "os_even":
            req_len = param - 1
            if len(nodes) >= req_len:
                sub_n = nodes[:req_len]
                sub_r = ranks[:req_len]
                matched.append(
                    PolymerizationLeg(
                        group=canon_grp,
                        family="spin",
                        nodes=sub_n,
                        ranks=sub_r,
                        peak_node=sub_n[-1],
                        lacing_ratio=ratio,
                    )
                )

    # Low-rank isomorphism fallback USp(2) ~= Spin(3), USp(4) ~= Spin(5)
    if not matched and kind == "USp":
        req_len = 2 * param
        for subtype, _def_grp, nodes, ranks, ratio in raw:
            if subtype == "os_even" and len(nodes) >= req_len:
                sub_n = nodes[:req_len]
                sub_r = ranks[:req_len]
                matched.append(
                    PolymerizationLeg(
                        group=canon_grp,
                        family="os",
                        nodes=sub_n,
                        ranks=sub_r,
                        peak_node=sub_n[-1],
                        lacing_ratio=ratio,
                    )
                )

    return matched


def _validate_explicit_leg(
    quiver: Quiver,
    seq: Sequence[int],
    group: str | None,
) -> PolymerizationLeg:
    """Validate and orient an explicit node sequence `seq` as a leg.

    Args:
        quiver (Quiver): Host quiver containing `seq`.
        seq (Sequence[int]): Node indices along the candidate leg.
        group (str | None): Optional requested group token.

    Returns:
        PolymerizationLeg: Validated `PolymerizationLeg` instance.

    Raises:
        TypeError: If an entry of `seq` is not an integer.
        ValueError: If `seq` is empty, disconnected, or violates leg balance
            and algebra rules.
    """
    nodes_raw = [_require_int_not_bool(u, "leg node") for u in seq]
    if not nodes_raw:
        raise ValueError("Explicit polymerization leg cannot be empty.")
    if len(set(nodes_raw)) != len(nodes_raw):
        raise ValueError(f"Leg contains duplicate node indices: {nodes_raw!r}.")
    for u in nodes_raw:
        if u not in quiver.graph:
            raise ValueError(f"Leg references unknown node index {u}.")
        if quiver.graph.nodes[u]["data"].is_flavor:
            raise ValueError(f"Leg node {u} cannot be a flavor node.")

    if len(nodes_raw) >= 2:
        d_first = quiver.graph.nodes[nodes_raw[0]]["data"]
        d_last = quiver.graph.nodes[nodes_raw[-1]]["data"]
        deg_first = len(_non_self_neighbors(quiver, nodes_raw[0]))
        deg_last = len(_non_self_neighbors(quiver, nodes_raw[-1]))
        if (d_first.N > d_last.N) or (
            d_first.N == d_last.N and deg_first > 1 and deg_last == 1
        ):
            nodes_raw = list(reversed(nodes_raw))

    abs_ratios, _, comps = _compute_gauge_lacing_ratios(quiver)
    for comp_nodes, c_ok in comps:
        if not c_ok and any(u in comp_nodes for u in nodes_raw):
            raise ValueError(
                "Quiver contains an inconsistent non-simply-laced gauge cycle."
            )
    he_nodes = {
        u for he in _get_quiver_hyperedges(quiver) for u in he["nodes"]
    }

    for pos, u in enumerate(nodes_raw[:-1]):
        if u in he_nodes or quiver.graph.has_edge(u, u):
            raise ValueError(
                f"Amputated tail node {u} cannot carry self-loops or "
                "hyperedges."
            )
        nbs = _non_self_neighbors(quiver, u)
        exp_deg = 1 if pos == 0 else 2
        if len(nbs) != exp_deg:
            raise ValueError(
                f"Amputated tail node {u} must have degree {exp_deg}, "
                f"got {len(nbs)}."
            )
        if not _is_unit_simply_laced_edge(quiver, u, nodes_raw[pos + 1]):
            raise ValueError(
                f"Leg bond ({u}, {nodes_raw[pos + 1]}) must be a unit-weight "
                "simply-laced edge."
            )

    algs = [quiver.graph.nodes[u]["data"].algebra for u in nodes_raw]
    ns_vals = [quiver.graph.nodes[u]["data"].N for u in nodes_raw]
    ranks = tuple(int(quiver.graph.nodes[u]["data"].rank) for u in nodes_raw)
    ratio = abs_ratios.get(nodes_raw[-1], Fraction(1, 1))

    if all(a == "U" for a in algs):
        k_len = len(nodes_raw)
        if ns_vals != list(range(1, k_len + 1)):
            raise ValueError(
                f"Unitary leg ranks must be (1, ..., {k_len}), got {ns_vals!r}."
            )
        fam = "unitary"
        def_grp = "U(1)" if k_len == 1 else f"SU({k_len})"
        if group is not None:
            canon_g, g_kind, g_param = _parse_polymerization_group(group)
            su2_mixed_ok = k_len == 2 and (
                (g_kind == "USp" and g_param == 1)
                or (g_kind == "SO_odd" and g_param == 1)
                or (g_kind == "Spin" and g_param == 3)
            )
            if (
                g_kind not in ("SU", "U") or g_param != k_len
            ) and not su2_mixed_ok:
                raise ValueError(
                    f"Explicit unitary leg of length {k_len} is not "
                    f"compatible with group={group!r}."
                )
            def_grp = canon_g
        return PolymerizationLeg(
            group=def_grp,
            family=fam,
            nodes=tuple(nodes_raw),
            ranks=ranks,
            peak_node=nodes_raw[-1],
            lacing_ratio=ratio,
        )

    # Check even D-C staircase
    even_ok = all(
        algs[idx] == ("SO" if idx % 2 == 0 else "USp")
        and ns_vals[idx] == 2 * ((idx // 2) + 1)
        for idx in range(len(nodes_raw))
    )
    if even_ok:
        peak_d = quiver.graph.nodes[nodes_raw[-1]]["data"]
        def_grp = (
            f"SO({peak_d.N})"
            if peak_d.algebra == "SO"
            else f"SO({peak_d.N + 1})"
        )
        fam = "os"
        if group is not None:
            canon_g, g_kind, g_param = _parse_polymerization_group(group)
            if g_kind == "Spin":
                fam = "spin"
            def_grp = canon_g
        return PolymerizationLeg(
            group=def_grp,
            family=fam,
            nodes=tuple(nodes_raw),
            ranks=ranks,
            peak_node=nodes_raw[-1],
            lacing_ratio=ratio,
        )

    # Check odd B-C staircase
    odd_ok = (
        len(nodes_raw) >= 3
        and algs[-1] == "SO"
        and all(
            algs[idx] == ("SO" if idx % 2 == 0 else "USp")
            and ns_vals[idx]
            == (
                2 * (idx // 2) + 1
                if idx % 2 == 0
                else 2 * ((idx + 1) // 2)
            )
            for idx in range(len(nodes_raw))
        )
    )
    if odd_ok:
        r_usp = quiver.graph.nodes[nodes_raw[-1]]["data"].rank
        def_grp = f"USp({2 * r_usp})"
        if group is not None:
            def_grp, _, _ = _parse_polymerization_group(group)
        return PolymerizationLeg(
            group=def_grp,
            family="os",
            nodes=tuple(nodes_raw),
            ranks=ranks,
            peak_node=nodes_raw[-1],
            lacing_ratio=ratio,
        )

    raise ValueError(
        f"Node sequence {nodes_raw!r} with algebras {algs!r} and N={ns_vals!r} "
        "is not a valid unitary or orthosymplectic polymerization leg."
    )


def _resolve_single_leg(
    quiver: Quiver,
    selector: Sequence[int] | int | PolymerizationLeg | None,
    candidates: Sequence[PolymerizationLeg],
    group: str | None,
    *,
    as_list_index: bool = False,
) -> PolymerizationLeg:
    """Resolve a user leg selector against `candidates` on `quiver`.

    Args:
        quiver (Quiver): Host quiver.
        selector (Sequence[int] | int | PolymerizationLeg | None): User leg
            specification.
        candidates (Sequence[PolymerizationLeg]): Discovered candidate legs.
        group (str | None): Optional group constraint.
        as_list_index (bool, optional): If `True` and `selector` is an `int`,
            interpret `selector` directly as an index into `candidates`.
            Defaults to `False`.

    Returns:
        PolymerizationLeg: Resolved leg descriptor.

    Raises:
        TypeError: If `selector` has an unsupported type.
        ValueError: If no matching leg can be resolved.
    """
    if isinstance(selector, PolymerizationLeg):
        return _validate_explicit_leg(quiver, selector.nodes, group)
    if selector is None:
        if not candidates:
            raise ValueError(
                f"No compatible polymerization leg found for group={group!r}."
            )
        return candidates[0]
    if isinstance(selector, int) and not isinstance(selector, bool):
        if as_list_index:
            if 0 <= selector < len(candidates):
                return candidates[selector]
            raise ValueError(
                f"Leg index {selector} out of range for {len(candidates)} "
                "candidate legs."
            )
        by_leaf = [c for c in candidates if c.nodes[0] == selector]
        if len(by_leaf) == 1:
            return by_leaf[0]
        by_peak = [c for c in candidates if c.peak_node == selector]
        if len(by_peak) == 1:
            return by_peak[0]
        if 0 <= selector < len(candidates):
            return candidates[selector]
        if selector in quiver.graph:
            return _validate_explicit_leg(quiver, [selector], group)
        raise ValueError(
            f"Integer leg selector {selector} did not match any candidate "
            "leaf node, peak node, or leg index."
        )
    if isinstance(selector, Sequence) and not isinstance(
        selector, (str, bytes)
    ):
        return _validate_explicit_leg(quiver, selector, group)
    raise TypeError(
        "leg selector must be a Sequence[int], int, PolymerizationLeg, or "
        f"None, got {type(selector).__name__}."
    )


def _has_decoupled_overall_u1(quiver: Quiver) -> bool:
    """Determine whether `quiver` carries a decoupled overall `U(1)` center.

    Args:
        quiver (Quiver): Connected or multi-component quiver.

    Returns:
        bool: `True` iff `quiver` is non-empty, unframed, has only unitary
        gauge nodes, and carries no charged self-loops or non-neutral
        hyperedges that break the overall `U(1)`.
    """
    gauge_nodes = [
        u
        for u, d in quiver.graph.nodes(data=True)
        if not d["data"].is_flavor
    ]
    if not gauge_nodes:
        return False
    if any(
        d["data"].is_flavor or d["data"].algebra != "U"
        for _, d in quiver.graph.nodes(data=True)
    ):
        return False
    _, _, comps = _compute_gauge_lacing_ratios(quiver)
    return bool(comps) and all(c_ok for _, c_ok in comps)


def _frame_unframed_outside_leg(
    quiver: Quiver,
    leg: PolymerizationLeg,
) -> Quiver:
    """Ungauge one external `U(1)` gauge node outside `leg` into `[U(1)]`.

    Fixes the redundant overall `U(1)` of an unframed unitary quiver without
    altering its Coulomb branch dimension or Hilbert series, enabling genuine
    `U(k)` chain polymerization (`Delta dim_CB = k^2`).

    Args:
        quiver (Quiver): Unframed unitary quiver.
        leg (PolymerizationLeg): Active polymerization leg whose nodes must
            remain gauged.

    Returns:
        Quiver: Framed copy of `quiver` with identical Coulomb branch.

    Raises:
        ValueError: If `quiver` contains no `U(1)` gauge node outside
            `leg.nodes` suitable for ungauging.
    """
    forbidden = set(leg.nodes)
    he_nodes = {
        u for he in _get_quiver_hyperedges(quiver) for u in he["nodes"]
    }
    candidates: list[tuple[int, int]] = []
    for u in sorted(quiver.graph.nodes()):
        if u in forbidden or u in he_nodes or quiver.graph.has_edge(u, u):
            continue
        nd = quiver.graph.nodes[u]["data"]
        if not nd.is_flavor and nd.algebra == "U" and nd.N == 1:
            deg_u = len(_non_self_neighbors(quiver, u))
            candidates.append((deg_u, u))
    if not candidates:
        raise ValueError(
            "U(k) chain polymerization on unframed unitary quivers requires "
            "either framed inputs or at least one U(1) gauge node outside "
            "the polymerized leg to anchor the abelian U(1) factor."
        )
    candidates.sort()
    anchor_u = candidates[0][1]
    framed = quiver.copy()
    framed.graph.nodes[anchor_u]["data"].is_flavor = True
    framed.compute_excess()
    framed.compute_connection()
    return framed


def _copy_edges_with_map(
    src: Quiver,
    dst: Quiver,
    node_map: dict[int, int],
    *,
    convert_direct_pair: tuple[int, int] | None = None,
) -> None:
    """Copy surviving edges, self-loops, and hyperedges from `src` to `dst`.

    Args:
        src (Quiver): Source quiver.
        dst (Quiver): Destination quiver under construction.
        node_map (dict[int, int]): Mapping `{src_node: dst_node}` for
            surviving vertices.
        convert_direct_pair (tuple[int, int] | None, optional): Optional pair
            `(p1, p2)` of distinct source vertices mapped to the same merged
            vertex in `dst`; any direct edge `(p1, p2)` is converted into
            adjoint self-loops on the merged vertex. Defaults to `None`.
    """
    for u, v, data in src.graph.edges(data=True):
        if u not in node_map or v not in node_map:
            continue
        nu = src.graph.nodes[u]["data"]
        nv = src.graph.nodes[v]["data"]
        w = data.get("weight", 1)
        new_u = node_map[u]
        new_v = node_map[v]

        if u == v:
            for m_s, q_s, rep_s, tr_s in _unpack_self_loop_channels(
                w, nu.algebra
            ):
                if m_s <= 0:
                    continue
                if q_s == 1 and rep_s is None and not tr_s:
                    dst._add_or_merge_self_loop(new_u, m_s)
                else:
                    dst._add_or_merge_self_loop(
                        new_u,
                        {
                            "mult": m_s,
                            "q": q_s,
                            "rep": rep_s,
                            "traceless": tr_s,
                        },
                    )
            continue

        if convert_direct_pair is not None and {u, v} == set(
            convert_direct_pair
        ):
            for m_e, _q_u, _q_v in _unpack_edge_channels(
                w, u, v, nu.is_flavor, nv.is_flavor
            ):
                if m_e > 0:
                    dst._add_or_merge_self_loop(new_u, m_e)
            continue

        for m_e, q_u, q_v in _unpack_edge_channels(
            w, u, v, nu.is_flavor, nv.is_flavor
        ):
            if m_e <= 0:
                continue
            if q_u == 1 and q_v == 1:
                dst.add_edge(new_u, new_v, m_e)
            else:
                dst.add_edge(new_u, new_v, m_e, charges=(q_u, q_v))

    for he in _get_quiver_hyperedges(src):
        if all(u in node_map for u in he["nodes"]):
            mapped_nodes = [node_map[u] for u in he["nodes"]]
            dst.add_hyperedge(
                mapped_nodes,
                multiplicity=int(he["multiplicity"]),
                charges=he["charges"],
                matter=he["matter"],
                reps=he["reps"],
            )


def _consolidate_peak_flavors(quiver: Quiver, peak_idx: int) -> Quiver:
    """Merge compatible degree-1 unit-charge flavor nodes on `peak_idx`.

    When two framed peak nodes (for example `U(2)-[1]` and `U(2)-[1]` in
    `ON^0` mirror polymerization) are superimposed, combines matching degree-1
    fundamental flavor attachments on `peak_idx` into `[alg(N_1 + N_2)]`.

    Args:
        quiver (Quiver): Merged quiver.
        peak_idx (int): Index of the superimposed peak gauge node.

    Returns:
        Quiver: Quiver with consolidated flavor framing on `peak_idx` if two
        or more compatible degree-1 flavor nodes were present, else `quiver`.
    """
    buckets: dict[tuple[str, str | None, str | None], list[int]] = {}
    for nb in _non_self_neighbors(quiver, peak_idx):
        nd = quiver.graph.nodes[nb]["data"]
        if not nd.is_flavor:
            continue
        if len(_non_self_neighbors(quiver, nb)) != 1:
            continue
        if not _is_unit_simply_laced_edge(quiver, peak_idx, nb):
            continue
        if nd.algebra not in ("U", "SO", "USp"):
            continue
        key = (nd.algebra, nd.global_form, nd.discrete_theta)
        buckets.setdefault(key, []).append(nb)

    to_drop: set[int] = set()
    rank_updates: dict[int, int] = {}
    for flv_list in buckets.values():
        if len(flv_list) >= 2:
            keep = flv_list[0]
            total_n = sum(
                int(quiver.graph.nodes[f_u]["data"].N) for f_u in flv_list
            )
            rank_updates[keep] = total_n
            to_drop.update(flv_list[1:])

    if not to_drop:
        return quiver

    nodes_new: list[QuiverNode] = []
    remap: dict[int, int] = {}
    for u in sorted(quiver.graph.nodes()):
        if u in to_drop:
            continue
        nd_copy = copy.copy(quiver.graph.nodes[u]["data"])
        if u in rank_updates:
            nd_copy = QuiverNode(
                N=rank_updates[u],
                algebra=nd_copy.algebra,
                is_flavor=True,
                global_form=nd_copy.global_form,
                discrete_theta=nd_copy.discrete_theta,
            )
        remap[u] = len(nodes_new)
        nodes_new.append(nd_copy)

    out = Quiver(
        nodes_new,
        [],
        graph_type=quiver.graph_type,
        hs_kwargs=_remap_hs_kwargs(quiver.hs_kwargs, remap),
        free_hypers=int(quiver.free_hypers),
    )
    _copy_edges_with_map(quiver, out, remap)
    out.compute_excess()
    out.compute_connection()
    return out


def _detect_spinor_block_ns(quiver: Quiver) -> int | None:
    """Identify whether `quiver` is one of the free spinor blocks `Q_{n_s}`.

    Args:
        quiver (Quiver): Candidate orthosymplectic quiver.

    Returns:
        int | None: Spinor count `n_s in {2, 4, 8, 16}` if `quiver` matches
        `spinor_free_quiver(n_s)`, else `None`.
    """
    tagged = quiver.graph.graph.get("spinor_block_ns")
    if tagged in (2, 4, 8, 16):
        return int(tagged)
    size_to_ns = {2: 2, 4: 4, 7: 8, 10: 16}
    cand_ns = size_to_ns.get(quiver.n)
    if cand_ns is None:
        return None
    if any(
        d["data"].is_flavor or d["data"].algebra not in ("SO", "USp")
        for _, d in quiver.graph.nodes(data=True)
    ):
        return None
    from ..generation.spinor_blocks import spinor_free_quiver

    ref = spinor_free_quiver(cand_ns)
    if quiver.is_isomorphic(
        ref, include_rebalancing=False, include_free_hypers=False
    ):
        return cand_ns
    return None


def _low_rank_spin_polymerize(
    ns1: int,
    ns2: int,
    k_spin: int,
) -> Quiver | None:
    """Resolve low-rank `Spin(K)` polymerizations of `Q_{n_s}` spinor blocks.

    Handles the low-rank `D_1 ~= U(1)` and `D_2 -> D_1 x D_1` adaptations of
    Tables 2--5 and Section 3.3.2 of `arXiv:2608.11482` where `min(ns1, ns2)`
    is smaller than the generic `T[SO(K)]` staircase length.

    Args:
        ns1 (int): First free spinor block size (`2, 4, 8, 16`).
        ns2 (int): Second free spinor block size (`2, 4, 8, 16`).
        k_spin (int): `K` in `Spin(K)`.

    Returns:
        Quiver | None: Exact polymerized magnetic quiver when `(ns1, ns2)` is
        a low-rank spinor-block adaptation, or `None` when the generic
        `T[SO(K)]` staircase rule applies directly.
    """
    from ..generation.spinor_blocks import spin_magnetic_quiver

    lo, hi = (ns1, ns2) if ns1 <= ns2 else (ns2, ns1)
    if k_spin == 2 and lo == 2:
        res = spin_magnetic_quiver(2, lo + hi)
        if isinstance(res, Quiver):
            return res
    if k_spin == 3 and lo == 2 and hi in (8, 16):
        res = spin_magnetic_quiver(3, (lo + hi) // 2)
        if isinstance(res, Quiver):
            return res
    if k_spin == 4:
        table5_map: dict[tuple[int, int], tuple[int, int]] = {
            (2, 16): (5, 4),
            (4, 8): (3, 3),
            (4, 16): (5, 5),
        }
        pair_sc = table5_map.get((lo, hi))
        if pair_sc is not None:
            res = spin_magnetic_quiver(4, pair_sc)
            if isinstance(res, Quiver):
                return res
    if k_spin == 5 and (lo, hi) in ((8, 8), (8, 16)):
        n_spinors = (lo + hi) // 4
        res = spin_magnetic_quiver(5, n_spinors, return_union=False)
        if isinstance(res, Quiver):
            return res
        if isinstance(res, list) and res:
            return res[0]
    return None


def chain_polymerize(
    q1: Quiver | str,
    q2: Quiver | str,
    group: str | None = None,
    *,
    leg1: Sequence[int] | int | PolymerizationLeg | None = None,
    leg2: Sequence[int] | int | PolymerizationLeg | None = None,
    mode: str = "SU",
) -> Quiver:
    """Chain-polymerize two magnetic quivers `q1` and `q2` along external legs.

    Amputates the external tail nodes `nodes[:-1]` of `leg1` (in `q1`) and
    `leg2` (in `q2`) and superimposes their `peak_node` gauge nodes into a
    single shared gauge node, realizing a diagonal hyper-Kahler quotient on
    `C(q1) x C(q2)`:

    * Unitary `SU(k)` (`mode="SU"`, `k >= 2`): reduces `dim_cb` on unframed
      unitary quivers by `k^2 - 1 = dim(SU(k))`.
    * Unitary `U(k)` (`mode="U"` or `group="U(k)"`, `k >= 1`): fixes the
      overall `U(1)` on each unframed input via an external `U(1)` anchor
      before polymerization so `dim_cb` decreases by `k^2 = dim(U(k))`.
    * Non-simply-laced unitary quivers: preserves local directed bond charges
      across the shared cut-vertex, automatically rescaling relative root
      lengths between `q1` and `q2` (`arXiv:2406.11561`, `arXiv:2608.06451`).
    * Orthosymplectic (`SO(2r)`, `SO(2r+1)`, `USp(2r)`), mixed `ON^0`, and
      `Spin(K)` quivers: amputates both `T[G]` staircases and superimposes the
      dual peak nodes (`Delta dim_cb = dim(G)`).

    Args:
        q1 (Quiver | str): First input quiver or linear quiver string.
        q2 (Quiver | str): Second input quiver or linear quiver string.
        group (str | None, optional): Target Lie group (`"SU(k)"`, `"U(k)"`,
            `"SO(N)"`, `"USp(2r)"`, or `"Spin(K)"`). When `None`, selects the
            highest-dimension compatible leg pair. Defaults to `None`.
        leg1 (Sequence[int] | int | PolymerizationLeg | None, optional):
            Optional explicit leg selector on `q1`. Defaults to `None`.
        leg2 (Sequence[int] | int | PolymerizationLeg | None, optional):
            Optional explicit leg selector on `q2`. Defaults to `None`.
        mode (str, optional): Unitary quotient mode (`"SU"` or `"U"`). Ignored
            for orthosymplectic and `Spin(K)` groups; automatically set to
            `"U"` when `group` is `"U(k)"`. Defaults to `"SU"`.

    Returns:
        Quiver: Chain-polymerized magnetic quiver.

    Raises:
        TypeError: If `q1`, `q2`, `group`, or `mode` has an invalid type.
        ValueError: If `mode` is invalid, `group` conflicts with `mode`, no
            compatible legs exist, or an inconsistent NSL cycle is present.
    """
    quiv1 = _coerce_quiver(q1, "q1")
    quiv2 = _coerce_quiver(q2, "q2")
    if not isinstance(mode, str):
        raise TypeError(f"mode must be a str, got {type(mode).__name__}.")
    mode_up = mode.strip().upper()
    if mode_up not in ("SU", "U"):
        raise ValueError(
            f"Unsupported mode={mode!r} for chain_polymerize; expected "
            "'SU' or 'U'."
        )

    eff_group = group
    eff_mode = mode_up
    parsed: tuple[str, str, int] | None = None
    if eff_group is not None:
        parsed = _parse_polymerization_group(eff_group)
        canon_g, g_kind, g_param = parsed
        eff_group = canon_g
        if g_kind == "U":
            eff_mode = "U"
        elif g_kind == "SU" and mode != "SU" and mode_up == "U":
            raise ValueError(
                f"Conflicting group={group!r} and mode={mode!r}; pass "
                f"group='U({g_param})' for U({g_param}) polymerization."
            )

        # Low-rank Spin(K) spinor-block adaptations from arXiv:2608.11482
        if g_kind == "Spin" and leg1 is None and leg2 is None:
            ns1 = _detect_spinor_block_ns(quiv1)
            ns2 = _detect_spinor_block_ns(quiv2)
            if ns1 is not None and ns2 is not None:
                special_q = _low_rank_spin_polymerize(ns1, ns2, g_param)
                if special_q is not None:
                    return special_q

    if eff_group is None and (leg1 is None or leg2 is None):
        matches = available_polymerizations(quiv1, quiv2)
        if eff_mode == "U":
            u_raw1 = [
                leg
                for leg in find_maximal_legs(quiv1)
                if leg.family == "unitary"
            ]
            u_raw2 = [
                leg
                for leg in find_maximal_legs(quiv2)
                if leg.family == "unitary"
            ]
            if u_raw1 and u_raw2:
                max_k = max(
                    min(len(l1.nodes), len(l2.nodes))
                    for l1 in u_raw1
                    for l2 in u_raw2
                )
                eff_group = f"U({max_k})"
                parsed = _parse_polymerization_group(eff_group)
        if eff_group is None:
            if not matches:
                raise ValueError(
                    "No compatible external legs found between q1 and q2."
                )
            best = max(matches, key=lambda item: int(item["delta_dim_cb"]))
            eff_group = str(best["group"])
            parsed = _parse_polymerization_group(eff_group)

    cands1 = find_maximal_legs(quiv1, eff_group)
    cands2 = find_maximal_legs(quiv2, eff_group)

    # Support mixed unitary (1)-(2) + orthosymplectic D_1-C_1 SU(2) gluing
    if parsed is not None and parsed[1] in ("SU", "USp", "SO_odd", "Spin"):
        is_su2_iso = (
            (parsed[1] == "SU" and parsed[2] == 2)
            or (parsed[1] == "USp" and parsed[2] == 1)
            or (parsed[1] == "SO_odd" and parsed[2] == 1)
            or (parsed[1] == "Spin" and parsed[2] == 3)
        )
        if is_su2_iso:
            if not cands1:
                alt_g = "SO(3)" if parsed[1] == "SU" else "SU(2)"
                cands1 = find_maximal_legs(quiv1, alt_g)
            if not cands2:
                alt_g = "SO(3)" if parsed[1] == "SU" else "SU(2)"
                cands2 = find_maximal_legs(quiv2, alt_g)

    res_leg1 = _resolve_single_leg(quiv1, leg1, cands1, eff_group)
    res_leg2 = _resolve_single_leg(quiv2, leg2, cands2, eff_group)

    if eff_group is None:
        if (
            res_leg1.family == "unitary"
            and res_leg2.family == "unitary"
            and len(res_leg1.nodes) == len(res_leg2.nodes)
        ):
            k_len = len(res_leg1.nodes)
            eff_group = (
                f"U({k_len})"
                if (eff_mode == "U" or k_len == 1)
                else f"SU({k_len})"
            )
            parsed = _parse_polymerization_group(eff_group)
        elif res_leg1.group == res_leg2.group:
            eff_group = res_leg1.group
            parsed = _parse_polymerization_group(eff_group)
        else:
            raise ValueError(
                f"Explicit legs {res_leg1.group!r} and {res_leg2.group!r} "
                "do not gauge a common group."
            )

    _, _, comps1 = _compute_gauge_lacing_ratios(quiv1)
    _, _, comps2 = _compute_gauge_lacing_ratios(quiv2)
    if any(not ok for _, ok in comps1) or any(not ok for _, ok in comps2):
        raise ValueError(
            "Cannot chain-polymerize quivers with inconsistent NSL cycles."
        )

    both_unitary_legs = (
        res_leg1.family == "unitary" and res_leg2.family == "unitary"
    )
    unframe_at_end = False
    work_q1 = quiv1
    work_q2 = quiv2

    if both_unitary_legs and eff_mode == "U":
        dec1 = _has_decoupled_overall_u1(work_q1)
        dec2 = _has_decoupled_overall_u1(work_q2)
        if dec1 and dec2:
            unframe_at_end = True
        if dec1:
            work_q1 = _frame_unframed_outside_leg(work_q1, res_leg1)
        if dec2:
            work_q2 = _frame_unframed_outside_leg(work_q2, res_leg2)

    tail1 = set(res_leg1.nodes[:-1])
    tail2 = set(res_leg2.nodes[:-1])
    peak1 = res_leg1.peak_node
    peak2 = res_leg2.peak_node

    p1_data = work_q1.graph.nodes[peak1]["data"]
    p2_data = work_q2.graph.nodes[peak2]["data"]

    if p1_data.algebra == p2_data.algebra and p1_data.N == p2_data.N:
        merged_peak = copy.copy(p1_data)
    elif (
        {p1_data.algebra, p2_data.algebra} == {"U", "USp"}
        and p1_data.N == 2
        and p2_data.N == 2
    ):
        merged_peak = QuiverNode(N=2, algebra="USp")
    else:
        raise ValueError(
            f"Incompatible peak gauge nodes {p1_data.label!r} and "
            f"{p2_data.label!r} for group={eff_group!r}."
        )

    nodes_out: list[QuiverNode] = []
    map1: dict[int, int] = {}
    map2: dict[int, int] = {}

    for u in sorted(work_q1.graph.nodes()):
        if u in tail1:
            continue
        map1[u] = len(nodes_out)
        if u == peak1:
            nodes_out.append(merged_peak)
        else:
            nodes_out.append(copy.copy(work_q1.graph.nodes[u]["data"]))

    merged_idx = map1[peak1]
    map2[peak2] = merged_idx
    for w in sorted(work_q2.graph.nodes()):
        if w in tail2 or w == peak2:
            continue
        map2[w] = len(nodes_out)
        nodes_out.append(copy.copy(work_q2.graph.nodes[w]["data"]))

    is_os = (
        work_q1.graph_type == "OS"
        or work_q2.graph_type == "OS"
        or any(nd.algebra in ("SO", "USp") for nd in nodes_out)
    )
    out_gtype = (
        "OS"
        if is_os
        else (
            work_q1.graph_type
            if work_q1.graph_type == work_q2.graph_type
            else "A"
        )
    )
    merged_hs_kw = _remap_hs_kwargs(work_q1.hs_kwargs, map1)
    for k_kw, v_kw in _remap_hs_kwargs(work_q2.hs_kwargs, map2).items():
        merged_hs_kw.setdefault(k_kw, v_kw)

    out = Quiver(
        nodes_out,
        [],
        graph_type=out_gtype,
        hs_kwargs=merged_hs_kw,
        free_hypers=int(work_q1.free_hypers) + int(work_q2.free_hypers),
    )
    _copy_edges_with_map(work_q1, out, map1)
    _copy_edges_with_map(work_q2, out, map2)

    # Low-rank Spin(2) (2, 2) if reached via explicit legs on Q_2 + Q_2
    if (
        parsed is not None
        and parsed[1] == "Spin"
        and parsed[2] == 2
        and _detect_spinor_block_ns(quiv1) == 2
    ):
        for u_q1, u_out in map1.items():
            if u_q1 != peak1 and out.graph.nodes[u_out]["data"].algebra == "SO":
                out.graph.nodes[u_out]["data"] = QuiverNode(rank=1, algebra="U")
    if (
        parsed is not None
        and parsed[1] == "Spin"
        and parsed[2] == 2
        and _detect_spinor_block_ns(quiv2) == 2
    ):
        for w_q2, u_out in map2.items():
            if w_q2 != peak2 and out.graph.nodes[u_out]["data"].algebra == "SO":
                out.graph.nodes[u_out]["data"] = QuiverNode(rank=1, algebra="U")

    out = _consolidate_peak_flavors(out, merged_idx)
    if unframe_at_end:
        out = out.unframe()

    out.compute_excess()
    out.compute_connection()
    _, _, out_comps = _compute_gauge_lacing_ratios(out)
    if any(not ok for _, ok in out_comps):
        raise ValueError(
            "Chain polymerization produced an inconsistent NSL lacing cycle."
        )
    return out



def quiver_extend(
    quiver: Quiver | str,
    peak_node: int | None = None,
    *,
    split_legs: Sequence[int] | None = None,
    split_loops: int = 0,
) -> Quiver:
    """Extend a shared central `U(k)` node into a `U(k) - U(k)` bond.

    Implements the class-S incomplete-Higgsing cure of `arXiv:2406.11561`
    Section 2.5.3: when two `(1) - ... - (k-1)` legs converge on the same
    `U(k)` node `v_c`, inserts a second `U(k)` gauge node `v_new` linked to
    `v_c` by a unit bifundamental edge and transfers one maximal leg (or the
    explicit neighbor attachments in `split_legs`) together with `split_loops`
    adjoint loops onto `v_new`. By default (`split_legs=None, split_loops=0`),
    transfers a single `(1) - ... - (k-1)` leg onto the naked `U(k)` node so
    `C(Q_ext) = C(Q) x H^k`.

    Args:
        quiver (Quiver | str): Input magnetic quiver or linear quiver string.
        peak_node (int | None, optional): Target `U(k)` hub node index. When
            `None`, auto-selects a `U(k)` node shared by at least two maximal
            external legs. Defaults to `None`.
        split_legs (Sequence[int] | None, optional): Explicit neighbor node
            indices of `peak_node` (or leaf node indices of legs attached to
            `peak_node`) to move onto the newly inserted `U(k)` node. Defaults
            to `None`.
        split_loops (int, optional): Number of adjoint self-loops (`>= 0`) on
            `peak_node` to move onto the new `U(k)` node. Defaults to `0`.

    Returns:
        Quiver: Extended `Quiver` ready for `U(k)` cyclic polymerization.

    Raises:
        TypeError: If `peak_node` or `split_loops` is not an integer.
        ValueError: If no extendable `U(k)` hub exists or `split_loops`
            exceeds the existing adjoint loop count on `peak_node`.
    """
    q = _coerce_quiver(quiver)
    n_move_loops = _require_int_not_bool(split_loops, "split_loops")
    if n_move_loops < 0:
        raise ValueError(f"split_loops must be >= 0, got {n_move_loops}.")

    all_legs = [
        leg for leg in find_maximal_legs(q) if leg.family == "unitary"
    ]
    target_peak: int | None = None
    if peak_node is not None:
        p_idx = _require_int_not_bool(peak_node, "peak_node")
        if p_idx not in q.graph:
            raise ValueError(f"peak_node {p_idx} is not in quiver.")
        nd_p = q.graph.nodes[p_idx]["data"]
        if nd_p.is_flavor or nd_p.algebra != "U":
            raise ValueError(
                f"peak_node {p_idx} must be a unitary gauge node, got "
                f"{nd_p.label!r}."
            )
        target_peak = p_idx
    else:
        by_peak: dict[int, list[PolymerizationLeg]] = {}
        for leg in all_legs:
            if len(leg.nodes) >= 2:
                by_peak.setdefault(leg.peak_node, []).append(leg)
        shared = [
            (q.graph.nodes[p_u]["data"].N, p_u)
            for p_u, legs_p in by_peak.items()
            if len(legs_p) >= 2
        ]
        if not shared:
            raise ValueError(
                "No U(k) hub node shared by >= 2 external legs found for "
                "quiver_extend."
            )
        shared.sort(reverse=True)
        target_peak = shared[0][1]

    p_data = q.graph.nodes[target_peak]["data"]
    k_rank = int(p_data.N)

    # Determine which neighbor(s) of target_peak move to new_idx
    p_nbs = set(_non_self_neighbors(q, target_peak))
    move_nbs: set[int] = set()
    if split_legs is not None:
        for raw_u in split_legs:
            u_sel = _require_int_not_bool(raw_u, "split_legs entry")
            if u_sel in p_nbs:
                move_nbs.add(u_sel)
            else:
                matching = [
                    leg
                    for leg in all_legs
                    if len(leg.nodes) >= 2
                    and leg.nodes[0] == u_sel
                    and target_peak in leg.nodes
                ]
                if not matching:
                    raise ValueError(
                        f"split_legs entry {u_sel} is neither a neighbor of "
                        f"peak_node {target_peak} nor a leaf of a leg "
                        "reaching it."
                    )
                leg_m = matching[0]
                pos_p = leg_m.nodes.index(target_peak)
                if pos_p == 0:
                    raise ValueError(
                        f"Cannot split leg at leaf peak_node {target_peak}."
                    )
                move_nbs.add(leg_m.nodes[pos_p - 1])
        if not move_nbs:
            raise ValueError("split_legs did not select any neighbor to move.")
    else:
        # Pick the last leg reaching target_peak at rank k_rank
        attached_tails: list[int] = []
        for leg in all_legs:
            if target_peak in leg.nodes:
                pos_p = leg.nodes.index(target_peak)
                if pos_p >= 1:
                    attached_tails.append(leg.nodes[pos_p - 1])
        if len(attached_tails) < 2:
            raise ValueError(
                f"peak_node {target_peak} needs at least 2 attached leg "
                f"neighbors for default quiver_extend, found "
                f"{len(attached_tails)}."
            )
        move_nbs.add(attached_tails[-1])

    existing_adj_loops = 0
    other_self_channels: list[dict[str, Any]] = []
    if q.graph.has_edge(target_peak, target_peak):
        w_self = q.graph.edges[target_peak, target_peak].get("weight", 1)
        for m_s, q_s, rep_s, tr_s in _unpack_self_loop_channels(w_self, "U"):
            if q_s == 1 and rep_s in (None, "adjoint") and not tr_s:
                existing_adj_loops += m_s
            else:
                other_self_channels.append(
                    {
                        "mult": m_s,
                        "q": q_s,
                        "rep": rep_s,
                        "traceless": tr_s,
                    }
                )
    if n_move_loops > existing_adj_loops:
        raise ValueError(
            f"split_loops={n_move_loops} exceeds existing adjoint loop count "
            f"{existing_adj_loops} on node {target_peak}."
        )

    nodes_out: list[QuiverNode] = []
    remap: dict[int, int] = {}
    for u in sorted(q.graph.nodes()):
        remap[u] = len(nodes_out)
        nodes_out.append(copy.copy(q.graph.nodes[u]["data"]))
    new_idx = len(nodes_out)
    nodes_out.append(QuiverNode(rank=k_rank, algebra="U"))

    out = Quiver(
        nodes_out,
        [],
        graph_type=q.graph_type,
        hs_kwargs=_remap_hs_kwargs(q.hs_kwargs, remap),
        free_hypers=int(q.free_hypers),
    )

    mapped_peak = remap[target_peak]
    for u, v, data in q.graph.edges(data=True):
        w = data.get("weight", 1)
        nu = q.graph.nodes[u]["data"]
        nv = q.graph.nodes[v]["data"]
        if u == v:
            if u == target_peak:
                keep_loops = existing_adj_loops - n_move_loops
                if keep_loops > 0:
                    out._add_or_merge_self_loop(mapped_peak, keep_loops)
                if n_move_loops > 0:
                    out._add_or_merge_self_loop(new_idx, n_move_loops)
                for ch_d in other_self_channels:
                    out._add_or_merge_self_loop(mapped_peak, ch_d)
            else:
                for m_s, q_s, rep_s, tr_s in _unpack_self_loop_channels(
                    w, nu.algebra
                ):
                    if m_s > 0:
                        if q_s == 1 and rep_s is None and not tr_s:
                            out._add_or_merge_self_loop(remap[u], m_s)
                        else:
                            out._add_or_merge_self_loop(
                                remap[u],
                                {
                                    "mult": m_s,
                                    "q": q_s,
                                    "rep": rep_s,
                                    "traceless": tr_s,
                                },
                            )
            continue

        dst_u = remap[u]
        dst_v = remap[v]
        if u == target_peak and v in move_nbs:
            dst_u = new_idx
        elif v == target_peak and u in move_nbs:
            dst_v = new_idx

        for m_e, q_u, q_v in _unpack_edge_channels(
            w, u, v, nu.is_flavor, nv.is_flavor
        ):
            if m_e <= 0:
                continue
            if q_u == 1 and q_v == 1:
                out.add_edge(dst_u, dst_v, m_e)
            else:
                out.add_edge(dst_u, dst_v, m_e, charges=(q_u, q_v))

    out.add_edge(mapped_peak, new_idx, 1)
    for he in _get_quiver_hyperedges(q):
        mapped_he = [remap[u] for u in he["nodes"]]
        out.add_hyperedge(
            mapped_he,
            multiplicity=int(he["multiplicity"]),
            charges=he["charges"],
            matter=he["matter"],
            reps=he["reps"],
        )

    out.compute_excess()
    out.compute_connection()
    return out


def cyclic_polymerize(
    quiver: Quiver | str,
    group: str | None = None,
    *,
    leg1: Sequence[int] | int | PolymerizationLeg | None = None,
    leg2: Sequence[int] | int | PolymerizationLeg | None = None,
    extend: bool = False,
) -> Quiver:
    """Cyclic-polymerize two distinct external legs of the same quiver.

    Amputates both `nodes[:-1]` tails and superimposes the two `peak_node`
    gauge nodes on a single connected quiver (`arXiv:2406.11561` Section 3):

    * On unitary legs of length `k`, gauges a diagonal `U(k)` Coulomb-branch
      symmetry (`Delta dim_cb = k^2 = dim(U(k))`, `Delta dim_hb = +k`).
    * Sums parallel edges when both `peak_node`s attach to a common spectator
      neighbor, and converts any direct edge `(peak_1, peak_2)` into an
      adjoint self-loop `@` on the merged `peak_node`.
    * Verifies NSL root-length compatibility (`lacing_ratio(leg1) ==
      lacing_ratio(leg2)` and cycle kernel consistency), raising `ValueError`
      on incompatible NSL legs.
    * When `extend=True` and the two selected legs converge on the same
      central `U(k)` hub, automatically applies `quiver_extend` first to cure
      incomplete Higgsing.

    Args:
        quiver (Quiver | str): Input connected magnetic quiver or quiver
            string.
        group (str | None, optional): Target Lie group (`"U(k)"`, `"SU(k)"`
            coerced to `"U(k)"` in cyclic mode, `"SO(N)"`, `"USp(2r)"`, or
            `"Spin(K)"`). When `None`, selects the highest-dimension valid
            cyclic pair. Defaults to `None`.
        leg1 (Sequence[int] | int | PolymerizationLeg | None, optional):
            Optional first leg selector. Defaults to `None`.
        leg2 (Sequence[int] | int | PolymerizationLeg | None, optional):
            Optional second leg selector. Defaults to `None`.
        extend (bool, optional): If `True`, automatically extend a shared
            `U(k)` peak node via `quiver_extend` before cyclic polymerization.
            Defaults to `False`.

    Returns:
        Quiver: Cyclic-polymerized magnetic quiver.

    Raises:
        TypeError: If `quiver`, `group`, or leg selectors have invalid types.
        ValueError: If fewer than two compatible disjoint legs exist in the
            same connected component, or NSL lacing ratios are incompatible.
    """
    q = _coerce_quiver(quiver)
    eff_group = group
    if eff_group is not None:
        canon_g, g_kind, g_param = _parse_polymerization_group(eff_group)
        eff_group = f"U({g_param})" if g_kind == "SU" else canon_g

    if eff_group is None and leg1 is None and leg2 is None:
        matches = available_polymerizations(q)
        if not matches and extend:
            q = quiver_extend(q)
            matches = available_polymerizations(q)
        if not matches:
            raise ValueError(
                "No valid disjoint external leg pair found for "
                "cyclic_polymerize."
            )
        best = max(matches, key=lambda item: int(item["delta_dim_cb"]))
        res_leg1 = best["leg1"]
        res_leg2 = best["leg2"]
    else:
        cands = find_maximal_legs(q, eff_group)
        if leg1 is None and leg2 is None:
            disjoint_pairs = [
                (cands[i], cands[j])
                for i in range(len(cands))
                for j in range(i + 1, len(cands))
                if set(cands[i].nodes).isdisjoint(cands[j].nodes)
                and cands[i].lacing_ratio == cands[j].lacing_ratio
                and nx.has_path(
                    q.graph, cands[i].peak_node, cands[j].peak_node
                )
            ]
            if not disjoint_pairs and extend and len(cands) >= 2:
                shared_pairs = [
                    (cands[i], cands[j])
                    for i in range(len(cands))
                    for j in range(i + 1, len(cands))
                    if cands[i].peak_node == cands[j].peak_node
                    and set(cands[i].nodes[:-1]).isdisjoint(
                        cands[j].nodes[:-1]
                    )
                    and len(cands[i].nodes) >= 2
                ]
                if shared_pairs:
                    l_a, l_b = shared_pairs[0]
                    q = quiver_extend(
                        q,
                        peak_node=l_a.peak_node,
                        split_legs=[l_b.nodes[0]],
                    )
                    cands = find_maximal_legs(q, eff_group)
                    disjoint_pairs = [
                        (cands[i], cands[j])
                        for i in range(len(cands))
                        for j in range(i + 1, len(cands))
                        if set(cands[i].nodes).isdisjoint(cands[j].nodes)
                        and cands[i].lacing_ratio == cands[j].lacing_ratio
                        and nx.has_path(
                            q.graph, cands[i].peak_node, cands[j].peak_node
                        )
                    ]
            if not disjoint_pairs:
                has_shared = any(
                    cands[i].peak_node == cands[j].peak_node
                    for i in range(len(cands))
                    for j in range(i + 1, len(cands))
                )
                if has_shared and not extend:
                    raise ValueError(
                        f"Candidate legs for group={eff_group!r} share the "
                        "same peak gauge node; pass extend=True (or call "
                        "quiver_extend) to cure incomplete Higgsing."
                    )
                raise ValueError(
                    f"No compatible disjoint external leg pair found for "
                    f"cyclic_polymerize with group={eff_group!r}."
                )
            res_leg1, res_leg2 = disjoint_pairs[0]
        else:
            both_int_idx = (
                isinstance(leg1, int)
                and not isinstance(leg1, bool)
                and isinstance(leg2, int)
                and not isinstance(leg2, bool)
                and 0 <= leg1 < len(cands)
                and 0 <= leg2 < len(cands)
                and not (
                    any(c.nodes[0] == leg1 for c in cands)
                    and any(c.nodes[0] == leg2 for c in cands)
                )
            )
            if leg1 is not None and leg2 is None:
                res_leg1 = _resolve_single_leg(q, leg1, cands, eff_group)
                rem = [
                    c
                    for c in cands
                    if set(c.nodes).isdisjoint(res_leg1.nodes)
                    and c.lacing_ratio == res_leg1.lacing_ratio
                ]
                res_leg2 = _resolve_single_leg(q, None, rem, eff_group)
            elif leg1 is None and leg2 is not None:
                res_leg2 = _resolve_single_leg(q, leg2, cands, eff_group)
                rem = [
                    c
                    for c in cands
                    if set(c.nodes).isdisjoint(res_leg2.nodes)
                    and c.lacing_ratio == res_leg2.lacing_ratio
                ]
                res_leg1 = _resolve_single_leg(q, None, rem, eff_group)
            else:
                res_leg1 = _resolve_single_leg(
                    q, leg1, cands, eff_group, as_list_index=both_int_idx
                )
                res_leg2 = _resolve_single_leg(
                    q, leg2, cands, eff_group, as_list_index=both_int_idx
                )

            if (
                res_leg1.peak_node == res_leg2.peak_node
                and extend
                and len(res_leg1.nodes) >= 2
                and set(res_leg1.nodes[:-1]).isdisjoint(res_leg2.nodes[:-1])
            ):
                leaf1 = res_leg1.nodes[0]
                leaf2 = res_leg2.nodes[0]
                q = quiver_extend(
                    q,
                    peak_node=res_leg1.peak_node,
                    split_legs=[leaf2],
                )
                cands_ext = find_maximal_legs(q, eff_group)
                res_leg1 = _resolve_single_leg(q, leaf1, cands_ext, eff_group)
                res_leg2 = _resolve_single_leg(q, leaf2, cands_ext, eff_group)

    if res_leg1.peak_node == res_leg2.peak_node:
        raise ValueError(
            "Cyclic polymerization requires two legs with distinct peak "
            "nodes (pass extend=True to split a shared central U(k) node)."
        )
    if not set(res_leg1.nodes).isdisjoint(res_leg2.nodes):
        raise ValueError(
            f"Cyclic polymerization legs {res_leg1.nodes!r} and "
            f"{res_leg2.nodes!r} must be vertex-disjoint."
        )
    if not nx.has_path(q.graph, res_leg1.peak_node, res_leg2.peak_node):
        raise ValueError(
            "Cyclic polymerization requires both legs to belong to the same "
            "connected component (use chain_polymerize for two separate "
            "quivers)."
        )

    _, _, pre_comps = _compute_gauge_lacing_ratios(q)
    if any(not ok for _, ok in pre_comps):
        raise ValueError(
            "Input quiver contains an inconsistent NSL lacing cycle."
        )
    if res_leg1.lacing_ratio != res_leg2.lacing_ratio:
        raise ValueError(
            f"Incompatible NSL leg lacing ratios {res_leg1.lacing_ratio} and "
            f"{res_leg2.lacing_ratio} in cyclic_polymerize."
        )

    p1 = res_leg1.peak_node
    p2 = res_leg2.peak_node
    p1_d = q.graph.nodes[p1]["data"]
    p2_d = q.graph.nodes[p2]["data"]
    if p1_d.algebra != p2_d.algebra or p1_d.N != p2_d.N:
        raise ValueError(
            f"Cyclic polymerization peak nodes {p1_d.label!r} and "
            f"{p2_d.label!r} do not match."
        )

    tail_all = set(res_leg1.nodes[:-1]) | set(res_leg2.nodes[:-1])
    keep_peak = min(p1, p2)
    drop_peak = max(p1, p2)

    nodes_out: list[QuiverNode] = []
    node_map: dict[int, int] = {}
    for u in sorted(q.graph.nodes()):
        if u in tail_all or u == drop_peak:
            continue
        node_map[u] = len(nodes_out)
        nodes_out.append(copy.copy(q.graph.nodes[u]["data"]))
    node_map[drop_peak] = node_map[keep_peak]

    out = Quiver(
        nodes_out,
        [],
        graph_type=q.graph_type,
        hs_kwargs=_remap_hs_kwargs(q.hs_kwargs, node_map),
        free_hypers=int(q.free_hypers),
    )
    _copy_edges_with_map(q, out, node_map, convert_direct_pair=(p1, p2))
    out = _consolidate_peak_flavors(out, node_map[keep_peak])
    out.compute_excess()
    out.compute_connection()

    _, _, post_comps = _compute_gauge_lacing_ratios(out)
    if any(not ok for _, ok in post_comps):
        raise ValueError(
            "Cyclic polymerization created an inconsistent NSL lacing cycle."
        )
    return out



def _sublegs_of_maximal_leg(
    quiver: Quiver,
    leg: PolymerizationLeg,
    *,
    cyclic: bool,
) -> list[tuple[str, int, PolymerizationLeg]]:
    """Expand a maximal external leg into all valid sub-leg prefixes.

    Args:
        quiver (Quiver): Host quiver.
        leg (PolymerizationLeg): Maximal external leg descriptor.
        cyclic (bool): Whether prefixes are generated for cyclic (`U(k)`) or
            chain (`SU(k)`/`U(k)`) polymerization.

    Returns:
        list[tuple[str, int, PolymerizationLeg]]: List of
        `(group_name, delta_dim_cb, truncated_leg)` triples.
    """
    out: list[tuple[str, int, PolymerizationLeg]] = []
    if leg.family == "unitary":
        is_unframed_u = _has_decoupled_overall_u1(quiver)
        for k_val in range(1, len(leg.nodes) + 1):
            sub_n = leg.nodes[:k_val]
            sub_r = leg.ranks[:k_val]
            if cyclic or not is_unframed_u:
                grp = f"U({k_val})"
                ddim = k_val * k_val
            else:
                if k_val == 1:
                    continue
                grp = f"SU({k_val})"
                ddim = k_val * k_val - 1
            out.append(
                (
                    grp,
                    ddim,
                    PolymerizationLeg(
                        group=grp,
                        family="unitary",
                        nodes=sub_n,
                        ranks=sub_r,
                        peak_node=sub_n[-1],
                        lacing_ratio=leg.lacing_ratio,
                    ),
                )
            )
        return out

    # Orthosymplectic legs
    first_d = quiver.graph.nodes[leg.nodes[0]]["data"]
    if first_d.algebra == "SO" and first_d.N == 2:
        for length in range(1, len(leg.nodes) + 1):
            sub_n = leg.nodes[:length]
            sub_r = leg.ranks[:length]
            pk_d = quiver.graph.nodes[sub_n[-1]]["data"]
            if pk_d.algebra == "SO":
                r_val = pk_d.N // 2
                grp = f"SO({2 * r_val})"
                ddim = _group_dimension("SO_even", r_val)
            else:
                r_val = pk_d.N // 2
                grp = f"SO({2 * r_val + 1})"
                ddim = _group_dimension("SO_odd", r_val)
            out.append(
                (
                    grp,
                    ddim,
                    PolymerizationLeg(
                        group=grp,
                        family="os",
                        nodes=sub_n,
                        ranks=sub_r,
                        peak_node=sub_n[-1],
                        lacing_ratio=leg.lacing_ratio,
                    ),
                )
            )
    else:
        for length in range(3, len(leg.nodes) + 1, 2):
            sub_n = leg.nodes[:length]
            sub_r = leg.ranks[:length]
            pk_d = quiver.graph.nodes[sub_n[-1]]["data"]
            if pk_d.algebra == "SO":
                r_val = pk_d.rank
                grp = f"USp({2 * r_val})"
                ddim = _group_dimension("USp", r_val)
                out.append(
                    (
                        grp,
                        ddim,
                        PolymerizationLeg(
                            group=grp,
                            family="os",
                            nodes=sub_n,
                            ranks=sub_r,
                            peak_node=sub_n[-1],
                            lacing_ratio=leg.lacing_ratio,
                        ),
                    )
                )
    return out


def available_polymerizations(
    q1: Quiver | str,
    q2: Quiver | str | None = None,
) -> list[dict[str, Any]]:
    """Enumerate all valid chain or cyclic polymerizations on `q1` (and `q2`).

    When `q2 is not None`, enumerates all valid chain polymerization pairs
    `(leg1, leg2)` between `q1` and `q2`. When `q2 is None`, enumerates all
    valid vertex-disjoint cyclic self-polymerization pairs `(leg1, leg2)` on
    `q1` with compatible NSL root-length lacing ratios.

    Args:
        q1 (Quiver | str): Primary magnetic quiver or linear quiver string.
        q2 (Quiver | str | None, optional): Optional second magnetic quiver
            for chain polymerization. Defaults to `None` (cyclic mode).

    Returns:
        list[dict[str, Any]]: List of match dictionaries with keys `"kind"`
        (`"chain"` or `"cyclic"`), `"group"`, `"family"`, `"leg1"`, `"leg2"`,
        and `"delta_dim_cb"`.
    """
    quiv1 = _coerce_quiver(q1, "q1")
    results: list[dict[str, Any]] = []

    if q2 is None:
        _, _, comps = _compute_gauge_lacing_ratios(quiv1)
        if any(not ok for _, ok in comps):
            return []
        max_legs = find_maximal_legs(quiv1)
        expanded = [
            _sublegs_of_maximal_leg(quiv1, leg, cyclic=True)
            for leg in max_legs
        ]
        for i in range(len(expanded)):
            for j in range(i + 1, len(expanded)):
                for grp_i, ddim_i, sub_i in expanded[i]:
                    for grp_j, _ddim_j, sub_j in expanded[j]:
                        if grp_i != grp_j:
                            continue
                        if not set(sub_i.nodes).isdisjoint(sub_j.nodes):
                            continue
                        if sub_i.lacing_ratio != sub_j.lacing_ratio:
                            continue
                        if not nx.has_path(
                            quiv1.graph, sub_i.peak_node, sub_j.peak_node
                        ):
                            continue
                        results.append(
                            {
                                "kind": "cyclic",
                                "group": grp_i,
                                "family": sub_i.family,
                                "leg1": sub_i,
                                "leg2": sub_j,
                                "delta_dim_cb": ddim_i,
                            }
                        )
        return results

    quiv2 = _coerce_quiver(q2, "q2")
    _, _, comps1 = _compute_gauge_lacing_ratios(quiv1)
    _, _, comps2 = _compute_gauge_lacing_ratios(quiv2)
    if any(not ok for _, ok in comps1) or any(not ok for _, ok in comps2):
        return []

    max_legs1 = find_maximal_legs(quiv1)
    max_legs2 = find_maximal_legs(quiv2)
    exp1 = [
        _sublegs_of_maximal_leg(quiv1, leg, cyclic=False) for leg in max_legs1
    ]
    exp2 = [
        _sublegs_of_maximal_leg(quiv2, leg, cyclic=False) for leg in max_legs2
    ]

    both_unframed_u = _has_decoupled_overall_u1(
        quiv1
    ) and _has_decoupled_overall_u1(quiv2)

    for subs1 in exp1:
        for subs2 in exp2:
            for grp1, _dd1, sub1 in subs1:
                for grp2, _dd2, sub2 in subs2:
                    if (
                        sub1.family == "unitary"
                        and sub2.family == "unitary"
                        and len(sub1.nodes) == len(sub2.nodes)
                    ):
                        k_val = len(sub1.nodes)
                        if both_unframed_u:
                            if k_val < 2:
                                continue
                            g_name = f"SU({k_val})"
                            ddim = k_val * k_val - 1
                        else:
                            g_name = f"U({k_val})"
                            ddim = k_val * k_val
                        l1_norm = PolymerizationLeg(
                            group=g_name,
                            family="unitary",
                            nodes=sub1.nodes,
                            ranks=sub1.ranks,
                            peak_node=sub1.peak_node,
                            lacing_ratio=sub1.lacing_ratio,
                        )
                        l2_norm = PolymerizationLeg(
                            group=g_name,
                            family="unitary",
                            nodes=sub2.nodes,
                            ranks=sub2.ranks,
                            peak_node=sub2.peak_node,
                            lacing_ratio=sub2.lacing_ratio,
                        )
                        results.append(
                            {
                                "kind": "chain",
                                "group": g_name,
                                "family": "unitary",
                                "leg1": l1_norm,
                                "leg2": l2_norm,
                                "delta_dim_cb": ddim,
                            }
                        )
                    elif sub1.family == "os" and sub2.family == "os":
                        if grp1 == grp2:
                            _, gk, gp = _parse_polymerization_group(grp1)
                            results.append(
                                {
                                    "kind": "chain",
                                    "group": grp1,
                                    "family": "os",
                                    "leg1": sub1,
                                    "leg2": sub2,
                                    "delta_dim_cb": _group_dimension(gk, gp),
                                }
                            )
                    elif (
                        {sub1.family, sub2.family} == {"unitary", "os"}
                        and len(sub1.nodes) == 2
                        and len(sub2.nodes) == 2
                    ):
                        u_quiv = quiv1 if sub1.family == "unitary" else quiv2
                        if _has_decoupled_overall_u1(u_quiv):
                            results.append(
                                {
                                    "kind": "chain",
                                    "group": "SU(2)",
                                    "family": "os",
                                    "leg1": sub1,
                                    "leg2": sub2,
                                    "delta_dim_cb": 3,
                                }
                            )

    return results



def polymerize_quivers(
    q1: Quiver | str,
    q2: Quiver | str | None = None,
    group: str | None = None,
    **kwargs: Any,
) -> Quiver:
    """Polymerize two quivers (`q2 is not None`) or one quiver cyclically.

    Dispatches to `chain_polymerize` when `q2` is provided and to
    `cyclic_polymerize` when `q2` is `None`.

    Args:
        q1 (Quiver | str): Primary magnetic quiver or linear quiver string.
        q2 (Quiver | str | None, optional): Optional second magnetic quiver
            for chain polymerization. Defaults to `None`.
        group (str | None, optional): Target Lie group (`"SU(k)"`, `"U(k)"`,
            `"SO(N)"`, `"USp(2r)"`, or `"Spin(K)"`). Defaults to `None`.
        **kwargs (Any): Additional keyword arguments forwarded to
            `chain_polymerize` (`leg1`, `leg2`, `mode`) or `cyclic_polymerize`
            (`leg1`, `leg2`, `extend`).

    Returns:
        Quiver: Polymerized magnetic quiver.
    """
    if q2 is not None:
        return chain_polymerize(q1, q2, group=group, **kwargs)
    return cyclic_polymerize(q1, group=group, **kwargs)



def hk_quotient(
    quiver: Quiver | str,
    group: str,
    other: Quiver | str | None = None,
    *,
    mode: str = "auto",
    **kwargs: Any,
) -> Any:
    """Compute a unified Coulomb-branch hyper-Kahler quotient by `group`.

    Places single-quiver quotient quiver subtraction (`mode="quotient"`),
    cyclic self-polymerization (`mode="cyclic"`), and two-quiver chain
    polymerization (`mode="chain"`, `other is not None`) behind a single entry
    point. When `other is None` and `mode == "auto"`, dispatches to
    `quotient_subtract` unless `cyclic=True` is passed in `kwargs` (or falls
    back to `cyclic_polymerize` when `cyclic=True` with two `k`-legs).

    Args:
        quiver (Quiver | str): Primary magnetic quiver or linear quiver
            string.
        group (str): Quotient Lie group specification (e.g. `"SU(2)"`,
            `"U(2)"`, `"SO(4)"`, `"USp(4)"`, `"G2"`, `"Spin(3)"`).
        other (Quiver | str | None, optional): Optional second magnetic quiver
            for diagonal chain polymerization `(C(quiver) x C(other)) /// G`.
            Defaults to `None`.
        mode (str, optional): Dispatch selector (`"auto"`, `"quotient"`,
            `"cyclic"`, or `"chain"`). Defaults to `"auto"`.
        **kwargs (Any): Mode-specific keyword options forwarded to
            `quotient_subtract`, `cyclic_polymerize`, or `chain_polymerize`.

    Returns:
        Any: Quotiented `Quiver` (or `list[Quiver]` when `return_all=True` in
        `quotient_subtract`).

    Raises:
        TypeError: If `mode` or `group` is not a string.
        ValueError: If `mode` conflicts with whether `other` is supplied.
    """
    q = _coerce_quiver(quiver, "quiver")
    if not isinstance(group, str) or not group.strip():
        raise TypeError(f"group must be a non-empty string, got {group!r}.")
    if not isinstance(mode, str):
        raise TypeError(f"mode must be a string, got {type(mode).__name__}.")
    m_clean = mode.strip().lower()
    if m_clean not in ("auto", "quotient", "cyclic", "chain"):
        raise ValueError(
            f"Unsupported mode={mode!r} in hk_quotient; expected 'auto', "
            "'quotient', 'cyclic', or 'chain'."
        )

    call_kw = dict(kwargs)
    cyclic_flag = bool(call_kw.pop("cyclic", False))

    if other is not None:
        if m_clean in ("quotient", "cyclic"):
            raise ValueError(
                f"hk_quotient with mode={mode!r} requires other=None."
            )
        q_other = _coerce_quiver(other, "other")
        return chain_polymerize(q, q_other, group=group, **call_kw)

    if m_clean == "chain":
        raise ValueError(
            "hk_quotient with mode='chain' requires a second `other` Quiver."
        )
    if m_clean == "cyclic" or cyclic_flag:
        return cyclic_polymerize(q, group=group, **call_kw)
    if m_clean == "quotient":
        from . import quotient_subtract

        return quotient_subtract(q, target=group, **call_kw)

    # mode == "auto", other is None, cyclic_flag is False
    from . import quotient_subtract

    return quotient_subtract(q, target=group, **call_kw)


def fuse_quivers(
    q1: Quiver | str,
    q2: Quiver | str,
    flavor_node_1: int,
    flavor_node_2: int,
) -> Quiver:
    """Fuse two quivers by gauging a shared flavor symmetry `[G] -> (G)`.

    Identifies `flavor_node_1` (`[G]`) on `q1` with `flavor_node_2` (`[G]`) on
    `q2` and promotes the shared vertex to a dynamical gauge node `(G)`,
    realizing a diagonal `G` hyper-Kahler quotient on the Higgs branch
    `(H(q1) x H(q2)) /// G` while increasing the Coulomb branch rank by
    `rank(G)`.

    Args:
        q1 (Quiver | str): First quiver or linear quiver string.
        q2 (Quiver | str): Second quiver or linear quiver string.
        flavor_node_1 (int): Node index of the `[G]` flavor node in `q1`.
        flavor_node_2 (int): Node index of the `[G]` flavor node in `q2`.

    Returns:
        Quiver: Fused `Quiver` with `(G)` promoted to a gauge node.

    Raises:
        TypeError: If `flavor_node_1` or `flavor_node_2` is not an integer.
        KeyError: If either flavor node index is absent from its quiver.
        ValueError: If either target node is not a flavor node or their Lie
            groups `[G]` do not match.
    """
    quiv1 = _coerce_quiver(q1, "q1")
    quiv2 = _coerce_quiver(q2, "q2")
    f1_idx = _require_int_not_bool(flavor_node_1, "flavor_node_1")
    f2_idx = _require_int_not_bool(flavor_node_2, "flavor_node_2")

    if f1_idx not in quiv1.graph:
        raise KeyError(f"flavor_node_1={f1_idx} is not a node in q1.")
    if f2_idx not in quiv2.graph:
        raise KeyError(f"flavor_node_2={f2_idx} is not a node in q2.")

    f1_d = quiv1.graph.nodes[f1_idx]["data"]
    f2_d = quiv2.graph.nodes[f2_idx]["data"]
    if not f1_d.is_flavor:
        raise ValueError(
            f"Node {f1_idx} ({f1_d.label}) in q1 must be a flavor node."
        )
    if not f2_d.is_flavor:
        raise ValueError(
            f"Node {f2_idx} ({f2_d.label}) in q2 must be a flavor node."
        )
    if f1_d.algebra != f2_d.algebra or f1_d.N != f2_d.N:
        raise ValueError(
            f"Cannot fuse incompatible flavor nodes {f1_d.label!r} and "
            f"{f2_d.label!r}."
        )
    if (
        f1_d.global_form is not None
        and f2_d.global_form is not None
        and f1_d.global_form != f2_d.global_form
    ):
        raise ValueError(
            f"Conflicting global forms {f1_d.global_form!r} and "
            f"{f2_d.global_form!r} on fused flavor nodes."
        )
    if (
        f1_d.discrete_theta is not None
        and f2_d.discrete_theta is not None
        and f1_d.discrete_theta != f2_d.discrete_theta
    ):
        raise ValueError(
            f"Conflicting discrete_theta {f1_d.discrete_theta!r} and "
            f"{f2_d.discrete_theta!r} on fused flavor nodes."
        )

    promoted = copy.copy(f1_d)
    promoted.is_flavor = False
    if promoted.global_form is None and f2_d.global_form is not None:
        promoted.global_form = f2_d.global_form
    if promoted.discrete_theta is None and f2_d.discrete_theta is not None:
        promoted.discrete_theta = f2_d.discrete_theta

    nodes_out: list[QuiverNode] = []
    map1: dict[int, int] = {}
    map2: dict[int, int] = {}

    for u in sorted(quiv1.graph.nodes()):
        map1[u] = len(nodes_out)
        if u == f1_idx:
            nodes_out.append(promoted)
        else:
            nodes_out.append(copy.copy(quiv1.graph.nodes[u]["data"]))

    fused_idx = map1[f1_idx]
    map2[f2_idx] = fused_idx
    for w in sorted(quiv2.graph.nodes()):
        if w == f2_idx:
            continue
        map2[w] = len(nodes_out)
        nodes_out.append(copy.copy(quiv2.graph.nodes[w]["data"]))

    is_os = (
        quiv1.graph_type == "OS"
        or quiv2.graph_type == "OS"
        or any(nd.algebra in ("SO", "USp") for nd in nodes_out)
    )
    out_gtype = (
        "OS"
        if is_os
        else (
            quiv1.graph_type
            if quiv1.graph_type == quiv2.graph_type
            else "A"
        )
    )
    merged_hs_kw = _remap_hs_kwargs(quiv1.hs_kwargs, map1)
    for k_kw, v_kw in _remap_hs_kwargs(quiv2.hs_kwargs, map2).items():
        merged_hs_kw.setdefault(k_kw, v_kw)

    out = Quiver(
        nodes_out,
        [],
        graph_type=out_gtype,
        hs_kwargs=merged_hs_kw,
        free_hypers=int(quiv1.free_hypers) + int(quiv2.free_hypers),
    )
    _copy_edges_with_map(quiv1, out, map1)
    _copy_edges_with_map(quiv2, out, map2)
    out.compute_excess()
    out.compute_connection()
    return out
