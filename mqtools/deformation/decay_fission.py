"""Unitary, NSL, (p, q), hyperedge, and orthosymplectic decay and fission.

Implements the rebalance-free Coulomb-branch decay and fission stratification
algorithms for unitary, non-simply-laced, `(p, q)`-charged, multi-node
hyperedge, and orthosymplectic 3d N=4 magnetic quivers, together with isolated
singularity stability detection and inverse growth and fusion.
"""

from __future__ import annotations

import copy
import math
import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np

from ..core import QuiverNode
from ..generation.slices import (
    ElementarySliceQuivers,
    identify_elementary_slice,
)
from ..physics import (
    _get_quiver_hyperedges,
    _node_rep_dim_and_index,
    _unpack_edge_channels,
    _unpack_self_loop_channels,
    classify_quiver,
    compute_excess,
)
from ..quiver import Quiver
from ..utils import _emit_user_warning, sort_algebra_labels
from .base import pack_disjoint_quivers


if TYPE_CHECKING:
    from ..diagrams.hasse import HasseDiagram


@dataclass(frozen=True)
class DecayTransition:
    """Elementary decay or fission transition on a 3d N=4 Coulomb branch.

    Attributes:
        kind (str): Transition category (`"decay"` or `"fission"`).
        slice (str): Canonical transverse slice geometry label (e.g. `"a3"`,
            `"A1"`, `"g2"`, `"m"`, `"2d4"`).
        parent (Quiver): Prepared parent quiver undergoing the transition.
        children (tuple[Quiver, ...]): Resulting child quiver tuple of length 1
            for `"decay"` (empty `Quiver([], [])` for terminal decay) or
            length 2 for `"fission"`.
        delta_cb (int): Quaternionic Coulomb-branch codimension
            `dim_cb(parent) - dim_cb(apply())`.
    """

    kind: str
    slice: str
    parent: Quiver
    children: tuple[Quiver, ...]
    delta_cb: int
    _packed_result: Quiver | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    @property
    def name(self) -> str:
        """Return the canonical transverse slice label (alias for `slice`).

        Returns:
            str: Canonical transverse slice geometry label.
        """
        return self.slice

    @property
    def mode(self) -> str:
        """Return the transition mode (`"decay"` or `"fission"`).

        Returns:
            str: Transition mode string.
        """
        return self.kind

    @property
    def multiplicity(self) -> int:
        """Return the disjoint-union slice multiplicity prefix if present.

        Returns:
            int: Positive integer union multiplicity `mu >= 1`.
        """
        m_obj = re.match(r"^(\d+)([A-Za-z].*)$", self.slice)
        if m_obj is not None:
            return int(m_obj.group(1))
        return 1

    @property
    def result(self) -> Quiver:
        """Return the packed resulting daughter quiver.

        Returns:
            Quiver: Single or disjoint-union daughter quiver.
        """
        return self.apply()

    def apply(self) -> Quiver:
        """Materialize the daughter quiver produced by this transition.

        Returns:
            Quiver: Empty `Quiver([], [])` for terminal decay, single daughter
            `Quiver` for non-terminal decay, or `pack_disjoint_quivers` across
            all fission fragments and spectator components.
        """
        if self._packed_result is not None:
            return copy.deepcopy(self._packed_result)
        non_empty = [c for c in self.children if c.n > 0]
        if not non_empty:
            return Quiver([], [])
        if len(non_empty) == 1:
            return copy.deepcopy(non_empty[0])
        return pack_disjoint_quivers([copy.deepcopy(c) for c in non_empty])

    def branches(self) -> list[Quiver]:
        """Return single-element branch list compatible with Hasse builders.

        Returns:
            list[Quiver]: Single-element list `[self.apply()]`.
        """
        return [self.apply()]


def _apply_slice_multiplicity(slice_label: str, mu: int) -> str:
    """Multiply a canonical slice label by component multiplicity `mu`.

    Args:
        slice_label (str): Base elementary slice label.
        mu (int): Positive integer component multiplicity.

    Returns:
        str: Multiplicity-prefixed slice label when `mu >= 2`, else
        `slice_label`.
    """
    if mu <= 1:
        return slice_label
    m_obj = re.match(r"^(\d+)([A-Za-z].*)$", slice_label)
    if m_obj is not None:
        total = mu * int(m_obj.group(1))
        return f"{total}{m_obj.group(2)}"
    return f"{mu}{slice_label}"


def _normalize_slice_query(label: str) -> str:
    """Normalize a slice label while distinguishing `A_k` from `a_k` (`k >= 2`).

    Args:
        label (str): Candidate slice identifier string.

    Returns:
        str: Canonical slice token for equality comparison.
    """
    s = label.strip()
    m_mult = re.match(r"^(\d+)\s*\*?\s*([A-Za-z].*)$", s)
    if m_mult is not None:
        mult_val = int(m_mult.group(1))
        inner = _normalize_slice_query(m_mult.group(2))
        return _apply_slice_multiplicity(inner, mult_val)

    s_clean = s.replace(" ", "")
    if s_clean in ("a1", "a_1", "A_1", "A1", "c1", "c_1"):
        return "A1"
    if s_clean in ("b2", "b_2", "c2", "c_2"):
        return "c2"
    if s_clean in ("d3", "d_3", "a3", "a_3"):
        return "a3"
    if s_clean in ("D3", "D_3", "A3", "A_3"):
        return "A3"
    if s_clean in ("D2", "D_2"):
        return "2A1"
    m_klein = re.match(r"^([AD])_?(\d+)$", s_clean)
    if m_klein is not None:
        fam, rk_s = m_klein.group(1), m_klein.group(2)
        rk = int(rk_s)
        if fam == "D" and rk == 3:
            return "A3"
        if fam == "D" and rk == 2:
            return "2A1"
        return f"{fam}{rk}"
    m_min = re.match(r"^([abcdefg])_?(\d+)$", s_clean)
    if m_min is not None:
        fam_l, rk_l = m_min.group(1), int(m_min.group(2))
        if fam_l in ("a", "c") and rk_l == 1:
            return "A1"
        if fam_l == "b" and rk_l == 2:
            return "c2"
        if fam_l == "d" and rk_l == 3:
            return "a3"
        return f"{fam_l}{rk_l}"
    m_aff = re.match(r"^([A-Za-z]+)_?(\d+)\^\((\d+)\)$", s_clean)
    if m_aff is not None:
        return _map_affine_label_to_slice(
            f"{m_aff.group(1).upper()}{int(m_aff.group(2))}^({m_aff.group(3)})"
        )
    return s_clean.replace("{", "").replace("}", "").replace("_", "")


def _map_affine_label_to_slice(label: str) -> str:
    """Convert an untwisted or twisted affine Dynkin label to its slice name.

    Args:
        label (str): Slice or affine Dynkin identifier (e.g. `"D3^(2)"`,
            `"A5^(2)"`, `"E6^(2)"`, `"D4^(3)"`).

    Returns:
        str: Canonical minimal-nilpotent-orbit or ICSS slice label.
    """
    m_aff = re.match(r"^([A-Za-z]+)_?(\d+)\^\((\d+)\)$", label.strip())
    if m_aff is None:
        if label in ("a1", "c1"):
            return "A1"
        if label == "b2":
            return "c2"
        if label == "d3":
            return "a3"
        if label == "D3":
            return "A3"
        return label
    fam = m_aff.group(1).upper()
    rk = int(m_aff.group(2))
    twist = int(m_aff.group(3))
    if twist == 1:
        if fam in ("A", "C") and rk == 1:
            return "A1"
        if fam == "B" and rk == 2:
            return "c2"
        if fam == "D" and rk == 3:
            return "a3"
        return f"{fam.lower()}{rk}"
    if twist == 2:
        if fam == "A":
            return "A1" if rk == 1 else f"a{rk}"
        if fam == "D":
            return "a3" if rk == 3 else f"d{rk}"
        if fam == "E" and rk == 6:
            return "e6"
    if twist == 3 and fam == "D" and rk == 4:
        return "d4"
    return label


def _canonicalize_decay_slice_label(
    slice_quiver: Quiver,
    delta_cb: int,
) -> str:
    """Identify and canonicalize the transverse slice quiver of a decay step.

    Args:
        slice_quiver (Quiver): Rebalanced transverse slice quiver.
        delta_cb (int): Quaternionic Coulomb-branch codimension `>= 1`.

    Returns:
        str: Canonical elementary slice identifier.
    """
    raw = identify_elementary_slice(slice_quiver)
    if raw is not None:
        m_mult = re.match(r"^(\d+)([A-Za-z].*)$", raw)
        if m_mult is not None:
            base_mapped = _map_affine_label_to_slice(m_mult.group(2))
            return _apply_slice_multiplicity(
                base_mapped,
                int(m_mult.group(1)),
            )
        return _map_affine_label_to_slice(raw)

    # Fallback 1: 2-node unitary (p, q) multi-edge slices
    if (
        slice_quiver.n == 2
        and all(
            nd.algebra == "U" and not nd.is_flavor for nd in slice_quiver.nodes
        )
        and not any(
            slice_quiver.graph.has_edge(i, i) for i in slice_quiver.graph.nodes
        )
    ):
        u0, u1 = sorted(slice_quiver.graph.nodes())
        r0 = slice_quiver.graph.nodes[u0]["data"].N
        r1 = slice_quiver.graph.nodes[u1]["data"].N
        if slice_quiver.graph.has_edge(u0, u1):
            w = slice_quiver.graph.edges[u0, u1].get("weight", 1)
            chans = _unpack_edge_channels(w, u0, u1, False, False)
            if r0 == 1 and r1 == 1 and len(chans) == 1:
                mult, q0, q1 = chans[0]
                eff_n = mult * math.gcd(abs(q0), abs(q1))
                if eff_n >= 2:
                    return f"A{eff_n - 1}"
            if {r0, r1} == {1, 2} and len(chans) == 1:
                mult, q0, q1 = chans[0]
                q_u2 = abs(q1) if r1 == 2 else abs(q0)
                if mult == 1 and q_u2 >= 4:
                    return f"Y({q_u2})"

    # Fallback 2: Abelian (p, q) linear h_{n, delta} and cyclic hbar_{n}
    if slice_quiver.n >= 3 and all(
        nd.algebra == "U" and not nd.is_flavor and nd.N == 1
        for nd in slice_quiver.nodes
    ):
        degs = sorted(d for _, d in slice_quiver.graph.degree())
        if degs[0] == 1 and degs[1] == 1 and all(d == 2 for d in degs[2:]):
            n_edges = slice_quiver.n - 1
            return f"h_{{{n_edges},{max(2, delta_cb)}}}"
        if all(d == 2 for d in degs):
            return f"hbar_{{{slice_quiver.n - 1}}}"

    if delta_cb == 1:
        return "A1"
    return f"slice_d{delta_cb}"


def _compute_component_colengths(
    quiver: Quiver,
    subset: set[int],
) -> dict[int, int] | None:
    """Compute minimal positive integer co-lengths `w_u` on `subset`.

    Satisfies `|q_u| * w_u == |q_v| * w_v` along every gauge-gauge channel in
    `subset`. Returns `None` if an active hyperedge breaks central `U(1)`
    decoupling or a cycle has inconsistent charge ratios.

    Args:
        quiver (Quiver): Ambient unitary quiver.
        subset (set[int]): Connected subset of gauge node indices.

    Returns:
        dict[int, int] | None: Minimal coprime positive integer co-length map
        `{node_idx: w_idx}`, or `None` if no decoupled `U(1)` kernel exists.
    """
    if not subset:
        return {}
    for he in _get_quiver_hyperedges(quiver):
        # For standard positive trifundamental charges (1, 1, 1), positive
        # co-lengths cannot sum to zero, so no uniform positive kernel exists.
        if all(u in subset for u in he["nodes"]) and all(
            int(c) > 0 for c in he["charges"]
        ):
            return None

    start = min(subset)
    frac_w: dict[int, Fraction] = {start: Fraction(1, 1)}
    dq: deque[int] = deque([start])
    while dq:
        u = dq.popleft()
        wu = frac_w[u]
        for v in quiver.graph.neighbors(u):
            if v == u or v not in subset:
                continue
            w_raw = quiver.graph.edges[u, v].get("weight", 1)
            chans = _unpack_edge_channels(w_raw, u, v, False, False)
            for mult, qu, qv in chans:
                if mult <= 0:
                    continue
                aqu, aqv = abs(int(qu)), abs(int(qv))
                if aqu == 0 or aqv == 0:
                    return None
                expected_wv = wu * Fraction(aqu, aqv)
                if v not in frac_w:
                    frac_w[v] = expected_wv
                    dq.append(v)
                elif frac_w[v] != expected_wv:
                    return None

    if len(frac_w) != len(subset):
        return None

    lcm_den = 1
    for val in frac_w.values():
        lcm_den = math.lcm(lcm_den, val.denominator)
    int_w = {u: int(val * lcm_den) for u, val in frac_w.items()}
    g_all = 0
    for val_i in int_w.values():
        g_all = math.gcd(g_all, val_i)
    g_all = max(1, g_all)
    return {u: val_i // g_all for u, val_i in int_w.items()}


def _induced_subquiver_from_ranks(
    quiver: Quiver,
    node_order: list[int],
    ranks_or_ns: Sequence[int],
) -> Quiver:
    """Construct the induced subquiver for gauge node dimensions/ranks.

    For unitary nodes (`"U"`), `ranks_or_ns` gives `N = rank`. For
    orthosymplectic nodes (`"SO"`, `"USp"`), `ranks_or_ns` gives defining
    dimension `N` (`N <= 0` or `SO(1)` gauge nodes are omitted). Any frozen
    flavor node adjacent to at least one surviving gauge node is retained.
    Gauge-neutral adjoint self-loops on `U(1)` nodes are omitted when the node
    has other incident edges (`2504.05373` Definition 4).

    Args:
        quiver (Quiver): Prepared parent quiver.
        node_order (list[int]): Ordered list of gauge node graph IDs.
        ranks_or_ns (Sequence[int]): Target integer `N` per gauge node in
            `node_order`.

    Returns:
        Quiver: Induced subquiver (`Quiver([], [])` when no gauge nodes
        survive).
    """
    surviving_gauge: dict[int, int] = {}
    for g_id, n_val in zip(node_order, ranks_or_ns, strict=True):
        nd = quiver.graph.nodes[g_id]["data"]
        if nd.algebra == "SO" and n_val <= 1:
            continue
        if n_val <= 0:
            continue
        surviving_gauge[g_id] = int(n_val)

    if not surviving_gauge:
        return Quiver([], [])

    surviving_flavors: list[int] = []
    for node_id in sorted(quiver.graph.nodes()):
        nd = quiver.graph.nodes[node_id]["data"]
        if not nd.is_flavor:
            continue
        has_adj = any(
            nb in surviving_gauge for nb in quiver.graph.neighbors(node_id)
        )
        if not has_adj:
            for he in _get_quiver_hyperedges(quiver):
                if node_id in he["nodes"] and all(
                    (
                        u in surviving_gauge
                        or quiver.graph.nodes[u]["data"].is_flavor
                    )
                    for u in he["nodes"]
                ):
                    has_adj = True
                    break
        if has_adj:
            surviving_flavors.append(node_id)

    kept_ids = sorted(list(surviving_gauge.keys()) + surviving_flavors)
    id_map = {old_id: idx for idx, old_id in enumerate(kept_ids)}
    new_nodes: list[QuiverNode] = []
    for old_id in kept_ids:
        nd = quiver.graph.nodes[old_id]["data"]
        if nd.is_flavor:
            new_nodes.append(
                QuiverNode(
                    rank=nd.rank,
                    algebra=nd.algebra,
                    is_flavor=True,
                    is_rebalancing=False,
                    N=nd.N,
                    global_form=nd.global_form,
                    discrete_theta=nd.discrete_theta,
                )
            )
        else:
            n_new = surviving_gauge[old_id]
            lie_rk = (
                n_new // 2
                if nd.algebra in ("SO", "USp")
                else (n_new - 1 if nd.algebra == "SU" else n_new)
            )
            new_nodes.append(
                QuiverNode(
                    rank=lie_rk,
                    algebra=nd.algebra,
                    is_flavor=False,
                    is_rebalancing=False,
                    N=n_new,
                    global_form=nd.global_form,
                    discrete_theta=nd.discrete_theta,
                )
            )

    active_hes: list[dict[str, Any]] = []
    he_member_nodes: set[int] = set()
    for he in _get_quiver_hyperedges(quiver):
        if int(he.get("multiplicity", 1)) <= 0:
            continue
        he_nodes = he["nodes"]
        if not all(u in id_map for u in he_nodes):
            continue
        valid_dims = True
        for pos, old_u in enumerate(he_nodes):
            new_nd = new_nodes[id_map[old_u]]
            dim_r, _, _ = _node_rep_dim_and_index(
                new_nd,
                he["reps"][pos],
                he["charges"][pos],
            )
            if dim_r <= 0:
                valid_dims = False
                break
        if valid_dims:
            he_cp = dict(he)
            he_cp["nodes"] = tuple(id_map[old_u] for old_u in he_nodes)
            active_hes.append(he_cp)
            he_member_nodes.update(he_cp["nodes"])

    non_self_incident: set[int] = set(he_member_nodes)
    raw_non_self_edges: list[tuple[int, int, Any]] = []
    for u, v, data in quiver.graph.edges(data=True):
        if u == v or u not in id_map or v not in id_map:
            continue
        nu, nv = id_map[u], id_map[v]
        non_self_incident.add(nu)
        non_self_incident.add(nv)
        lo, hi = (nu, nv) if nu < nv else (nv, u)
        w = data.get("weight", 1)
        if nu < nv:
            raw_non_self_edges.append((nu, nv, w))
        else:
            # Flip directional tuple weights when endpoint order reverses
            chans = _unpack_edge_channels(
                w,
                v,
                u,
                quiver.graph.nodes[v]["data"].is_flavor,
                quiver.graph.nodes[u]["data"].is_flavor,
            )
            raw_non_self_edges.append(
                (nv, nu, _pack_channels_weight(chans))
            )

    new_edges: list[tuple[int, int, Any]] = list(raw_non_self_edges)
    for old_id in kept_ids:
        if not quiver.graph.has_edge(old_id, old_id):
            continue
        nu = id_map[old_id]
        new_nd = new_nodes[nu]
        w_self = quiver.graph.edges[old_id, old_id].get("weight", 1)
        if (
            not new_nd.is_flavor
            and new_nd.algebra == "U"
            and new_nd.N == 1
        ):
            loop_chans = _unpack_self_loop_channels(w_self, "U")
            all_neutral_adj = all(
                (rep in (None, "adjoint") and abs(q_s) <= 1)
                for mult, q_s, rep, _ in loop_chans
                if mult > 0
            )
            if all_neutral_adj:
                continue
        new_edges.append((nu, nu, w_self))

    has_os = any(nd.algebra in ("SO", "USp") for nd in new_nodes)
    g_type = "OS" if has_os else quiver.graph_type
    return Quiver(
        new_nodes,
        new_edges,
        graph_type=g_type,
        hyperedges=active_hes or None,
    )


def _pack_channels_weight(
    channels: Sequence[tuple[int, int, int]],
) -> Any:
    """Pack `(multiplicity, q_u, q_v)` channels into canonical edge weight.

    Args:
        channels (Sequence[tuple[int, int, int]]): Non-empty channel sequence
            `(mult, q_u, q_v)` ordered with `u < v`.

    Returns:
        Any: Integer weight for standard `(1, 1)` edges, 3-tuple `(m, q_u, q_v)`
        for single-channel NSL/`(p, q)` edges, or tuple of 3-tuples for
        multi-channel edges.
    """
    active = [(int(m), int(qu), int(qv)) for m, qu, qv in channels if m > 0]
    if not active:
        return 0
    if len(active) == 1:
        m, qu, qv = active[0]
        if qu == 1 and qv == 1:
            return m
        return (m, qu, qv)
    return tuple(active)


def _support_is_connected(
    adj_list: list[list[int]],
    hyperedge_tuples: list[tuple[int, ...]],
    ranks: Sequence[int],
) -> bool:
    """Check whether nonzero entries of `ranks` form one connected component.

    Args:
        adj_list (list[list[int]]): Gauge-node 2-edge adjacency list `0..n-1`.
        hyperedge_tuples (list[tuple[int, ...]]): Gauge-node index tuples of
            multi-node hyperedges (plus any flavor-bridged gauge sets).
        ranks (Sequence[int]): Non-negative integer vector of length `n`.

    Returns:
        bool: `True` if `supp(ranks)` is non-empty and connected.
    """
    supp = {idx for idx, val in enumerate(ranks) if val > 0}
    if not supp:
        return False
    if len(supp) == 1:
        return True
    active_hes = [
        he for he in hyperedge_tuples if all(idx in supp for idx in he)
    ]
    start = next(iter(supp))
    visited = {start}
    dq: deque[int] = deque([start])
    while dq:
        u = dq.popleft()
        for v in adj_list[u]:
            if v in supp and v not in visited:
                visited.add(v)
                dq.append(v)
        for he in active_hes:
            if u in he:
                for v in he:
                    if v not in visited:
                        visited.add(v)
                        dq.append(v)
    return len(visited) == len(supp)


def _has_abelian_edge_free_hyper(
    quiver: Quiver,
    node_order: list[int],
    ranks: Sequence[int],
) -> bool:
    """Detect an exact `2 * Delta == 1` free-hypermultiplet monopole on `U(1)`s.

    Tests every single-multiplicity edge `e* = (u, v)` in `supp(ranks)` whose
    endpoints both have rank 1 (`ranks[u] == ranks[v] == 1`) by checking
    whether uniform decoupled-`U(1)` shifts on the components of
    `supp(ranks)` excluding `{e*}` achieve `|q_u * m_u - q_v * m_v| == 1`
    while zeroing all other edges and all non-Abelian vector-multiplet roots.

    Args:
        quiver (Quiver): Prepared unitary quiver.
        node_order (list[int]): Ordered gauge node IDs `0..n-1`.
        ranks (Sequence[int]): Candidate gauge rank vector.

    Returns:
        bool: `True` if an exact `2 * Delta == 1` free hypermultiplet exists.
    """
    if quiver.flavor_nodes:
        return False
    supp_ids = {
        node_order[idx] for idx, val in enumerate(ranks) if val > 0
    }
    rank_by_id = {
        node_order[idx]: val
        for idx, val in enumerate(ranks)
        if val > 0
    }
    if len(supp_ids) < 2:
        return False

    active_hes = [
        he
        for he in _get_quiver_hyperedges(quiver)
        if all(u in supp_ids for u in he["nodes"])
    ]

    for u, v, data in quiver.graph.edges(data=True):
        if u == v or u not in supp_ids or v not in supp_ids:
            continue
        if rank_by_id[u] != 1 or rank_by_id[v] != 1:
            continue
        chans = _unpack_edge_channels(
            data.get("weight", 1),
            u,
            v,
            False,
            False,
        )
        active_chans = [(m, qu, qv) for m, qu, qv in chans if m > 0]
        if len(active_chans) != 1 or active_chans[0][0] != 1:
            continue
        _, qu, qv = active_chans[0]
        aqu, aqv = abs(int(qu)), abs(int(qv))

        # Build connected components of supp_ids after deleting edge (u, v)
        comp_u: set[int] = {u}
        dq: deque[int] = deque([u])
        while dq:
            cur = dq.popleft()
            for nb in quiver.graph.neighbors(cur):
                if nb == cur or nb not in supp_ids:
                    continue
                if (cur == u and nb == v) or (cur == v and nb == u):
                    continue
                if nb not in comp_u:
                    comp_u.add(nb)
                    dq.append(nb)
            for he in active_hes:
                if cur in he["nodes"]:
                    for nb in he["nodes"]:
                        if nb not in comp_u:
                            comp_u.add(nb)
                            dq.append(nb)

        if v in comp_u:
            w_c = _build_colengths_excluding_edge(quiver, comp_u, (u, v))
            if w_c is not None and abs(aqu * w_c[u] - aqv * w_c[v]) == 1:
                return True
        else:
            comp_v = supp_ids - comp_u
            # Extract the connected component containing v inside supp_ids \ {e}
            comp_v_conn: set[int] = {v}
            dq_v: deque[int] = deque([v])
            while dq_v:
                cur = dq_v.popleft()
                for nb in quiver.graph.neighbors(cur):
                    if nb == cur or nb not in comp_v:
                        continue
                    if nb not in comp_v_conn:
                        comp_v_conn.add(nb)
                        dq_v.append(nb)
                for he in active_hes:
                    if cur in he["nodes"]:
                        for nb in he["nodes"]:
                            if nb in comp_v and nb not in comp_v_conn:
                                comp_v_conn.add(nb)
                                dq_v.append(nb)
            w_u = _compute_component_colengths(quiver, comp_u)
            w_v = _compute_component_colengths(quiver, comp_v_conn)
            if (
                w_u is not None
                and w_v is not None
                and math.gcd(aqu * w_u[u], aqv * w_v[v]) == 1
            ):
                return True
    return False


def _build_colengths_excluding_edge(
    quiver: Quiver,
    subset: set[int],
    excluded_pair: tuple[int, int],
) -> dict[int, int] | None:
    """Compute coprime integer co-lengths on `subset` ignoring `excluded_pair`.

    Args:
        quiver (Quiver): Ambient unitary quiver.
        subset (set[int]): Connected vertex subset after removing
            `excluded_pair`.
        excluded_pair (tuple[int, int]): Undirected edge `(u, v)` omitted.

    Returns:
        dict[int, int] | None: Minimal coprime integer co-lengths, or `None`
        when cycle-inconsistent.
    """
    for he in _get_quiver_hyperedges(quiver):
        if all(u in subset for u in he["nodes"]) and all(
            int(c) > 0 for c in he["charges"]
        ):
            return None

    eu, ev = excluded_pair
    start = min(subset)
    frac_w: dict[int, Fraction] = {start: Fraction(1, 1)}
    dq: deque[int] = deque([start])
    while dq:
        u = dq.popleft()
        wu = frac_w[u]
        for v in quiver.graph.neighbors(u):
            if v == u or v not in subset:
                continue
            if (u == eu and v == ev) or (u == ev and v == eu):
                continue
            chans = _unpack_edge_channels(
                quiver.graph.edges[u, v].get("weight", 1),
                u,
                v,
                False,
                False,
            )
            for mult, qu, qv in chans:
                if mult <= 0:
                    continue
                expected_wv = wu * Fraction(abs(int(qu)), abs(int(qv)))
                if v not in frac_w:
                    frac_w[v] = expected_wv
                    dq.append(v)
                elif frac_w[v] != expected_wv:
                    return None
    if len(frac_w) != len(subset):
        return None
    lcm_den = 1
    for val in frac_w.values():
        lcm_den = math.lcm(lcm_den, val.denominator)
    int_w = {u: int(val * lcm_den) for u, val in frac_w.items()}
    g_all = 0
    for val_i in int_w.values():
        g_all = math.gcd(g_all, val_i)
    g_all = max(1, g_all)
    return {u: val_i // g_all for u, val_i in int_w.items()}


def _satisfies_p2_instanton_condition(
    quiver: Quiver,
    node_order: list[int],
    a_off: np.ndarray,
    self_contrib: np.ndarray,
    ranks: Sequence[int],
) -> bool:
    """Check condition `P_2` (`2401.08757` Eq. 2.3) for instanton free hypers.

    Detects subquivers consisting of a long-root `U(1)` node attached to a
    completely balanced subquiver `K''` with `(K'')^T A delta(i) == gcd(K'')`,
    whose Coulomb branch carries a decoupled center-of-mass free
    hypermultiplet.

    Args:
        quiver (Quiver): Prepared unframed unitary quiver.
        node_order (list[int]): Ordered gauge node IDs `0..n-1`.
        a_off (np.ndarray): Off-diagonal flavor balance matrix `(n, n)`.
        self_contrib (np.ndarray): Self-loop + vector contribution lookup
            `(n, max_k + 1)`.
        ranks (Sequence[int]): Candidate rank vector of length `n`.

    Returns:
        bool: `True` if `ranks` satisfies `P_2` (contains instanton free hyper).
    """
    if quiver.flavor_nodes or _get_quiver_hyperedges(quiver):
        return False
    supp_pos = [idx for idx, val in enumerate(ranks) if val > 0]
    if len(supp_pos) < 2:
        return False
    supp_ids = {node_order[idx] for idx in supp_pos}
    w_comp = _compute_component_colengths(quiver, supp_ids)
    if w_comp is None:
        return False

    k_arr = np.asarray(ranks, dtype=np.int64)
    for idx_i in supp_pos:
        if ranks[idx_i] != 1:
            continue
        gid_i = node_order[idx_i]
        if w_comp[gid_i] != 1:
            continue
        k_rem = k_arr.copy()
        k_rem[idx_i] = 0
        rem_pos = [j for j in supp_pos if j != idx_i]
        if not rem_pos:
            continue
        exc_rem = a_off @ k_rem + self_contrib[
            np.arange(len(ranks)),
            k_rem,
        ]
        if any(int(exc_rem[j]) != 0 for j in rem_pos):
            continue
        g_rem = 0
        link_sum = 0
        for j in rem_pos:
            wj = w_comp[node_order[j]]
            g_rem = math.gcd(g_rem, int(k_rem[j]) * wj)
            link_sum += int(a_off[j, idx_i]) * int(k_rem[j]) * wj
        if g_rem > 0 and link_sum == g_rem:
            return True
    return False


def _find_reducible_cut_vertex(
    quiver: Quiver,
    node_order: list[int],
    ranks: Sequence[int],
) -> tuple[int, list[set[int]]] | None:
    """Find a long-side `U(1)` articulation point on `supp(ranks)`.

    Per `2401.08757` Section 2.3, an unframed unitary quiver with a long-side
    (`w_comp[v] == 1`) `U(1)` cut-vertex `v` factorizes into the product of
    its biconnected branches glued at `v`.

    Args:
        quiver (Quiver): Prepared unframed unitary quiver.
        node_order (list[int]): Ordered gauge node IDs `0..n-1`.
        ranks (Sequence[int]): Non-negative integer rank vector.

    Returns:
        tuple[int, list[set[int]]] | None: Pair `(pos_v, branch_pos_sets)`
        giving the position `pos_v` in `0..n-1` and the `>= 2` branch position
        sets (each excluding `pos_v`), or `None` if irreducible.
    """
    if quiver.flavor_nodes or _get_quiver_hyperedges(quiver):
        return None
    supp_pos = [idx for idx, val in enumerate(ranks) if val > 0]
    if len(supp_pos) < 3:
        return None
    id_to_pos = {gid: pos for pos, gid in enumerate(node_order)}
    supp_ids = {node_order[pos] for pos in supp_pos}
    w_comp = _compute_component_colengths(quiver, supp_ids)
    if w_comp is None:
        return None

    sub_g = nx.Graph()
    for pos in supp_pos:
        sub_g.add_node(pos)
    for u, v in quiver.graph.edges():
        if u != v and u in supp_ids and v in supp_ids:
            sub_g.add_edge(id_to_pos[u], id_to_pos[v])
    if not nx.is_connected(sub_g):
        return None

    for pos_v in sorted(nx.articulation_points(sub_g)):
        if ranks[pos_v] != 1:
            continue
        gid_v = node_order[pos_v]
        if w_comp[gid_v] != 1:
            continue
        if quiver.graph.has_edge(gid_v, gid_v):
            w_self = quiver.graph.edges[gid_v, gid_v].get("weight", 1)
            chans = _unpack_self_loop_channels(w_self, "U")
            if any(
                mult > 0 and not (rep in (None, "adjoint") and abs(q_s) <= 1)
                for mult, q_s, rep, _ in chans
            ):
                continue
        rem_g = sub_g.copy()
        rem_g.remove_node(pos_v)
        branches = [set(c) for c in nx.connected_components(rem_g)]
        if len(branches) >= 2:
            return pos_v, branches
    return None


def _reduce_unitary_quiver_components(quiver: Quiver) -> list[Quiver]:
    """Split a unitary quiver into irreducible connected components.

    Repeatedly splits connected components at long-side `U(1)` articulation
    points so every returned component is connected and irreducible.

    Args:
        quiver (Quiver): Unframed or prepared unitary quiver.

    Returns:
        list[Quiver]: List of irreducible connected component `Quiver`s.
    """
    if quiver.n == 0:
        return []
    out: list[Quiver] = []
    dq: deque[Quiver] = deque(quiver.connected_components())
    while dq:
        comp = dq.popleft()
        gauge_ids = [
            idx
            for idx in sorted(comp.graph.nodes())
            if not comp.graph.nodes[idx]["data"].is_flavor
        ]
        if any(
            comp.graph.nodes[idx]["data"].algebra != "U" for idx in gauge_ids
        ):
            out.append(comp)
            continue
        ranks = [comp.graph.nodes[idx]["data"].N for idx in gauge_ids]
        cut = _find_reducible_cut_vertex(comp, gauge_ids, ranks)
        if cut is None:
            out.append(comp)
            continue
        pos_v, branches = cut
        for br_set in branches:
            br_ranks = [
                ranks[p] if (p == pos_v or p in br_set) else 0
                for p in range(len(gauge_ids))
            ]
            dq.append(_induced_subquiver_from_ranks(comp, gauge_ids, br_ranks))
    return out


def _build_unitary_excess_tables(
    quiver: Quiver,
    gauge_ids: list[int],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[list[int]],
    list[dict[str, Any]],
]:
    """Precompute vectorized integer excess tables for a unitary quiver.

    Args:
        quiver (Quiver): Prepared unitary quiver (possibly carrying multi-node
            hyperedges or frozen flavor nodes).
        gauge_ids (list[int]): Ordered gauge node IDs `0..n-1`.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, list[list[int]], list[dict]]:
        Tuple `(a_off, flavor_base, self_contrib, adj_list, he_specs)` where
        `a_off` has shape `(n, n)`, `flavor_base` has shape `(n,)`,
        `self_contrib` has shape `(n, max_k + 1)`, `adj_list` gives 2-edge
        gauge neighbors, and `he_specs` encodes active hyperedges in
        `0..n-1` coordinates.
    """
    n_g = len(gauge_ids)
    id_to_pos = {gid: pos for pos, gid in enumerate(gauge_ids)}
    max_k = max(
        (quiver.graph.nodes[gid]["data"].N for gid in gauge_ids),
        default=0,
    )
    a_off = np.zeros((n_g, n_g), dtype=np.int64)
    flavor_base = np.zeros(n_g, dtype=np.int64)
    self_contrib = np.zeros((n_g, max_k + 1), dtype=np.int64)
    adj_sets: list[set[int]] = [set() for _ in range(n_g)]

    for pos_i, gid_i in enumerate(gauge_ids):
        has_self = quiver.graph.has_edge(gid_i, gid_i)
        loop_chans = (
            _unpack_self_loop_channels(
                quiver.graph.edges[gid_i, gid_i].get("weight", 1),
                "U",
            )
            if has_self
            else []
        )
        for r_val in range(1, max_k + 1):
            n_half_self = 0
            if loop_chans:
                probe_nd = QuiverNode(rank=r_val, algebra="U", N=r_val)
                for mult, q_s, rep, _ in loop_chans:
                    if mult <= 0:
                        continue
                    eff_rep = (
                        ("fundamental" if abs(q_s) > 1 else "adjoint")
                        if rep is None
                        else rep
                    )
                    _, idx_loop, _ = _node_rep_dim_and_index(
                        probe_nd,
                        eff_rep,
                        q_s,
                    )
                    val_add = mult * idx_loop
                    n_half_self += int(round(float(val_add)))
            self_contrib[pos_i, r_val] = n_half_self - 2 * r_val

    for u, v, data in quiver.graph.edges(data=True):
        if u == v:
            continue
        u_nd = quiver.graph.nodes[u]["data"]
        v_nd = quiver.graph.nodes[v]["data"]
        chans = _unpack_edge_channels(
            data.get("weight", 1),
            u,
            v,
            u_nd.is_flavor,
            v_nd.is_flavor,
        )
        if not u_nd.is_flavor and not v_nd.is_flavor:
            pu, pv = id_to_pos[u], id_to_pos[v]
            adj_sets[pu].add(pv)
            adj_sets[pv].add(pu)
            for mult, qu, qv in chans:
                if mult > 0:
                    a_off[pu, pv] += int(mult) * abs(int(qu))
                    a_off[pv, pu] += int(mult) * abs(int(qv))
        elif u_nd.is_flavor != v_nd.is_flavor:
            g_old, f_old = (v, u) if u_nd.is_flavor else (u, v)
            f_nd = quiver.graph.nodes[f_old]["data"]
            pg = id_to_pos[g_old]
            for mult, qg, _ in _unpack_edge_channels(
                data.get("weight", 1),
                g_old,
                f_old,
                False,
                True,
            ):
                if mult > 0:
                    flavor_base[pg] += int(mult) * abs(int(qg)) * int(f_nd.N)

    he_specs: list[dict[str, Any]] = []
    for he in _get_quiver_hyperedges(quiver):
        he_mult = int(he.get("multiplicity", 1))
        if he_mult <= 0:
            continue
        he_nodes = he["nodes"]
        he_reps = he["reps"]
        he_charges = he["charges"]
        m_scale = 0.5 if he.get("matter") == "half" else 1.0
        flavor_factor = 1
        g_legs: list[tuple[int, np.ndarray, np.ndarray]] = []
        for leg_idx, old_u in enumerate(he_nodes):
            nd_u = quiver.graph.nodes[old_u]["data"]
            if nd_u.is_flavor:
                d_f, _, _ = _node_rep_dim_and_index(
                    nd_u,
                    he_reps[leg_idx],
                    he_charges[leg_idx],
                )
                flavor_factor *= int(d_f)
            else:
                pu = id_to_pos[old_u]
                dim_arr = np.zeros(max_k + 1, dtype=np.int64)
                idx_arr = np.zeros(max_k + 1, dtype=np.float64)
                for r_val in range(1, max_k + 1):
                    p_nd = QuiverNode(rank=r_val, algebra="U", N=r_val)
                    d_r, i_r, _ = _node_rep_dim_and_index(
                        p_nd,
                        he_reps[leg_idx],
                        he_charges[leg_idx],
                    )
                    dim_arr[r_val] = int(d_r)
                    idx_arr[r_val] = float(i_r)
                g_legs.append((pu, dim_arr, idx_arr))
        if flavor_factor > 0 and g_legs:
            he_specs.append(
                {
                    "scale": float(he_mult * flavor_factor) * m_scale,
                    "legs": g_legs,
                }
            )

    adj_list = [sorted(s) for s in adj_sets]
    return a_off, flavor_base, self_contrib, adj_list, he_specs


def _evaluate_batch_excess(
    k_batch: np.ndarray,
    a_off: np.ndarray,
    flavor_base: np.ndarray,
    self_contrib: np.ndarray,
    he_specs: list[dict[str, Any]],
) -> np.ndarray:
    """Compute exact node excesses on a 2D batch of rank vectors `(M, n)`.

    Args:
        k_batch (np.ndarray): Rank vector matrix of shape `(M, n)`.
        a_off (np.ndarray): Off-diagonal 2-edge flavor matrix `(n, n)`.
        flavor_base (np.ndarray): Constant flavor contribution `(n,)`.
        self_contrib (np.ndarray): Self-loop + vector contribution lookup
            `(n, max_k + 1)`.
        he_specs (list[dict[str, Any]]): Precomputed hyperedge specifications.

    Returns:
        np.ndarray: Integer/float excess array of shape `(M, n)` (with `0` on
        entries where `k_batch[:, i] == 0`).
    """
    n_g = a_off.shape[0]
    cols = np.arange(n_g)
    exc = (
        k_batch @ a_off.T
        + flavor_base[None, :]
        + self_contrib[cols, k_batch]
    )
    if he_specs:
        exc_f = exc.astype(np.float64)
        for spec in he_specs:
            legs = spec["legs"]
            scale = spec["scale"]
            leg_dims = [dim_arr[k_batch[:, pu]] for pu, dim_arr, _ in legs]
            for a_idx, (pu, _, idx_arr) in enumerate(legs):
                prod_other = np.ones(k_batch.shape[0], dtype=np.float64)
                for b_idx, d_vec in enumerate(leg_dims):
                    if b_idx != a_idx:
                        prod_other *= d_vec
                exc_f[:, pu] += scale * idx_arr[k_batch[:, pu]] * prod_other
        return np.where(k_batch > 0, exc_f, 0.0)
    return np.where(k_batch > 0, exc, 0)


def _layered_nonneg_rank_vectors(
    k_max: Sequence[int],
    a_off: np.ndarray,
    flavor_base: np.ndarray,
    self_contrib: np.ndarray,
    adj_list: list[list[int]],
    he_specs: list[dict[str, Any]],
) -> np.ndarray:
    """Enumerate all nonzero `0 <= k' <= k_max` with excess `>= 0` via NumPy.

    Processes vertices in BFS order from the highest-degree node and prunes
    partial rank vectors at each layer whenever any already-assigned positive
    vertex cannot reach non-negative excess even with unassigned neighbors at
    their maximum parent ranks.

    Args:
        k_max (Sequence[int]): Parent rank vector of length `n`.
        a_off (np.ndarray): Off-diagonal 2-edge flavor matrix `(n, n)`.
        flavor_base (np.ndarray): Constant flavor contribution `(n,)`.
        self_contrib (np.ndarray): Self-loop + vector contribution lookup.
        adj_list (list[list[int]]): Gauge adjacency list `0..n-1`.
        he_specs (list[dict[str, Any]]): Precomputed hyperedge specifications.

    Returns:
        np.ndarray: 2D `int64` array of shape `(M, n)` containing all nonzero
        rank vectors `k' <= k_max` with excess `>= 0` on every surviving node.
    """
    n_g = len(k_max)
    if n_g == 0:
        return np.zeros((0, 0), dtype=np.int64)

    # Order vertices via BFS starting from highest-degree / highest-rank vertex
    order: list[int] = []
    seen: set[int] = set()
    seeds = sorted(
        range(n_g),
        key=lambda i: (len(adj_list[i]), k_max[i]),
        reverse=True,
    )
    for seed in seeds:
        if seed in seen:
            continue
        dq: deque[int] = deque([seed])
        seen.add(seed)
        while dq:
            u = dq.popleft()
            order.append(u)
            nbs = sorted(
                adj_list[u],
                key=lambda j: (len(adj_list[j]), k_max[j]),
                reverse=True,
            )
            for nb in nbs:
                if nb not in seen:
                    seen.add(nb)
                    dq.append(nb)

    inv_order = [0] * n_g
    for step, orig_i in enumerate(order):
        inv_order[orig_i] = step

    k_ord = np.asarray([k_max[i] for i in order], dtype=np.int64)
    a_ord = a_off[np.ix_(order, order)]
    f_ord = flavor_base[order]
    s_ord = self_contrib[order]

    # Precompute maximum possible future hyperedge bonus per node in original
    # coordinates, used as a conservative sound upper bound during pruning.
    he_max_bonus = np.zeros(n_g, dtype=np.int64)
    if he_specs:
        k_max_arr = np.asarray([k_max], dtype=np.int64)
        for spec in he_specs:
            legs = spec["legs"]
            scale = spec["scale"]
            max_dims = [int(dim_arr[k_max[pu]]) for pu, dim_arr, _ in legs]
            for a_idx, (pu, _, idx_arr) in enumerate(legs):
                p_oth = 1
                for b_idx, d_m in enumerate(max_dims):
                    if b_idx != a_idx:
                        p_oth *= d_m
                max_idx = float(np.max(idx_arr[: k_max[pu] + 1]))
                he_max_bonus[pu] += int(math.ceil(scale * max_idx * p_oth))
        _ = k_max_arr
    he_bonus_ord = he_max_bonus[order]

    partial = np.zeros((1, 0), dtype=np.int64)
    for step in range(n_g):
        choices = np.arange(int(k_ord[step]) + 1, dtype=np.int64)
        m_prev = partial.shape[0]
        c_len = choices.shape[0]
        expanded = np.empty((m_prev * c_len, step + 1), dtype=np.int64)
        if step > 0:
            expanded[:, :step] = np.repeat(partial, c_len, axis=0)
        expanded[:, step] = np.tile(choices, m_prev)

        # Sound upper bound on excess for all assigned nodes 0..step
        a_assigned = a_ord[: step + 1, : step + 1]
        rem_max = (
            a_ord[: step + 1, step + 1 :] @ k_ord[step + 1 :]
            if step + 1 < n_g
            else np.zeros(step + 1, dtype=np.int64)
        )
        cols_s = np.arange(step + 1)
        ub_exc = (
            expanded @ a_assigned.T
            + f_ord[None, : step + 1]
            + rem_max[None, :]
            + he_bonus_ord[None, : step + 1]
            + s_ord[cols_s, expanded]
        )
        valid_mask = np.all((expanded == 0) | (ub_exc >= 0), axis=1)
        partial = expanded[valid_mask]
        if partial.shape[0] == 0:
            return np.zeros((0, n_g), dtype=np.int64)

    full = partial[:, inv_order]
    nonzero_mask = np.any(full > 0, axis=1)
    full = full[nonzero_mask]
    if full.shape[0] == 0:
        return full

    if he_specs:
        true_exc = _evaluate_batch_excess(
            full,
            a_off,
            flavor_base,
            self_contrib,
            he_specs,
        )
        ok_he = np.all((full == 0) | (true_exc >= -1e-12), axis=1)
        full = full[ok_he]
    return full


def _enumerate_unitary_v0(
    quiver: Quiver,
    gauge_ids: list[int],
    k_parent: tuple[int, ...],
) -> tuple[
    list[tuple[int, ...]],
    dict[tuple[int, ...], Quiver],
    np.ndarray,
    np.ndarray,
    list[list[int]],
]:
    """Build `V_0` of connected irreducible quasi-good subquivers `<= k_parent`.

    Args:
        quiver (Quiver): Connected irreducible unitary component (possibly
            carrying hyperedges or frozen flavor nodes).
        gauge_ids (list[int]): Ordered gauge node IDs `0..n-1`.
        k_parent (tuple[int, ...]): Parent gauge rank tuple.

    Returns:
        tuple[list[tuple[int, ...]], dict[tuple[int, ...], Quiver],
        np.ndarray, np.ndarray, list[list[int]]]: `(v0_list, subq_cache, a_off,
        self_contrib, adj_list)`.
    """
    a_off, flavor_base, self_contrib, adj_list, he_specs = (
        _build_unitary_excess_tables(quiver, gauge_ids)
    )
    id_to_pos = {gid: pos for pos, gid in enumerate(gauge_ids)}
    he_tuples: list[tuple[int, ...]] = []
    for he in _get_quiver_hyperedges(quiver):
        if int(he.get("multiplicity", 1)) <= 0:
            continue
        g_members = tuple(
            id_to_pos[u]
            for u in he["nodes"]
            if not quiver.graph.nodes[u]["data"].is_flavor
        )
        if len(g_members) >= 2:
            he_tuples.append(g_members)
    # Two gauge nodes sharing a common frozen flavor node stay connected in a
    # framed hyperedge/quiver component? No: separate gauge components attached
    # to a shared flavor node factorize on the Coulomb branch! Keep gauge-only
    # connectivity in he_tuples and adj_list.

    cand_arr = _layered_nonneg_rank_vectors(
        k_parent,
        a_off,
        flavor_base,
        self_contrib,
        adj_list,
        he_specs,
    )

    v0_list: list[tuple[int, ...]] = []
    subq_cache: dict[tuple[int, ...], Quiver] = {}
    has_hes = bool(he_specs)

    for row in cand_arr:
        k_tup = tuple(int(x) for x in row)
        if not _support_is_connected(adj_list, he_tuples, k_tup):
            continue
        if _has_abelian_edge_free_hyper(quiver, gauge_ids, k_tup):
            continue
        if _satisfies_p2_instanton_condition(
            quiver,
            gauge_ids,
            a_off,
            self_contrib,
            k_tup,
        ):
            continue
        cut_info = _find_reducible_cut_vertex(quiver, gauge_ids, k_tup)
        if cut_info is not None:
            pos_v, branches = cut_info
            # When k_parent[pos_v] >= len(branches), the reduced multiset is
            # already generated by fission/disjoint sums in L(Q). Only retain
            # k_tup if breaking a cycle leaves k_parent[pos_v] < len(branches).
            if k_parent[pos_v] >= len(branches):
                continue

        sub_q = _induced_subquiver_from_ranks(quiver, gauge_ids, k_tup)
        cls_q = classify_quiver(sub_q)
        if cls_q != "Good":
            if k_tup == k_parent and cls_q == "Ugly":
                subq_cache[k_tup] = sub_q
            continue
        if not has_hes and int(sub_q.dim_cb) <= 0:
            continue
        if has_hes and int(sub_q.dim_cb) <= 0:
            continue
        v0_list.append(k_tup)
        subq_cache[k_tup] = sub_q

    return v0_list, subq_cache, a_off, self_contrib, adj_list


def _multiset_leq(
    low: tuple[tuple[int, ...], ...],
    high: tuple[tuple[int, ...], ...],
) -> bool:
    """Test `low <= high` in the `2504.05373` Definition 7 fission poset.

    Checks whether the vectors of `low` can be partitioned into `len(high)`
    buckets (possibly empty) whose componentwise vector sums are `<= high[j]`.

    Args:
        low (tuple[tuple[int, ...], ...]): Lower multiset of rank vectors.
        high (tuple[tuple[int, ...], ...]): Upper multiset of rank vectors.

    Returns:
        bool: `True` if `low` is dominated by or equal to `high`.
    """
    if not low:
        return True
    if not high:
        return False
    n_dim = len(high[0])
    # Sort `low` in decreasing total rank so backtracking fails fast
    items = sorted(low, key=sum, reverse=True)
    rem = [list(h_vec) for h_vec in high]
    m_bins = len(rem)

    def _assign(idx: int) -> bool:
        """Recursively place `items[idx]` into an eligible bin of `rem`.

        Args:
            idx (int): Index in `items` currently being placed.

        Returns:
            bool: `True` if `items[idx:]` all fit into `rem`.
        """
        if idx == len(items):
            return True
        vec = items[idx]
        tried_states: set[tuple[int, ...]] = set()
        for b_idx in range(m_bins):
            bin_rem = rem[b_idx]
            state_key = tuple(bin_rem)
            if state_key in tried_states:
                continue
            if all(vec[d] <= bin_rem[d] for d in range(n_dim)):
                tried_states.add(state_key)
                for d in range(n_dim):
                    bin_rem[d] -= vec[d]
                if _assign(idx + 1):
                    for d in range(n_dim):
                        bin_rem[d] += vec[d]
                    return True
                for d in range(n_dim):
                    bin_rem[d] += vec[d]
        return False

    return _assign(0)


def _find_disjoint_decay_multisets(
    v0_proper: list[tuple[int, ...]],
    adj_list: list[list[int]],
    k_parent: tuple[int, ...],
) -> list[tuple[tuple[int, ...], ...]]:
    """Find candidate decay multisets `k_2^{(1)} + ... + k_2^{(r)} < k_parent`.

    Includes single-component decays (`r == 1`) for maximal elements of
    `v0_proper` and multi-component decays (`r >= 2`) whose supports are
    pairwise disjoint and non-adjacent in `adj_list`.

    Args:
        v0_proper (list[tuple[int, ...]]): Proper sub-vectors `v0` excluding
            `{k_parent}`.
        adj_list (list[list[int]]): Gauge 2-edge adjacency list `0..n-1`.
        k_parent (tuple[int, ...]): Parent rank tuple.

    Returns:
        list[tuple[tuple[int, ...], ...]]: Candidate decay multisets (sorted
        tuples of rank vectors).
    """
    if not v0_proper:
        return []
    n_g = len(k_parent)
    m_v = len(v0_proper)
    supp_masks: list[int] = []
    closed_masks: list[int] = []
    for vec in v0_proper:
        s_mask = 0
        c_mask = 0
        for i, val in enumerate(vec):
            if val > 0:
                bit = 1 << i
                s_mask |= bit
                c_mask |= bit
                for nb in adj_list[i]:
                    c_mask |= 1 << nb
        supp_masks.append(s_mask)
        closed_masks.append(c_mask)

    # Identify vectors maximal within v0_proper
    is_dominated_single = [False] * m_v
    for i in range(m_v):
        vi = v0_proper[i]
        for j in range(m_v):
            if i != j:
                vj = v0_proper[j]
                if all(vi[d] <= vj[d] for d in range(n_g)) and vi != vj:
                    is_dominated_single[i] = True
                    break

    results: set[tuple[tuple[int, ...], ...]] = set()
    for i in range(m_v):
        if not is_dominated_single[i]:
            results.add((v0_proper[i],))

    # Multi-component disjoint non-adjacent decays (e.g. LST_E7 / LST_E8)
    # Group by support mask, keeping only maximal rank vectors per support mask
    max_per_supp: list[int] = []
    for i in range(m_v):
        vi = v0_proper[i]
        si = supp_masks[i]
        better_same_supp = any(
            j != i
            and supp_masks[j] == si
            and all(vi[d] <= v0_proper[j][d] for d in range(n_g))
            for j in range(m_v)
        )
        if not better_same_supp:
            max_per_supp.append(i)

    def _extend_disjoint(
        start_pos: int,
        chosen: list[int],
        used_supp: int,
        used_closed: int,
    ) -> None:
        """Backtrack pairwise disjoint and non-adjacent component sets.

        Args:
            start_pos (int): Next index into `max_per_supp`.
            chosen (list[int]): Currently chosen indices into `v0_proper`.
            used_supp (int): Union bitmask of chosen supports.
            used_closed (int): Union bitmask of chosen closed neighborhoods.
        """
        if len(chosen) >= 2:
            tup = tuple(sorted(v0_proper[idx] for idx in chosen))
            results.add(tup)
        for pos in range(start_pos, len(max_per_supp)):
            idx = max_per_supp[pos]
            s_m = supp_masks[idx]
            c_m = closed_masks[idx]
            if (used_closed & s_m) != 0 or (c_m & used_supp) != 0:
                continue
            _extend_disjoint(
                pos + 1,
                chosen + [idx],
                used_supp | s_m,
                used_closed | c_m,
            )

    _extend_disjoint(0, [], 0, 0)
    return list(results)


def _build_unitary_decay_slice_quiver(
    quiver: Quiver,
    gauge_ids: list[int],
    a_off: np.ndarray,
    k1: Sequence[int],
    k2_components: Sequence[Sequence[int]],
) -> Quiver:
    """Construct the rebalanced slice quiver for a unitary/NSL/`(p, q)` decay.

    Given `k1 -> sum_alpha k2_alpha` with `delta = k1 - sum_alpha k2_alpha > 0`,
    takes the induced subquiver on `delta` and attaches one `U(1)` rebalancing
    node `u_alpha` for each irreducible connected component `k2_alpha` using
    co-length-weighted balance `C_{i -> alpha} = (A k2_alpha)_i` and
    `C_{alpha -> i} = (C_{i -> alpha} * w_i) // gcd_j(k2_{alpha, j} * w_j)`.

    Args:
        quiver (Quiver): Prepared connected unitary component.
        gauge_ids (list[int]): Ordered gauge node IDs `0..n-1`.
        a_off (np.ndarray): Off-diagonal 2-edge flavor matrix `(n, n)`.
        k1 (Sequence[int]): Parent rank vector of length `n`.
        k2_components (Sequence[Sequence[int]]): Disjoint irreducible component
            rank vectors of the decay child (empty for terminal decay).

    Returns:
        Quiver: Rebalanced slice `Quiver` whose Coulomb branch is the
        transverse slice of `k1 -> k2`.
    """
    n_g = len(gauge_ids)
    k2_sum = [0] * n_g
    for comp_vec in k2_components:
        for i in range(n_g):
            k2_sum[i] += int(comp_vec[i])
    delta = [int(k1[i]) - k2_sum[i] for i in range(n_g)]
    if not k2_components:
        return _induced_subquiver_from_ranks(quiver, gauge_ids, delta)

    delta_pos = [i for i, val in enumerate(delta) if val > 0]
    if not delta_pos:
        return Quiver([], [])

    # Special case: single rank-1 node with an adjoint self-loop and zero
    # rebalancing balance (e.g. U(3)@ -> U(2)@), representing non-normal `m`.
    all_ids_set = set(gauge_ids)
    w_global = _compute_component_colengths(quiver, all_ids_set)

    pos_to_new: dict[int, int] = {}
    slice_nodes: list[QuiverNode] = []
    for pos_i in delta_pos:
        pos_to_new[pos_i] = len(slice_nodes)
        d_val = delta[pos_i]
        slice_nodes.append(
            QuiverNode(rank=d_val, algebra="U", is_flavor=False, N=d_val)
        )

    slice_edges: list[tuple[int, int, Any]] = []
    id_to_pos = {gid: pos for pos, gid in enumerate(gauge_ids)}
    delta_id_set = {gauge_ids[p] for p in delta_pos}

    for u, v, data in quiver.graph.edges(data=True):
        if u == v or u not in delta_id_set or v not in delta_id_set:
            continue
        nu = pos_to_new[id_to_pos[u]]
        nv = pos_to_new[id_to_pos[v]]
        w = data.get("weight", 1)
        if nu < nv:
            slice_edges.append((nu, nv, w))
        else:
            chans = _unpack_edge_channels(w, v, u, False, False)
            slice_edges.append((nv, nu, _pack_channels_weight(chans)))

    # Connect each irreducible component k2_alpha via a U(1) rebalancing node
    reb_incident_delta: set[int] = set()
    active_hes = _get_quiver_hyperedges(quiver)

    for comp_vec in k2_components:
        comp_pos = [j for j, val in enumerate(comp_vec) if val > 0]
        if not comp_pos:
            continue
        comp_ids = {gauge_ids[j] for j in comp_pos}
        w_local = (
            w_global
            if w_global is not None
            else _compute_component_colengths(quiver, comp_ids)
        )

        g_alpha = 0
        if w_local is not None:
            for j in comp_pos:
                g_alpha = math.gcd(
                    g_alpha,
                    int(comp_vec[j]) * int(w_local[gauge_ids[j]]),
                )
        else:
            for j in comp_pos:
                g_alpha = math.gcd(g_alpha, int(comp_vec[j]))
        g_alpha = max(1, g_alpha)

        pending_reb_edges: list[tuple[int, Any]] = []
        for pos_i in delta_pos:
            gid_i = gauge_ids[pos_i]
            # Diagonal A_{i, i} in balance matrix is (-2 + 2 * g_loop)
            diag_aii = -2
            if quiver.graph.has_edge(gid_i, gid_i):
                l_chans = _unpack_self_loop_channels(
                    quiver.graph.edges[gid_i, gid_i].get("weight", 1),
                    "U",
                )
                g_loops = sum(
                    m
                    for m, qs, rep, _ in l_chans
                    if m > 0 and rep in (None, "adjoint") and abs(qs) <= 1
                )
                diag_aii = -2 + 2 * g_loops
            b_i = diag_aii * int(comp_vec[pos_i]) + sum(
                int(a_off[pos_i, j]) * int(comp_vec[j])
                for j in comp_pos
                if j != pos_i
            )
            # Include hyperedge rebalancing flavors when all other legs lie in
            # this component
            for he in active_hes:
                he_mult = int(he.get("multiplicity", 1))
                if he_mult <= 0 or gid_i not in he["nodes"]:
                    continue
                other_g = [
                    id_to_pos[u]
                    for u in he["nodes"]
                    if (
                        u != gid_i
                        and not quiver.graph.nodes[u]["data"].is_flavor
                    )
                ]
                if other_g and all(comp_vec[p_o] > 0 for p_o in other_g):
                    prod_f = he_mult
                    for idx_l, u_l in enumerate(he["nodes"]):
                        if u_l == gid_i:
                            continue
                        nd_l = quiver.graph.nodes[u_l]["data"]
                        r_l = nd_l.N if nd_l.is_flavor else int(
                            comp_vec[id_to_pos[u_l]]
                        )
                        p_nd = QuiverNode(
                            rank=r_l,
                            algebra=nd_l.algebra,
                            is_flavor=nd_l.is_flavor,
                            N=r_l,
                        )
                        d_l, _, _ = _node_rep_dim_and_index(
                            p_nd,
                            he["reps"][idx_l],
                            he["charges"][idx_l],
                        )
                        prod_f *= int(d_l)
                    b_i += prod_f

            if b_i <= 0:
                continue
            c_i_to_reb = int(b_i)
            if w_global is not None and gid_i in w_global:
                wi = int(w_global[gid_i])
                c_reb_to_i = max(1, (c_i_to_reb * wi) // g_alpha)
            else:
                c_reb_to_i = max(1, c_i_to_reb // g_alpha)
            m_par = math.gcd(c_i_to_reb, c_reb_to_i)
            qi = c_i_to_reb // m_par
            qreb = c_reb_to_i // m_par
            w_edge: Any = (
                m_par if (qi == 1 and qreb == 1) else (m_par, qi, qreb)
            )
            pending_reb_edges.append((pos_to_new[pos_i], w_edge))

        if pending_reb_edges:
            reb_idx = len(slice_nodes)
            slice_nodes.append(
                QuiverNode(
                    rank=1,
                    algebra="U",
                    is_flavor=False,
                    is_rebalancing=True,
                    N=1,
                )
            )
            for nu, w_e in pending_reb_edges:
                reb_incident_delta.add(nu)
                slice_edges.append((nu, reb_idx, w_e))

    # Add self-loops on delta nodes; preserve single U(1)@ loop only when
    # isolated (slice `m`), stripping gauge-neutral U(1) loops otherwise.
    has_non_self = {u for u, v, _ in slice_edges if u != v} | {
        v for u, v, _ in slice_edges if u != v
    }
    for pos_i in delta_pos:
        gid_i = gauge_ids[pos_i]
        if not quiver.graph.has_edge(gid_i, gid_i):
            continue
        nu = pos_to_new[pos_i]
        w_self = quiver.graph.edges[gid_i, gid_i].get("weight", 1)
        if delta[pos_i] == 1:
            l_chans = _unpack_self_loop_channels(w_self, "U")
            all_adj = all(
                rep in (None, "adjoint") and abs(qs) <= 1
                for m, qs, rep, _ in l_chans
                if m > 0
            )
            if all_adj and (len(slice_nodes) > 1 or nu in has_non_self):
                continue
        slice_edges.append((nu, nu, w_self))

    # Retain any active multi-leg hyperedges wholly supported on delta
    slice_hes: list[dict[str, Any]] = []
    for he in active_hes:
        if int(he.get("multiplicity", 1)) <= 0:
            continue
        if all(u in delta_id_set for u in he["nodes"]):
            he_cp = dict(he)
            he_cp["nodes"] = tuple(
                pos_to_new[id_to_pos[u]] for u in he["nodes"]
            )
            slice_hes.append(he_cp)

    return Quiver(
        slice_nodes,
        slice_edges,
        graph_type="U",
        hyperedges=slice_hes or None,
    )


def _unitary_fission_slice_label(
    quiver: Quiver,
    gauge_ids: list[int],
    k_a: Sequence[int],
    k_b: Sequence[int],
    mu: int,
    delta_cb: int = 1,
) -> str:
    """Compute the transverse slice label for fission `k -> k_a + k_b`.

    Follows `2401.08757` Section 2.3 on codimension-1 binary-edge fissions:
    compares co-length-weighted rank gcds `G(k_a)` and `G(k_b)`, returning
    `mu * m` when `G(k_a) != G(k_b)`, `mu * A1` when topological loop genus
    `g <= 1` and `G(k_a) == G(k_b)`, and `mu * D_{g + 1}` (`mu * A3` for
    `g == 2`) when `g >= 2` and `G(k_a) == G(k_b)`. When multi-leg hyperedges
    enlarge the matter kernel so `delta_cb > 1` (`2610.37766`, `2612.00127`),
    returns `mu * slice_d{delta_cb}`.

    Args:
        quiver (Quiver): Connected irreducible unitary component.
        gauge_ids (list[int]): Ordered gauge node IDs `0..n-1`.
        k_a (Sequence[int]): First fission fragment rank vector.
        k_b (Sequence[int]): Second fission fragment rank vector.
        mu (int): Multiplicity of `quiver` in the parent multiset.
        delta_cb (int, optional): Quaternionic Coulomb-branch codimension of
            the fission transition. Defaults to `1`.

    Returns:
        str: Canonical fission transverse slice label.
    """
    if delta_cb > 1:
        return _apply_slice_multiplicity(f"slice_d{delta_cb}", mu)
    all_ids = set(gauge_ids)
    w_global = _compute_component_colengths(quiver, all_ids)

    def _weighted_gcd(vec: Sequence[int]) -> int:
        """Compute co-length-weighted rank gcd of fragment `vec`.

        Args:
            vec (Sequence[int]): Fragment rank vector.

        Returns:
            int: Positive integer weighted rank gcd.
        """
        supp_ids = {gauge_ids[i] for i, v in enumerate(vec) if v > 0}
        w_map = (
            w_global
            if w_global is not None
            else _compute_component_colengths(quiver, supp_ids)
        )
        g_val = 0
        for i, v in enumerate(vec):
            if v > 0:
                wi = int(w_map[gauge_ids[i]]) if w_map is not None else 1
                g_val = math.gcd(g_val, int(v) * wi)
        return max(1, g_val)

    g_a = _weighted_gcd(k_a)
    g_b = _weighted_gcd(k_b)
    if g_a != g_b:
        return _apply_slice_multiplicity("m", mu)

    # Topological loop genus g_top = E_undir - V + 1 + sum(self_loops)
    v_cnt = len(gauge_ids)
    e_undir = 0
    self_loops = 0
    for u, v, data in quiver.graph.edges(data=True):
        if u not in all_ids or v not in all_ids:
            continue
        if u == v:
            chans = _unpack_self_loop_channels(data.get("weight", 1), "U")
            self_loops += sum(m for m, _, _, _ in chans if m > 0)
        else:
            e_undir += 1
    g_top = e_undir - v_cnt + 1 + self_loops
    if g_top >= 2:
        base_lbl = "A3" if g_top == 2 else f"D{g_top + 1}"
        return _apply_slice_multiplicity(base_lbl, mu)
    return _apply_slice_multiplicity("A1", mu)


def _single_unitary_component_transitions(
    comp: Quiver,
    *,
    mu: int = 1,
) -> list[tuple[str, str, tuple[Quiver, ...], int]]:
    """Compute elementary decays and fissions of one connected unitary quiver.

    Args:
        comp (Quiver): Connected irreducible unitary component.
        mu (int, optional): Multiplicity of `comp` in the parent multiset.
            Defaults to `1`.

    Returns:
        list[tuple[str, str, tuple[Quiver, ...], int]]: Tuples
        `(kind, slice_label, child_quivers, delta_cb)`.
    """
    parent_cb = int(comp.dim_cb)
    if comp.n == 0 or parent_cb <= 0:
        return []

    gauge_ids = [
        idx
        for idx in sorted(comp.graph.nodes())
        if not comp.graph.nodes[idx]["data"].is_flavor
    ]
    k_parent = tuple(comp.graph.nodes[idx]["data"].N for idx in gauge_ids)
    v0_list, subq_cache, a_off, _, adj_list = _enumerate_unitary_v0(
        comp,
        gauge_ids,
        k_parent,
    )
    v0_proper = [v for v in v0_list if v != k_parent]
    v0_proper_set = set(v0_proper)

    # Terminal decay only when V_0 \ {k_parent} is empty
    if not v0_proper:
        slice_lbl = _canonicalize_decay_slice_label(comp, parent_cb)
        return [
            (
                "decay",
                _apply_slice_multiplicity(slice_lbl, mu),
                (Quiver([], []),),
                parent_cb,
            )
        ]

    # 1. Candidate fissions: k_a + k_b == k_parent with k_a, k_b in v0_proper
    fission_multisets: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    seen_fiss: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for k_a in v0_proper:
        k_b = tuple(k_parent[i] - k_a[i] for i in range(len(k_parent)))
        if k_b in v0_proper_set:
            pair = (k_a, k_b) if k_a <= k_b else (k_b, k_a)
            if pair not in seen_fiss:
                seen_fiss.add(pair)
                qa = subq_cache[pair[0]]
                qb = subq_cache[pair[1]]
                if parent_cb - (int(qa.dim_cb) + int(qb.dim_cb)) >= 1:
                    fission_multisets.append(pair)

    # 2. Candidate non-terminal decays
    decay_multisets = _find_disjoint_decay_multisets(
        v0_proper,
        adj_list,
        k_parent,
    )

    all_candidates: list[tuple[str, tuple[tuple[int, ...], ...]]] = [
        ("fission", pair) for pair in fission_multisets
    ] + [("decay", dec_m) for dec_m in decay_multisets]

    # 3. Exact cover-relation filtering via Definition 7 partial order
    cover_candidates: list[tuple[str, tuple[tuple[int, ...], ...]]] = []
    for idx_i, (kind_i, ms_i) in enumerate(all_candidates):
        dominated = False
        for idx_j, (_kind_j, ms_j) in enumerate(all_candidates):
            if idx_i == idx_j or ms_i == ms_j:
                continue
            if _multiset_leq(ms_i, ms_j) and not _multiset_leq(ms_j, ms_i):
                dominated = True
                break
        if not dominated:
            cover_candidates.append((kind_i, ms_i))

    # 4. Build concrete child Quivers, deduplicate up to graph isomorphism, and
    # identify transverse slices
    out: list[tuple[str, str, tuple[Quiver, ...], int]] = []
    seen_targets: list[tuple[str, Quiver]] = []

    for kind_c, ms_c in cover_candidates:
        if kind_c == "fission":
            ka, kb = ms_c[0], ms_c[1]
            qa = subq_cache[ka]
            qb = subq_cache[kb]
            packed_check = pack_disjoint_quivers([qa, qb])
            delta_cb = parent_cb - (int(qa.dim_cb) + int(qb.dim_cb))
            if delta_cb <= 0:
                continue
            if any(
                k_prev == "fission"
                and packed_check.is_isomorphic(
                    q_prev,
                    include_rebalancing=False,
                )
                for k_prev, q_prev in seen_targets
            ):
                continue
            seen_targets.append(("fission", packed_check))
            s_lbl = _unitary_fission_slice_label(
                comp,
                gauge_ids,
                ka,
                kb,
                mu,
                delta_cb=delta_cb,
            )
            out.append(("fission", s_lbl, (qa, qb), delta_cb))
        else:
            # Expand any broken-cycle reducible component into its reduced parts
            comp_quivers: list[Quiver] = []
            reb_vectors: list[tuple[int, ...]] = []
            for vec in ms_c:
                cut_info = _find_reducible_cut_vertex(comp, gauge_ids, vec)
                if cut_info is None:
                    comp_quivers.append(subq_cache[vec])
                    reb_vectors.append(vec)
                else:
                    pos_v, branches = cut_info
                    for br_set in branches:
                        br_vec = tuple(
                            vec[p] if (p == pos_v or p in br_set) else 0
                            for p in range(len(gauge_ids))
                        )
                        comp_quivers.append(
                            _induced_subquiver_from_ranks(
                                comp,
                                gauge_ids,
                                br_vec,
                            )
                        )
                        reb_vectors.append(br_vec)

            child_q = (
                comp_quivers[0]
                if len(comp_quivers) == 1
                else pack_disjoint_quivers(comp_quivers)
            )
            delta_cb = parent_cb - int(child_q.dim_cb)
            if delta_cb <= 0:
                continue
            if any(
                k_prev == "decay"
                and child_q.is_isomorphic(q_prev, include_rebalancing=False)
                for k_prev, q_prev in seen_targets
            ):
                continue
            seen_targets.append(("decay", child_q))
            slice_q = _build_unitary_decay_slice_quiver(
                comp,
                gauge_ids,
                a_off,
                k_parent,
                reb_vectors,
            )
            base_s = _canonicalize_decay_slice_label(slice_q, delta_cb)
            out.append(
                (
                    "decay",
                    _apply_slice_multiplicity(base_s, mu),
                    (child_q,),
                    delta_cb,
                )
            )

    out.sort(
        key=lambda item: (
            0 if item[0] == "decay" else 1,
            item[3],
            sort_algebra_labels([item[1]])[0],
        )
    )
    return out


# ---------------------------------------------------------------------------
# Orthosymplectic Decay and Fission (`Lawrie:2024wan`, `arXiv:2412.15202`)
# ---------------------------------------------------------------------------


def _has_os_nodes(quiver: Quiver) -> bool:
    """Return `True` if `quiver` contains any `SO` or `USp` nodes.

    Args:
        quiver (Quiver): Quiver to inspect.

    Returns:
        bool: `True` when at least one node has algebra `"SO"` or `"USp"`.
    """
    return any(nd.algebra in ("SO", "USp") for nd in quiver.nodes)


def _os_effective_balances(
    quiver: Quiver,
    *,
    allow_b_minus_1: bool = True,
) -> tuple[dict[int, Fraction], bool]:
    """Compute exact rational OS node balances with `2412.15202` Rules 1 and 2.

    Applies the Rule 1 half-integer-monopole effective flavor adjustment on
    `SO(6)` gauge nodes of unframed orthosymplectic quivers (`5/8` for leaf
    `USp(2)` neighbors and `5/4` for `USp(2)-SO(2)` tail neighbors) and checks
    Rule 2 admissibility (`b >= -1`, no fractional `-1 < b < 0` on `SO(6)`, and
    no completely uncharged gauge nodes).

    Args:
        quiver (Quiver): Orthosymplectic quiver to evaluate.
        allow_b_minus_1 (bool, optional): Whether integer `b == -1` bad nodes
            are admissible (Rule 2 permits `b == -1` in decays; Rule 4a
            requires `b >= 0` in fissions). Defaults to `True`.

    Returns:
        tuple[dict[int, Fraction], bool]: Pair `(balances, is_admissible)`.
    """
    if quiver.n == 0:
        return {}, True

    raw_exc = compute_excess(quiver)
    has_flavors = bool(quiver.flavor_nodes)
    balances: dict[int, Fraction] = {}

    for gid in sorted(quiver.graph.nodes()):
        nd = quiver.graph.nodes[gid]["data"]
        if nd.is_flavor:
            continue
        # Reject uncharged gauge nodes with zero matter neighbors and no loops
        nbs = list(quiver.graph.neighbors(gid))
        touches_he = any(
            gid in he["nodes"] and int(he.get("multiplicity", 1)) > 0
            for he in _get_quiver_hyperedges(quiver)
        )
        if not nbs and not touches_he:
            return balances, False

        if (
            not has_flavors
            and nd.algebra == "SO"
            and nd.N == 6
            and not touches_he
        ):
            nf_adj = Fraction(0, 1)
            for nb in nbs:
                nb_nd = quiver.graph.nodes[nb]["data"]
                if nb == gid:
                    # Self-loop fallback via raw excess
                    nf_adj += Fraction(str(raw_exc[gid])) + Fraction(5, 1)
                    continue
                w = quiver.graph.edges[gid, nb].get("weight", 1)
                chans = _unpack_edge_channels(
                    w,
                    gid,
                    nb,
                    False,
                    nb_nd.is_flavor,
                )
                is_single_std = (
                    len(chans) == 1 and chans[0] == (1, 1, 1)
                )
                if (
                    is_single_std
                    and not nb_nd.is_flavor
                    and nb_nd.algebra == "USp"
                    and nb_nd.N == 2
                    and not quiver.graph.has_edge(nb, nb)
                ):
                    nb_neighbors = [
                        x for x in quiver.graph.neighbors(nb) if x != nb
                    ]
                    if len(nb_neighbors) == 1:
                        nf_adj += Fraction(5, 8)
                        continue
                    if len(nb_neighbors) == 2:
                        other = (
                            nb_neighbors[0]
                            if nb_neighbors[1] == gid
                            else nb_neighbors[1]
                        )
                        oth_nd = quiver.graph.nodes[other]["data"]
                        w_oth = quiver.graph.edges[nb, other].get("weight", 1)
                        c_oth = _unpack_edge_channels(
                            w_oth,
                            nb,
                            other,
                            False,
                            oth_nd.is_flavor,
                        )
                        oth_deg = len(
                            [
                                x
                                for x in quiver.graph.neighbors(other)
                                if x != other
                            ]
                        )
                        if (
                            not oth_nd.is_flavor
                            and oth_nd.algebra == "SO"
                            and oth_nd.N == 2
                            and oth_deg == 1
                            and len(c_oth) == 1
                            and c_oth[0] == (1, 1, 1)
                        ):
                            nf_adj += Fraction(5, 4)
                            continue
                mult_sum = sum(m * abs(q_g) for m, q_g, _ in chans if m > 0)
                eff_n = (
                    nb_nd.N
                    if nb_nd.algebra in ("SO", "USp")
                    else 2 * nb_nd.N
                )
                nf_adj += Fraction(mult_sum * eff_n, 2)
            b_val = nf_adj - Fraction(5, 1)
        else:
            b_val = Fraction(str(raw_exc[gid]))

        balances[gid] = b_val
        if nd.algebra == "U" or not allow_b_minus_1:
            if b_val < 0:
                return balances, False
        else:
            if b_val < -1:
                return balances, False
            if -1 < b_val < 0:
                return balances, False

    if not has_flavors:
        os_gids = [
            gid
            for gid in sorted(quiver.graph.nodes())
            if not quiver.graph.nodes[gid]["data"].is_flavor
        ]
        if os_gids and all(
            quiver.graph.nodes[gid]["data"].algebra in ("SO", "USp")
            and quiver.graph.nodes[gid]["data"].N % 2 == 0
            for gid in os_gids
        ):
            # Exact half-integer shifted lattice monopole bound 2*Delta >= 2
            # across every connected component (`2412.15202` Section 4.1).
            for comp_nodes in nx.connected_components(
                quiver.graph.subgraph(os_gids)
            ):
                two_delta = 0
                for u in comp_nodes:
                    nd_u = quiver.graph.nodes[u]["data"]
                    ru = nd_u.rank
                    if nd_u.algebra == "SO":
                        two_delta -= ru * (ru - 1)
                    else:
                        two_delta -= ru * (ru + 1)
                for u, v, edata in quiver.graph.subgraph(comp_nodes).edges(
                    data=True
                ):
                    if u == v:
                        continue
                    ru = quiver.graph.nodes[u]["data"].rank
                    rv = quiver.graph.nodes[v]["data"].rank
                    ch = _unpack_edge_channels(
                        edata.get("weight", 1),
                        u,
                        v,
                        False,
                        False,
                    )
                    m_tot = sum(m for m, _, _ in ch if m > 0)
                    two_delta += m_tot * ru * rv
                if two_delta < 2:
                    return balances, False

    return balances, True


def _identify_os_table2_balanced_slice(
    quiver: Quiver,
    gauge_ids: list[int],
    n_parent: Sequence[int],
    n_child: Sequence[int],
    parent_balances: dict[int, Fraction],
    child_balances: dict[int, Fraction],
    delta_cb: int,
) -> str:
    """Identify the transverse slice of an OS decay `n_parent -> n_child`.

    Matches single-node decays (`a_1`, `A_k`, `D_k`, `m`) and multi-node
    balanced decays from `2412.15202` Table 2 (`d_n`, `b_n`, `c_n`, `a_2`,
    `a_4`, `a_5`, `a_7`, `e_7`, `e_8`).

    Args:
        quiver (Quiver): Parent connected OS quiver.
        gauge_ids (list[int]): Ordered gauge node IDs `0..n-1`.
        n_parent (Sequence[int]): Parent defining `N` vector.
        n_child (Sequence[int]): Child defining `N` vector.
        parent_balances (dict[int, Fraction]): Parent effective balances.
        child_balances (dict[int, Fraction]): Child effective balances.
        delta_cb (int): Quaternionic Coulomb-branch codimension `>= 1`.

    Returns:
        str: Canonical transverse slice label.
    """
    diff = [int(n_parent[i]) - int(n_child[i]) for i in range(len(gauge_ids))]
    changed_pos = [i for i, d in enumerate(diff) if d > 0]
    has_flavors = bool(quiver.flavor_nodes)

    # Rule 3b: decaying m nodes that had b == -1 gives c_m (c_1 = A1)
    if all(parent_balances[gauge_ids[i]] == -1 for i in changed_pos):
        m_bad = len(changed_pos)
        return "A1" if m_bad == 1 else f"c{m_bad}"

    # Single-node rank reduction by 2 (`delta_cb == 1`)
    if len(changed_pos) == 1 and diff[changed_pos[0]] == 2:
        pos0 = changed_pos[0]
        gid0 = gauge_ids[pos0]
        nd0 = quiver.graph.nodes[gid0]["data"]
        b0 = parent_balances[gid0]
        created_new_bad = any(
            child_balances.get(gid, Fraction(0, 1)) == -1
            and parent_balances.get(gid, Fraction(0, 1)) >= 0
            for gid in child_balances
        )
        if created_new_bad and not has_flavors:
            return "m"
        if nd0.algebra == "USp":
            # Rebalanced USp(2) sees b0 + 3 full fundamentals (SO(2 * nf_eff))
            nf_eff = int(math.floor(float(b0))) + 3
            if nf_eff <= 2:
                return "2A1"
            if nf_eff == 3:
                return "A3"
            return f"D{nf_eff}"
        if nd0.algebra == "SO":
            if has_flavors:
                # Framed SO(2)-[USp(2*m)] has m = (b0 + 1) USp(2) units
                m_units = int(math.floor(float(b0))) + 1
                return f"A{max(1, m_units - 1)}"
            k_idx = max(1, int(round(2 * float(b0) + 1)))
            return f"A{k_idx}"

    # Multi-node subtracted subquiver matching Table 2
    sub_diff = _induced_subquiver_from_ranks(
        quiver,
        gauge_ids,
        [
            diff[i] if i in changed_pos else 0
            for i in range(len(gauge_ids))
        ],
    )
    if not sub_diff.flavor_nodes:
        direct_lbl = identify_elementary_slice(sub_diff)
        if direct_lbl is not None:
            return _map_affine_label_to_slice(direct_lbl)

    # Check Table 2 structures on changed_pos
    changed_ids = [gauge_ids[i] for i in changed_pos]
    algs = [quiver.graph.nodes[gid]["data"].algebra for gid in changed_ids]
    diffs_only = [diff[i] for i in changed_pos]

    if delta_cb == 17 and len(changed_pos) == 11 and sorted(diffs_only) == [
        2,
        2,
        2,
        2,
        2,
        2,
        4,
        4,
        4,
        4,
        6,
    ]:
        return "e7"
    if delta_cb == 29 and len(changed_pos) == 14 and sorted(diffs_only) == [
        2,
        2,
        2,
        2,
        2,
        4,
        4,
        4,
        4,
        4,
        6,
        6,
        6,
        8,
    ]:
        return "e8"

    if all(d == 2 for d in diffs_only):
        sub_g = quiver.graph.subgraph(changed_ids)
        if nx.is_connected(sub_g):
            n_so = sum(1 for a in algs if a == "SO")
            n_usp = sum(1 for a in algs if a == "USp")
            degs = sorted(d for _, d in sub_g.degree())
            is_path = (
                len(changed_ids) >= 2
                and degs[0] == 1
                and degs[1] == 1
                and all(d == 2 for d in degs[2:])
            )
            if is_path:
                if n_so == n_usp + 1 and n_so >= 2:
                    n_d = n_so + 1
                    return "a3" if n_d == 3 else f"d{n_d}"
                if n_so == n_usp and n_so >= 1:
                    n_b = n_so + 1
                    return "c2" if n_b == 2 else f"b{n_b}"
                if n_usp == n_so + 1 and n_usp >= 2:
                    return f"c{n_usp}"
        else:
            # Disconnected balanced SO chains bridged by unsubtracted USp(b > 0)
            comps = [list(c) for c in nx.connected_components(sub_g)]
            comp_sizes = sorted(len(c) for c in comps)
            if comp_sizes == [1, 1] and all(a == "SO" for a in algs):
                return "a2"
            if comp_sizes == [1, 3]:
                return "a4"
            if comp_sizes == [1, 1, 3]:
                return "a5"
            if comp_sizes == [1, 3, 3]:
                return "a7"

    if delta_cb == 1:
        return "A1"
    return f"d{delta_cb}" if delta_cb >= 4 else f"a{delta_cb}"


def _matches_unframed_os_table2_rule3a(
    quiver: Quiver,
    gauge_ids: list[int],
    diff: Sequence[int],
    parent_balances: dict[int, Fraction],
    child_balances: dict[int, Fraction],
) -> bool:
    """Enforce `2412.15202` Rules 3a and 3b on unframed OS decay vectors.

    Args:
        quiver (Quiver): Unframed connected OS parent quiver.
        gauge_ids (list[int]): Ordered gauge node IDs `0..n-1`.
        diff (Sequence[int]): Subtracted defining sizes `N_parent - N_child`.
        parent_balances (dict[int, Fraction]): Parent effective balances.
        child_balances (dict[int, Fraction]): Child effective balances.

    Returns:
        bool: `True` if `diff` is an admissible Rule 3a or Rule 3b OS decay.
    """
    changed_pos = [i for i, d in enumerate(diff) if d > 0]
    if not changed_pos:
        return False

    has_parent_bad = any(b == -1 for b in parent_balances.values())
    if has_parent_bad:
        # Rule 3b: nodes with b == -1 lower rank by 1 (`diff == 2`)
        return all(
            parent_balances[gauge_ids[i]] == -1 and diff[i] == 2
            for i in changed_pos
        )

    # Single overbalanced node (b > 0) lowering rank by 1 (`diff == 2`)
    if len(changed_pos) == 1 and diff[changed_pos[0]] == 2:
        b0 = parent_balances[gauge_ids[changed_pos[0]]]
        if b0 > 0:
            return True

    # Balanced subset decay (Rule 3a): all changed nodes must be balanced
    # (`b == 0`), and a balanced decay cannot create new `b == -1` bad nodes.
    if any(parent_balances[gauge_ids[i]] != 0 for i in changed_pos):
        return False
    if any(b < 0 for b in child_balances.values()):
        return False

    changed_ids = [gauge_ids[i] for i in changed_pos]
    diffs_only = [diff[i] for i in changed_pos]

    if len(changed_pos) == 1 and diffs_only[0] == 2:
        # Single balanced node decay is admissible iff it is an isolated
        # balanced component (no balanced neighbors in the parent quiver).
        gid0 = changed_ids[0]
        return not any(
            nb != gid0 and parent_balances.get(nb) == 0
            for nb in quiver.graph.neighbors(gid0)
        )

    if len(changed_pos) == 11 and sorted(diffs_only) == [
        2,
        2,
        2,
        2,
        2,
        2,
        4,
        4,
        4,
        4,
        6,
    ]:
        return True
    if len(changed_pos) == 14 and sorted(diffs_only) == [
        2,
        2,
        2,
        2,
        2,
        4,
        4,
        4,
        4,
        4,
        6,
        6,
        6,
        8,
    ]:
        return True

    if not all(d == 2 for d in diffs_only):
        return False

    sub_g = quiver.graph.subgraph(changed_ids)
    algs = [quiver.graph.nodes[gid]["data"].algebra for gid in changed_ids]
    if nx.is_connected(sub_g):
        degs = sorted(d for _, d in sub_g.degree())
        is_path = degs[0] == 1 and degs[1] == 1 and all(
            d == 2 for d in degs[2:]
        )
        if not is_path:
            return False
        n_so = sum(1 for a in algs if a == "SO")
        n_usp = sum(1 for a in algs if a == "USp")
        # Table 2: d_{n >= 3} (n_so == n_usp + 1 >= 2) or b_{n >= 3}
        # (n_so == n_usp >= 2)
        return (n_so == n_usp + 1 and n_so >= 2) or (
            n_so == n_usp and n_so >= 2
        )

    comps = [list(c) for c in nx.connected_components(sub_g)]
    comp_sizes = sorted(len(c) for c in comps)
    if comp_sizes not in ([1, 1], [1, 3], [1, 1, 3], [1, 3, 3]):
        return False
    # Each component of size 1 must be SO(2); size 3 must be SO-USp-SO; and
    # components must share an overbalanced USp bridging node in `quiver`.
    for comp_nodes in comps:
        c_algs = [quiver.graph.nodes[u]["data"].algebra for u in comp_nodes]
        if len(comp_nodes) == 1 and c_algs != ["SO"]:
            return False
        if len(comp_nodes) == 3 and sorted(c_algs) != ["SO", "SO", "USp"]:
            return False
    bridge_usp = [
        gid
        for gid in gauge_ids
        if gid not in changed_ids
        and quiver.graph.nodes[gid]["data"].algebra == "USp"
        and parent_balances[gid] > 0
        and sum(
            1
            for comp_nodes in comps
            if any(quiver.graph.has_edge(gid, u) for u in comp_nodes)
        )
        >= 2
    ]
    return bool(bridge_usp)


def _enumerate_os_decays(
    comp: Quiver,
    gauge_ids: list[int],
    n_parent: tuple[int, ...],
    parent_balances: dict[int, Fraction],
) -> list[tuple[tuple[int, ...], Quiver, dict[int, Fraction]]]:
    """Enumerate minimal admissible Rule 2/3a/3b OS decays of `comp`.

    Args:
        comp (Quiver): Connected OS component.
        gauge_ids (list[int]): Ordered gauge node IDs `0..n-1`.
        n_parent (tuple[int, ...]): Parent defining `N` tuple.
        parent_balances (dict[int, Fraction]): Parent effective balances.

    Returns:
        list[tuple[tuple[int, ...], Quiver, dict[int, Fraction]]]: Admissible
        cover-reduced `(n_child, child_quiver, child_balances)` triples.
    """
    n_g = len(gauge_ids)
    has_flavors = bool(comp.flavor_nodes)
    parent_cb = int(comp.dim_cb)

    # Layered parity-preserving generation `n_child[i] == n_parent[i] - 2*s_i`
    # with fast upper-bound pruning on standard OS balances
    algs = [comp.graph.nodes[gid]["data"].algebra for gid in gauge_ids]
    adj_sets: list[set[int]] = [set() for _ in range(n_g)]
    id_to_pos = {gid: p for p, gid in enumerate(gauge_ids)}
    a_half = np.zeros((n_g, n_g), dtype=np.int64)
    flav_half = np.zeros(n_g, dtype=np.int64)

    for u, v, data in comp.graph.edges(data=True):
        if u == v:
            continue
        und = comp.graph.nodes[u]["data"]
        vnd = comp.graph.nodes[v]["data"]
        chans = _unpack_edge_channels(
            data.get("weight", 1),
            u,
            v,
            und.is_flavor,
            vnd.is_flavor,
        )
        if not und.is_flavor and not vnd.is_flavor:
            pu, pv = id_to_pos[u], id_to_pos[v]
            adj_sets[pu].add(pv)
            adj_sets[pv].add(pu)
            for m, qu, qv in chans:
                if m > 0:
                    a_half[pu, pv] += int(m) * abs(int(qu))
                    a_half[pv, pu] += int(m) * abs(int(qv))
        elif und.is_flavor != vnd.is_flavor:
            g_id, f_id = (v, u) if und.is_flavor else (u, v)
            f_nd = comp.graph.nodes[f_id]["data"]
            pg = id_to_pos[g_id]
            for m, qg, _ in _unpack_edge_channels(
                data.get("weight", 1),
                g_id,
                f_id,
                False,
                True,
            ):
                if m > 0:
                    eff_fn = (
                        f_nd.N
                        if f_nd.algebra in ("SO", "USp")
                        else 2 * f_nd.N
                    )
                    flav_half[pg] += int(m) * abs(int(qg)) * int(eff_fn)

    # Order nodes by BFS from highest-degree node
    order: list[int] = []
    seen: set[int] = set()
    for seed in sorted(
        range(n_g),
        key=lambda i: (len(adj_sets[i]), n_parent[i]),
        reverse=True,
    ):
        if seed in seen:
            continue
        dq: deque[int] = deque([seed])
        seen.add(seed)
        while dq:
            u = dq.popleft()
            order.append(u)
            for nb in sorted(adj_sets[u], reverse=True):
                if nb not in seen:
                    seen.add(nb)
                    dq.append(nb)
    inv_order = [0] * n_g
    for step, orig_i in enumerate(order):
        inv_order[orig_i] = step

    n_ord = np.asarray([n_parent[i] for i in order], dtype=np.int64)
    a_ord = a_half[np.ix_(order, order)]
    f_ord = flav_half[order]
    shift_ord = np.asarray(
        [2 if algs[order[s]] == "SO" else -2 for s in range(n_g)],
        dtype=np.int64,
    )

    partial = np.zeros((1, 0), dtype=np.int64)
    for step in range(n_g):
        n_max_s = int(n_ord[step])
        alg_s = algs[order[step]]
        min_pos = 1 if alg_s == "SO" else 0
        choices_l = [0] + [
            v for v in range(n_max_s % 2, n_max_s + 1, 2) if v > min_pos
        ]
        choices = np.asarray(sorted(set(choices_l)), dtype=np.int64)
        m_prev = partial.shape[0]
        c_len = choices.shape[0]
        expanded = np.empty((m_prev * c_len, step + 1), dtype=np.int64)
        if step > 0:
            expanded[:, :step] = np.repeat(partial, c_len, axis=0)
        expanded[:, step] = np.tile(choices, m_prev)

        # Sound upper bound on 2 * b_i = n_half - 2 * N_i +/- 2 >= -2
        rem_max = (
            a_ord[: step + 1, step + 1 :] @ n_ord[step + 1 :]
            if step + 1 < n_g
            else np.zeros(step + 1, dtype=np.int64)
        )
        # Allow +1 slack in 2*b for SO(6) 5/4 tail boost (+1/2 in 2*b per tail)
        so6_boost = np.asarray(
            [
                len(adj_sets[order[idx_s]])
                if algs[order[idx_s]] == "SO"
                else 0
                for idx_s in range(step + 1)
            ],
            dtype=np.int64,
        )
        two_b_ub = (
            expanded @ a_ord[: step + 1, : step + 1].T
            + f_ord[None, : step + 1]
            + rem_max[None, :]
            + so6_boost[None, :]
            - 2 * expanded
            + shift_ord[None, : step + 1]
        )
        ok_mask = np.all((expanded == 0) | (two_b_ub >= -2), axis=1)
        partial = expanded[ok_mask]
        if partial.shape[0] == 0:
            break

    full = (
        partial[:, inv_order]
        if partial.shape[0] > 0
        else np.zeros((0, n_g), dtype=np.int64)
    )

    valid_decays: list[tuple[tuple[int, ...], Quiver, dict[int, Fraction]]] = []
    for row in full:
        n_tup = tuple(int(x) for x in row)
        if n_tup == n_parent:
            continue
        if all(x == 0 for x in n_tup):
            continue
        child_q = _induced_subquiver_from_ranks(comp, gauge_ids, n_tup)
        if child_q.n == 0 or int(child_q.dim_cb) >= parent_cb:
            continue
        c_bals, ok_c = _os_effective_balances(child_q, allow_b_minus_1=True)
        if not ok_c:
            continue
        diff = [n_parent[i] - n_tup[i] for i in range(n_g)]
        if not has_flavors and not _matches_unframed_os_table2_rule3a(
            comp,
            gauge_ids,
            diff,
            parent_balances,
            c_bals,
        ):
            continue
        valid_decays.append((n_tup, child_q, c_bals))

    # Keep maximal decay rank vectors (transitive cover filter among decays;
    # note when unframed, verify that any dominating intermediate decay `nj` can
    # itself legitimately decay to `ni` under Rule 3a/3b!).
    maximal_decays: list[
        tuple[tuple[int, ...], Quiver, dict[int, Fraction]]
    ] = []
    for idx_i, (ni, qi, bi) in enumerate(valid_decays):
        dominated = False
        for idx_j, (nj, qj, bj) in enumerate(valid_decays):
            if idx_i == idx_j or ni == nj:
                continue
            if all(ni[d] <= nj[d] for d in range(n_g)):
                if has_flavors:
                    dominated = True
                    break
                # Check if qj can reach qi by checking Rule 3a/3b on qj -> qi
                qj_gids = [
                    u
                    for u in sorted(qj.graph.nodes())
                    if not qj.graph.nodes[u]["data"].is_flavor
                ]
                surv_j = [d for d in range(n_g) if nj[d] > 0]
                diff_ji = [nj[d] - ni[d] for d in surv_j]
                if _matches_unframed_os_table2_rule3a(
                    qj,
                    qj_gids,
                    diff_ji,
                    bj,
                    bi,
                ):
                    dominated = True
                    break
        if not dominated:
            maximal_decays.append((ni, qi, bi))

    return maximal_decays


def _enumerate_os_fissions_and_unitarizations(
    comp: Quiver,
    gauge_ids: list[int],
    n_parent: tuple[int, ...],
) -> tuple[
    list[tuple[Quiver, Quiver, str, int]],
    list[tuple[Quiver, str, int]],
]:
    """Enumerate Rules 4a (fission) and 4b (unitarization) on OS `comp`.

    Args:
        comp (Quiver): Unframed connected OS component.
        gauge_ids (list[int]): Ordered gauge node IDs `0..n-1`.
        n_parent (tuple[int, ...]): Parent defining `N` tuple.

    Returns:
        tuple[list[tuple[Quiver, Quiver, str, int]],
        list[tuple[Quiver, str, int]]]: Pair `(fissions, unitarizations)` where
        each fission is `(os_quiver, u_quiver, slice_lbl, delta_cb)` and each
        unitarization is `(u_quiver, slice_lbl, delta_cb)`.
    """
    if comp.flavor_nodes:
        return [], []
    n_g = len(gauge_ids)
    parent_cb = int(comp.dim_cb)
    algs = [comp.graph.nodes[gid]["data"].algebra for gid in gauge_ids]
    ranks_parent = [comp.graph.nodes[gid]["data"].rank for gid in gauge_ids]
    id_to_pos = {gid: p for p, gid in enumerate(gauge_ids)}

    # 1. Rule 4b: Unitarization -- build Q_max_U with U(r_i) on the same graph
    u_nodes = [
        QuiverNode(rank=r_i, algebra="U", is_flavor=False, N=r_i)
        for r_i in ranks_parent
    ]
    u_edges: list[tuple[int, int, Any]] = []
    for u, v, data in comp.graph.edges(data=True):
        if u in id_to_pos and v in id_to_pos:
            pu, pv = id_to_pos[u], id_to_pos[v]
            lo, hi = (pu, pv) if pu <= pv else (pv, pu)
            u_edges.append((lo, hi, data.get("weight", 1)))
    q_max_u = Quiver(u_nodes, u_edges, graph_type="U")
    u_gids = list(range(n_g))
    k_u_parent = tuple(ranks_parent)
    v0_u, subq_u_cache, _, _, _ = _enumerate_unitary_v0(
        q_max_u,
        u_gids,
        k_u_parent,
    )
    max_v0_u: list[tuple[int, ...]] = []
    for idx_i, vi in enumerate(v0_u):
        if any(
            idx_i != idx_j
            and all(vi[d] <= vj[d] for d in range(n_g))
            and vi != vj
            for idx_j, vj in enumerate(v0_u)
        ):
            continue
        max_v0_u.append(vi)

    unitarizations: list[tuple[Quiver, str, int]] = []
    for vu in max_v0_u:
        qu = subq_u_cache[vu]
        q_u_cb = int(qu.dim_cb)
        d_cb = parent_cb - q_u_cb
        if d_cb >= 1:
            if d_cb == 1:
                s_lbl = "A1"
            elif d_cb == 5:
                s_lbl = "2d4" if q_u_cb == 5 and parent_cb == 10 else "d4"
            else:
                s_lbl = f"d{d_cb}"
            unitarizations.append((qu, s_lbl, d_cb))

    # 2. Rule 4a: Standard Levi fissions `G(2N) -> G(2N - 2K) x U(K)`
    # Any valid unitary fragment K <= ranks_parent must belong to v0_u!
    fissions: list[tuple[Quiver, Quiver, str, int]] = []
    seen_fiss: list[Quiver] = []

    for ku in v0_u:
        n_os_rem = tuple(n_parent[i] - 2 * ku[i] for i in range(n_g))
        if all(
            x <= (1 if algs[i] == "SO" else 0)
            for i, x in enumerate(n_os_rem)
        ):
            continue
        q_os = _induced_subquiver_from_ranks(comp, gauge_ids, n_os_rem)
        if q_os.n == 0 or q_os.ncc != 1:
            continue
        _, ok_os = _os_effective_balances(q_os, allow_b_minus_1=False)
        if not ok_os:
            continue
        qu = subq_u_cache[ku]
        d_cb = parent_cb - (int(q_os.dim_cb) + int(qu.dim_cb))
        if d_cb <= 0:
            continue
        packed = pack_disjoint_quivers([q_os, qu])
        if any(
            packed.is_isomorphic(prev, include_rebalancing=False)
            for prev in seen_fiss
        ):
            continue
        seen_fiss.append(packed)
        g_os = 0
        for nd in q_os.nodes:
            g_os = math.gcd(g_os, nd.rank)
        g_u = 0
        for nd in qu.nodes:
            g_u = math.gcd(g_u, nd.rank)
        if d_cb == 1 and g_os == g_u:
            s_lbl = "A1"
        elif d_cb == 1:
            s_lbl = "m"
        else:
            s_lbl = f"d{d_cb}"
        fissions.append((q_os, qu, s_lbl, d_cb))

    # 3. Rule 4a special recombination on SO(6) nodes:
    # `so(6) -> so(4) + u(1) ~= usp(2)_OS + u(2)_U` (`2412.15202` Eq. at l. 326)
    for pos_c, gid_c in enumerate(gauge_ids):
        if algs[pos_c] != "SO" or n_parent[pos_c] != 6:
            continue
        # Check star-like SO(6) attached to USp(2) and USp(2)-SO(2) legs
        nbs_c = [
            nb for nb in comp.graph.neighbors(gid_c) if nb != gid_c
        ]
        tails_2: list[tuple[int, int]] = []
        leaves_1: list[int] = []
        other_ok = True
        for nb in nbs_c:
            nb_nd = comp.graph.nodes[nb]["data"]
            if nb_nd.algebra != "USp" or nb_nd.N != 2:
                other_ok = False
                break
            nb_nbs = [
                x for x in comp.graph.neighbors(nb) if x not in (nb, gid_c)
            ]
            if not nb_nbs:
                leaves_1.append(nb)
            elif len(nb_nbs) == 1:
                leaf_so = nb_nbs[0]
                l_nd = comp.graph.nodes[leaf_so]["data"]
                l_deg = len(
                    [
                        x
                        for x in comp.graph.neighbors(leaf_so)
                        if x != leaf_so
                    ]
                )
                if l_nd.algebra == "SO" and l_nd.N == 2 and l_deg == 1:
                    tails_2.append((nb, leaf_so))
                else:
                    other_ok = False
                    break
            else:
                other_ok = False
                break
        if not other_ok or (1 + len(tails_2) * 2 + len(leaves_1)) != n_g:
            continue

        # Each USp(2)-SO(2) tail contributes 1 SO(2) leg to USp(2)_OS and
        # 1 U(1) leg to U(2)_U; out of L stand-alone USp(2) leaves, `s_os`
        # become SO(2) legs on USp(2)_OS and `L - s_os` become U(1) legs on
        # U(2)_U, requiring >= 4 legs on each star for goodness!
        t_cnt = len(tails_2)
        l_cnt = len(leaves_1)
        s_needed = max(0, 4 - t_cnt)
        s_choices = [s_needed] if s_needed <= l_cnt else []
        for s_os in s_choices:
            n_legs_os = t_cnt + s_os
            n_legs_u = t_cnt + (l_cnt - s_os)
            if n_legs_os < 4 or n_legs_u < 4:
                continue
            os_nodes = [QuiverNode(rank=1, algebra="USp", N=2)] + [
                QuiverNode(rank=1, algebra="SO", N=2)
                for _ in range(n_legs_os)
            ]
            os_edges = [(0, idx_l + 1, 1) for idx_l in range(n_legs_os)]
            q_os_rec = Quiver(os_nodes, os_edges, graph_type="OS")

            u_rec_nodes = [QuiverNode(rank=2, algebra="U", N=2)] + [
                QuiverNode(rank=1, algebra="U", N=1)
                for _ in range(n_legs_u)
            ]
            u_rec_edges = [(0, idx_l + 1, 1) for idx_l in range(n_legs_u)]
            q_u_rec = Quiver(u_rec_nodes, u_rec_edges, graph_type="U")

            d_cb = parent_cb - (int(q_os_rec.dim_cb) + int(q_u_rec.dim_cb))
            if d_cb <= 0:
                continue
            packed = pack_disjoint_quivers([q_os_rec, q_u_rec])
            if any(
                packed.is_isomorphic(prev, include_rebalancing=False)
                for prev in seen_fiss
            ):
                continue
            seen_fiss.append(packed)
            s_lbl = "A1" if n_legs_os == n_legs_u else "m"
            fissions.append((q_os_rec, q_u_rec, s_lbl, d_cb))

    return fissions, unitarizations


def _os_quiver_can_reach(src: Quiver, dst: Quiver) -> bool:
    """Test whether `src` (`dim_cb > dst`) has a 1-step transition to `dst`.

    Used for transitive cover pruning among candidate single-step children of
    an orthosymplectic quiver.

    Args:
        src (Quiver): Higher-dimensional candidate intermediate quiver.
        dst (Quiver): Lower-dimensional candidate target quiver.

    Returns:
        bool: `True` if `dst` is isomorphic to a child of `src` (or its dual
        star presentation).
    """
    if int(src.dim_cb) <= int(dst.dim_cb):
        return False
    sub_engine = DecayAndFission(
        src,
        allow_ugly=True,
        collapse_equivalences=False,
        warn=False,
    )
    for tr in sub_engine.available_transitions():
        res = tr.apply()
        if res.is_isomorphic(dst, include_rebalancing=False):
            return True
    return False


def _single_os_component_transitions(
    comp: Quiver,
    *,
    mu: int = 1,
    collapse_equivalences: bool = True,
) -> list[tuple[str, str, tuple[Quiver, ...], int]]:
    """Compute elementary decays and fissions of one connected OS component.

    Args:
        comp (Quiver): Connected orthosymplectic quiver component.
        mu (int, optional): Component multiplicity in parent multiset.
            Defaults to `1`.
        collapse_equivalences (bool, optional): Whether to collapse dual quiver
            presentations of identical symplectic leaves. Defaults to `True`.

    Returns:
        list[tuple[str, str, tuple[Quiver, ...], int]]: Tuples
        `(kind, slice_label, child_quivers, delta_cb)`.
    """
    parent_cb = int(comp.dim_cb)
    if comp.n == 0 or parent_cb <= 0:
        return []
    parent_bals, ok_p = _os_effective_balances(comp, allow_b_minus_1=True)
    if not ok_p:
        return []

    gauge_ids = [
        idx
        for idx in sorted(comp.graph.nodes())
        if not comp.graph.nodes[idx]["data"].is_flavor
    ]
    n_parent = tuple(comp.graph.nodes[idx]["data"].N for idx in gauge_ids)

    decays_raw = _enumerate_os_decays(
        comp,
        gauge_ids,
        n_parent,
        parent_bals,
    )
    fissions_raw, unit_raw = _enumerate_os_fissions_and_unitarizations(
        comp,
        gauge_ids,
        n_parent,
    )

    raw_items: list[tuple[str, str, tuple[Quiver, ...], int, Quiver]] = []
    for n_child, q_child, c_bals in decays_raw:
        d_cb = parent_cb - int(q_child.dim_cb)
        s_lbl = _identify_os_table2_balanced_slice(
            comp,
            gauge_ids,
            n_parent,
            n_child,
            parent_bals,
            c_bals,
            d_cb,
        )
        raw_items.append(("decay", s_lbl, (q_child,), d_cb, q_child))

    for q_os, q_u, s_lbl, d_cb in fissions_raw:
        packed = pack_disjoint_quivers([q_os, q_u])
        raw_items.append(("fission", s_lbl, (q_os, q_u), d_cb, packed))

    for q_u, s_lbl, d_cb in unit_raw:
        raw_items.append(("decay", s_lbl, (q_u,), d_cb, q_u))

    if not raw_items:
        # Stable OS slice (e.g. d4 star USp(2) w/ 4 SO(2), framed A_k / D_k)
        s_term = _identify_os_terminal_slice(comp, parent_cb)
        return [
            (
                "decay",
                _apply_slice_multiplicity(s_term, mu),
                (Quiver([], []),),
                parent_cb,
            )
        ]

    # Deduplicate isomorphic targets and prune transitively dominated targets
    deduped: list[tuple[str, str, tuple[Quiver, ...], int, Quiver]] = []
    for item in raw_items:
        if any(
            item[0] == prev[0]
            and item[4].is_isomorphic(prev[4], include_rebalancing=False)
            for prev in deduped
        ):
            continue
        deduped.append(item)

    covers: list[tuple[str, str, tuple[Quiver, ...], int, Quiver]] = []
    for idx_i, item_i in enumerate(deduped):
        qi = item_i[4]
        dim_i = int(qi.dim_cb)
        dominated = any(
            idx_i != idx_j
            and int(item_j[4].dim_cb) > dim_i
            and _os_quiver_can_reach(item_j[4], qi)
            for idx_j, item_j in enumerate(deduped)
        )
        if not dominated:
            covers.append(item_i)

    if collapse_equivalences and len(covers) > 1:
        covers = _collapse_single_step_os_equivalences(covers)

    out: list[tuple[str, str, tuple[Quiver, ...], int]] = [
        (
            kind_c,
            _apply_slice_multiplicity(s_lbl, mu),
            children_c,
            d_cb,
        )
        for kind_c, s_lbl, children_c, d_cb, _ in covers
    ]
    out.sort(
        key=lambda item: (
            0 if item[0] == "decay" else 1,
            item[3],
            sort_algebra_labels([item[1]])[0],
        )
    )
    return out


def _identify_os_terminal_slice(comp: Quiver, dim_val: int) -> str:
    """Identify the elementary slice of a stable terminal OS quiver.

    Args:
        comp (Quiver): Connected stable orthosymplectic quiver.
        dim_val (int): Quaternionic Coulomb-branch dimension `>= 1`.

    Returns:
        str: Canonical elementary slice label.
    """
    direct = identify_elementary_slice(comp)
    if direct is not None:
        return _map_affine_label_to_slice(direct)
    gauge_nodes = [nd for nd in comp.nodes if not nd.is_flavor]
    flavor_nodes = [nd for nd in comp.nodes if nd.is_flavor]
    if len(gauge_nodes) == 1 and len(flavor_nodes) == 1:
        g_nd = gauge_nodes[0]
        f_nd = flavor_nodes[0]
        if g_nd.algebra == "USp" and g_nd.N == 2 and f_nd.algebra == "SO":
            nf = f_nd.N // 2
            if nf <= 2:
                return "2A1"
            if nf == 3:
                return "A3"
            return f"D{nf}"
        if g_nd.algebra == "SO" and g_nd.N == 2 and f_nd.algebra == "USp":
            m_u = f_nd.N // 2
            return f"A{max(1, m_u - 1)}"
    if dim_val == 5:
        return "d4"
    if dim_val == 1:
        return "A1"
    return f"d{dim_val}"


def _quiver_presentation_priority(quiver: Quiver) -> tuple[int, int, int]:
    """Score a quiver presentation so good/unitary forms win during collapsing.

    Args:
        quiver (Quiver): Candidate quiver presentation.

    Returns:
        tuple[int, int, int]: Priority tuple `(no_bad_nodes, unitary_count,
        component_count)` where larger is preferred.
    """
    bals, ok = _os_effective_balances(quiver, allow_b_minus_1=False)
    _ = bals
    u_cnt = sum(
        1 for nd in quiver.nodes if not nd.is_flavor and nd.algebra == "U"
    )
    return (1 if ok else 0, u_cnt, quiver.ncc)


def _are_os_presentations_equivalent(q1: Quiver, q2: Quiver) -> bool:
    """Check whether two same-dimension OS/mixed quivers encode the same leaf.

    Uses structural `USp(2)`-star / `U(2)`-star duality, identical child Hasse
    signatures, or matching low-order Coulomb Hilbert series when both quivers
    have non-negative balances and `dim_cb <= 12`.

    Args:
        q1 (Quiver): First quiver presentation.
        q2 (Quiver): Second quiver presentation.

    Returns:
        bool: `True` if `q1` and `q2` engineer the same Coulomb-branch leaf.
    """
    d1 = int(q1.dim_cb)
    if d1 != int(q2.dim_cb):
        return False
    if q1.is_isomorphic(q2, include_rebalancing=False):
        return True

    # Compare 1-step children `(dim_cb, slice)` multisets
    e1 = DecayAndFission(
        q1,
        allow_ugly=True,
        collapse_equivalences=False,
        warn=False,
    ).available_transitions()
    e2 = DecayAndFission(
        q2,
        allow_ugly=True,
        collapse_equivalences=False,
        warn=False,
    ).available_transitions()
    sig1 = sorted(
        (int(t.apply().dim_cb), _normalize_slice_query(t.slice)) for t in e1
    )
    sig2 = sorted(
        (int(t.apply().dim_cb), _normalize_slice_query(t.slice)) for t in e2
    )
    # Deduplicate same-(dim, slice) children generated by redundant paths
    set1 = sorted(set(sig1))
    set2 = sorted(set(sig2))
    if set1 != set2:
        return False

    _, ok1 = _os_effective_balances(q1, allow_b_minus_1=False)
    _, ok2 = _os_effective_balances(q2, allow_b_minus_1=False)
    if not ok1 or not ok2:
        # One presentation has a b == -1 node and identical child stratification
        # (`2412.15202` Section 2, Pair 1 in Figure 1a -> 1b).
        return bool(set1)

    if d1 <= 12:
        hs1 = _safe_coulomb_hs_signature(q1, order=1)
        hs2 = _safe_coulomb_hs_signature(q2, order=1)
        if hs1 is not None and hs2 is not None:
            return hs1 == hs2
    return False


def _safe_coulomb_hs_signature(
    quiver: Quiver,
    *,
    order: int = 1,
) -> str | None:
    """Evaluate a stringified low-order unrefined Coulomb HS invariant safely.

    Args:
        quiver (Quiver): Good unitary or orthosymplectic quiver.
        order (int, optional): Perturbative series truncation order. Defaults
            to `1`.

    Returns:
        str | None: Expanded series expression string, or `None` if evaluation
        is unsupported for `quiver`.
    """
    try:
        expr = quiver.coulomb_hs(order=order)
    except (ValueError, TypeError, RuntimeError, NotImplementedError):
        # Unsupported global form or non-convergent lattice falls back cleanly
        return None
    return str(expr)


def _collapse_single_step_os_equivalences(
    covers: list[tuple[str, str, tuple[Quiver, ...], int, Quiver]],
) -> list[tuple[str, str, tuple[Quiver, ...], int, Quiver]]:
    """Collapse equivalent OS presentations among single-step transitions.

    Args:
        covers (list[tuple[str, str, tuple[Quiver, ...], int, Quiver]]):
            Cover-reduced single-step transitions.

    Returns:
        list[tuple[str, str, tuple[Quiver, ...], int, Quiver]]: Collapsed list
        retaining the highest-priority quiver presentation per equivalence
        class.
    """
    groups: list[list[tuple[str, str, tuple[Quiver, ...], int, Quiver]]] = []
    for item in covers:
        placed = False
        for grp in groups:
            rep = grp[0]
            if (
                item[3] == rep[3]
                and _normalize_slice_query(item[1])
                == _normalize_slice_query(rep[1])
                and _are_os_presentations_equivalent(item[4], rep[4])
            ):
                grp.append(item)
                placed = True
                break
        if not placed:
            groups.append([item])

    collapsed: list[tuple[str, str, tuple[Quiver, ...], int, Quiver]] = []
    for grp in groups:
        best = max(grp, key=lambda x: _quiver_presentation_priority(x[4]))
        collapsed.append(best)
    return collapsed


def _transitive_reduce_hasse_dag(hd: HasseDiagram) -> None:
    """Remove shortcut edges `(u, w)` when a path `u ->+ v ->+ w` exists.

    Args:
        hd (HasseDiagram): Populated HasseDiagram whose `graph` is a DAG.
    """
    if not nx.is_directed_acyclic_graph(hd.graph):
        return
    reduced = nx.transitive_reduction(hd.graph)
    to_remove = [
        (u, v)
        for u, v in hd.graph.edges()
        if not reduced.has_edge(u, v)
    ]
    for u, v in to_remove:
        hd.graph.remove_edge(u, v)


def _collapse_os_hasse_equivalences(hd: HasseDiagram) -> None:
    """Collapse dual OS presentations bottom-up across a built `HasseDiagram`.

    Implements `2412.15202` Section 2.3: vertices at identical `dim_cb` that
    have identical collapsed child transitions `(child_id, slice)` and either
    identical parent transitions or matching `coulomb_hs(order=1)` invariants
    are merged into the highest-priority good/unitary representative.

    Args:
        hd (HasseDiagram): Built `HasseDiagram` modified in place.
    """
    changed = True
    while changed:
        changed = False
        _transitive_reduce_hasse_dag(hd)
        nodes_by_dim: dict[int, list[int]] = {}
        for nid in list(hd.graph.nodes()):
            if nid == 0:
                continue
            d_val = int(hd.theory_store[nid].dim_cb)
            nodes_by_dim.setdefault(d_val, []).append(nid)

        for d_val in sorted(nodes_by_dim.keys()):
            nids = [n for n in nodes_by_dim[d_val] if n in hd.graph]
            if len(nids) < 2:
                continue
            merged_pair: tuple[int, int] | None = None
            for idx_a in range(len(nids)):
                for idx_b in range(idx_a + 1, len(nids)):
                    ua, ub = nids[idx_a], nids[idx_b]
                    out_a = sorted(
                        (
                            w,
                            tuple(
                                sorted(
                                    _normalize_slice_query(s)
                                    for s in hd.graph.edges[ua, w].get(
                                        "types",
                                        [],
                                    )
                                )
                            ),
                        )
                        for w in hd.graph.successors(ua)
                    )
                    out_b = sorted(
                        (
                            w,
                            tuple(
                                sorted(
                                    _normalize_slice_query(s)
                                    for s in hd.graph.edges[ub, w].get(
                                        "types",
                                        [],
                                    )
                                )
                            ),
                        )
                        for w in hd.graph.successors(ub)
                    )
                    if not out_a or out_a != out_b:
                        continue
                    in_a = sorted(
                        (
                            p,
                            tuple(
                                sorted(
                                    _normalize_slice_query(s)
                                    for s in hd.graph.edges[p, ua].get(
                                        "types",
                                        [],
                                    )
                                )
                            ),
                        )
                        for p in hd.graph.predecessors(ua)
                    )
                    in_b = sorted(
                        (
                            p,
                            tuple(
                                sorted(
                                    _normalize_slice_query(s)
                                    for s in hd.graph.edges[p, ub].get(
                                        "types",
                                        [],
                                    )
                                )
                            ),
                        )
                        for p in hd.graph.predecessors(ub)
                    )
                    qa = hd.theory_store[ua]
                    qb = hd.theory_store[ub]
                    same_parents = bool(in_a) and in_a == in_b
                    same_leaf = same_parents
                    if not same_leaf and d_val <= 12:
                        _, ok_a = _os_effective_balances(
                            qa,
                            allow_b_minus_1=False,
                        )
                        _, ok_b = _os_effective_balances(
                            qb,
                            allow_b_minus_1=False,
                        )
                        if ok_a and ok_b:
                            hsa = _safe_coulomb_hs_signature(qa, order=1)
                            hsb = _safe_coulomb_hs_signature(qb, order=1)
                            same_leaf = (
                                hsa is not None
                                and hsb is not None
                                and hsa == hsb
                            )
                    if same_leaf:
                        if _quiver_presentation_priority(
                            qa
                        ) >= _quiver_presentation_priority(qb):
                            merged_pair = (ua, ub)
                        else:
                            merged_pair = (ub, ua)
                        break
                if merged_pair is not None:
                    break

            if merged_pair is not None:
                keep_id, drop_id = merged_pair
                for pred in list(hd.graph.predecessors(drop_id)):
                    edata = dict(hd.graph.edges[pred, drop_id])
                    if pred != keep_id:
                        if hd.graph.has_edge(pred, keep_id):
                            cur_e = hd.graph.edges[pred, keep_id]
                            cur_t = cur_e.get("types", [])
                            add_t = edata.get("types", [])
                            same_s = (
                                len(cur_t) == 1
                                and len(add_t) == 1
                                and _normalize_slice_query(cur_t[0])
                                == _normalize_slice_query(add_t[0])
                            )
                            if same_s:
                                if hd.theory_store[pred].ncc >= 2:
                                    doubled = _apply_slice_multiplicity(
                                        cur_t[0],
                                        2,
                                    )
                                    cur_e["types"] = [doubled]
                                    if "kp_types" in cur_e:
                                        cur_e["kp_types"] = [doubled]
                                    if "decay_types" in cur_e:
                                        cur_e["decay_types"] = [doubled]
                                continue
                        _merge_hasse_edge(hd, pred, keep_id, edata)
                for succ in list(hd.graph.successors(drop_id)):
                    edata = dict(hd.graph.edges[drop_id, succ])
                    if succ != keep_id:
                        if hd.graph.has_edge(keep_id, succ):
                            cur_s = hd.graph.edges[keep_id, succ].get(
                                "types",
                                [],
                            )
                            add_s = edata.get("types", [])
                            if (
                                len(cur_s) == 1
                                and len(add_s) == 1
                                and _normalize_slice_query(cur_s[0])
                                == _normalize_slice_query(add_s[0])
                            ):
                                continue
                        _merge_hasse_edge(hd, keep_id, succ, edata)
                hd.graph.remove_node(drop_id)
                q_drop = hd.theory_store.pop(drop_id, None)
                if q_drop is not None:
                    for h_list in hd.hash_map.values():
                        if drop_id in h_list:
                            h_list.remove(drop_id)
                changed = True
                break

    _transitive_reduce_hasse_dag(hd)

    # Relabel surviving node IDs contiguously 0..K-1 preserving root 0
    surviving = sorted(hd.graph.nodes())
    if surviving != list(range(len(surviving))):
        relabel_map = {old_i: new_i for new_i, old_i in enumerate(surviving)}
        hd.graph = nx.relabel_nodes(hd.graph, relabel_map, copy=True)
        old_store = dict(hd.theory_store)
        hd.theory_store.clear()
        hd.hash_map.clear()
        for old_i, new_i in relabel_map.items():
            q_obj = old_store[old_i]
            hd.theory_store[new_i] = q_obj
            q_h = q_obj.get_wl_hash(include_rebalancing=False)
            hd.hash_map.setdefault(q_h, []).append(new_i)
        hd._node_counter = len(surviving)


def _merge_hasse_edge(
    hd: HasseDiagram,
    u: int,
    v: int,
    new_data: dict[str, Any],
) -> None:
    """Insert or merge directed transition metadata on edge `(u, v)` in `hd`.

    Args:
        hd (HasseDiagram): Target `HasseDiagram` instance.
        u (int): Source theory node ID.
        v (int): Destination theory node ID.
        new_data (dict[str, Any]): Edge attribute dictionary to insert/merge.
    """
    if not hd.graph.has_edge(u, v):
        hd.graph.add_edge(u, v, **copy.deepcopy(new_data))
        return
    cur = hd.graph.edges[u, v]
    for key in (
        "types",
        "kp_types",
        "quotient_types",
        "decay_types",
        "fission_types",
    ):
        vals = new_data.get(key)
        if vals:
            dst = cur.setdefault(key, [])
            for item in vals:
                if item not in dst:
                    dst.append(item)
    new_style = new_data.get("style", "solid")
    cur_style = cur.get("style", "solid")
    if cur_style != new_style:
        cur["style"] = "both"
    new_kind = new_data.get("kind")
    cur_kind = cur.get("kind")
    if new_kind and cur_kind and new_kind != cur_kind:
        cur["kind"] = "both"


# ---------------------------------------------------------------------------
# Main `DecayAndFission` Engine
# ---------------------------------------------------------------------------


class DecayAndFission:
    """Rebalance-free Coulomb-branch decay and fission stratification engine.

    Supports simply-laced, non-simply-laced, `(p, q)`-charged, loop, and
    multi-node hyperedge unitary quivers (`Bourget:2023dkj`, `Bourget:2024mgn`,
    `Bourget:2025wsp`) as well as unframed and framed orthosymplectic quivers
    (`Lawrie:2024wan`).
    """

    def __init__(
        self,
        quiver: Quiver,
        *,
        allow_ugly: bool = True,
        collapse_equivalences: bool = True,
        warn: bool = True,
    ) -> None:
        """Initialize the decay and fission engine for `quiver`.

        Args:
            quiver (Quiver): Input magnetic quiver (framed unitary quivers are
                automatically unframed via Crawley--Boevey unframing).
            allow_ugly (bool, optional): If `True`, accepts root quivers
                classified as `"Ugly"`; if `False`, restricts the root quiver
                to `"Good"` theories. Defaults to `True`.
            collapse_equivalences (bool, optional): If `True`, collapses dual
                orthosymplectic/unitary presentations of identical symplectic
                leaves (`2412.15202` Section 2.3). Defaults to `True`.
            warn (bool, optional): If `True`, emits `MqtoolsWarning` notices
                when querying transitions on `"Bad"` (or disallowed `"Ugly"`)
                quivers. Defaults to `True`.

        Raises:
            TypeError: If `quiver` is not a `Quiver` instance or boolean flags
                are not `bool`.
        """
        if not isinstance(quiver, Quiver):
            raise TypeError(
                "quiver must be a Quiver instance, got "
                f"{type(quiver).__name__}."
            )
        if not isinstance(allow_ugly, bool):
            raise TypeError("allow_ugly must be a bool.")
        if not isinstance(collapse_equivalences, bool):
            raise TypeError("collapse_equivalences must be a bool.")
        if not isinstance(warn, bool):
            raise TypeError("warn must be a bool.")

        self.quiver: Quiver = quiver
        self.allow_ugly: bool = allow_ugly
        self.collapse_equivalences: bool = collapse_equivalences
        self.warn: bool = warn
        self._prepared: Quiver = quiver._prepare_for_deformation()
        self._cached_transitions: list[DecayTransition] | None = None

    def _validate_root(self, *, strict_error: bool) -> bool:
        """Check whether the prepared root quiver is admissible.

        Args:
            strict_error (bool): If `True`, raises `ValueError` on `"Bad"` (or
                disallowed `"Ugly"`) root quivers; otherwise emits an optional
                warning and returns `False`.

        Returns:
            bool: `True` if admissible and non-empty.

        Raises:
            ValueError: When `strict_error=True` and the root quiver is `"Bad"`
                or disallowed `"Ugly"`.
        """
        q = self._prepared
        if q.n == 0:
            return False
        has_os = _has_os_nodes(q)
        if has_os:
            _, ok = _os_effective_balances(q, allow_b_minus_1=True)
            if not ok:
                msg = (
                    "Root orthosymplectic quiver violates Rule 1/2 balance "
                    "bounds ('Bad')."
                )
                if strict_error:
                    raise ValueError(msg)
                if self.warn:
                    _emit_user_warning(msg)
                return False
            return True

        gauge_algs = {nd.algebra for nd in q.nodes if not nd.is_flavor}
        if not (gauge_algs <= {"U"}):
            msg = (
                f"DecayAndFission supports unitary ('U') and orthosymplectic "
                f"('SO', 'USp') gauge nodes; got {sorted(gauge_algs)}."
            )
            if strict_error:
                raise ValueError(msg)
            if self.warn:
                _emit_user_warning(msg)
            return False

        cls = classify_quiver(q)
        if cls == "Bad":
            msg = "Root quiver is classified as 'Bad'."
            if strict_error:
                raise ValueError(msg)
            if self.warn:
                _emit_user_warning(msg)
            return False
        if cls == "Ugly" and not self.allow_ugly:
            msg = (
                "Root quiver is classified as 'Ugly'; pass allow_ugly=True to "
                "enable decay and fission from ugly quivers."
            )
            if strict_error:
                raise ValueError(msg)
            if self.warn:
                _emit_user_warning(msg)
            return False
        return True

    def available_transitions(self) -> list[DecayTransition]:
        """Return all elementary single-step decay and fission transitions.

        Returns:
            list[DecayTransition]: Cover-reduced elementary transitions ordered
            by kind (`"decay"` before `"fission"`), `delta_cb`, and slice name.
        """
        if self._cached_transitions is not None:
            return list(self._cached_transitions)

        if not self._validate_root(strict_error=False):
            self._cached_transitions = []
            return []

        q = self._prepared
        if int(q.dim_cb) <= 0:
            self._cached_transitions = []
            return []

        # Decompose into irreducible connected components and group isomorphic
        # factors to track multiset multiplicity `mu` (`2401.08757` Sec. 2.3).
        has_os = _has_os_nodes(q)
        raw_comps = (
            q.connected_components()
            if has_os
            else _reduce_unitary_quiver_components(q)
        )
        non_empty_comps = [
            c for c in raw_comps if c.n > 0 and int(c.dim_cb) > 0
        ]
        if not non_empty_comps:
            self._cached_transitions = []
            return []

        # Cluster isomorphic components
        comp_groups: list[list[int]] = []
        for idx, comp_q in enumerate(non_empty_comps):
            matched_grp: list[int] | None = None
            for grp in comp_groups:
                rep_q = non_empty_comps[grp[0]]
                if comp_q.is_isomorphic(rep_q, include_rebalancing=False):
                    matched_grp = grp
                    break
            if matched_grp is not None:
                matched_grp.append(idx)
            else:
                comp_groups.append([idx])

        transitions: list[DecayTransition] = []
        for grp in comp_groups:
            mu = len(grp)
            rep_idx = grp[0]
            rep_comp = non_empty_comps[rep_idx]
            spectators = [
                non_empty_comps[j]
                for j in range(len(non_empty_comps))
                if j != rep_idx
            ]

            comp_is_os = _has_os_nodes(rep_comp)
            if comp_is_os:
                step_list = _single_os_component_transitions(
                    rep_comp,
                    mu=mu,
                    collapse_equivalences=self.collapse_equivalences,
                )
            else:
                step_list = _single_unitary_component_transitions(
                    rep_comp,
                    mu=mu,
                )

            for kind_c, s_lbl, child_tuple, d_cb in step_list:
                active_children = [c for c in child_tuple if c.n > 0]
                full_parts = active_children + spectators
                packed_res = (
                    Quiver([], [])
                    if not full_parts
                    else (
                        full_parts[0]
                        if len(full_parts) == 1
                        else pack_disjoint_quivers(full_parts)
                    )
                )
                if kind_c == "decay":
                    # `children` always has length 1 for decay
                    c_single = packed_res
                    transitions.append(
                        DecayTransition(
                            kind="decay",
                            slice=s_lbl,
                            parent=q,
                            children=(c_single,),
                            delta_cb=d_cb,
                            _packed_result=packed_res,
                        )
                    )
                else:
                    # `children` always has length 2 for fission
                    transitions.append(
                        DecayTransition(
                            kind="fission",
                            slice=s_lbl,
                            parent=q,
                            children=(child_tuple[0], child_tuple[1]),
                            delta_cb=d_cb,
                            _packed_result=packed_res,
                        )
                    )

        transitions.sort(
            key=lambda tr: (
                0 if tr.kind == "decay" else 1,
                tr.delta_cb,
                sort_algebra_labels([tr.slice])[0],
            )
        )
        self._cached_transitions = transitions
        return list(transitions)

    def available_decays(self) -> list[DecayTransition]:
        """Return elementary single-step decay transitions (`kind == "decay"`).

        Returns:
            list[DecayTransition]: Elementary decay transitions from `quiver`.
        """
        return [
            tr for tr in self.available_transitions() if tr.kind == "decay"
        ]

    def available_fissions(self) -> list[DecayTransition]:
        """Return elementary single-step fission transitions.

        Returns:
            list[DecayTransition]: Elementary fission transitions from `quiver`.
        """
        return [
            tr for tr in self.available_transitions() if tr.kind == "fission"
        ]

    def build_hasse_diagram(
        self,
        max_depth: int | None = None,
    ) -> HasseDiagram:
        """Construct the full Coulomb-branch Hasse diagram via decay & fission.

        Populates a genuine `HasseDiagram` instance whose solid edges encode
        elementary decays (`kp_types`) and whose dashed edges encode elementary
        fissions (`quotient_types`).

        Args:
            max_depth (int | None, optional): Optional maximum BFS depth from
                the root quiver (`None` builds the complete stratification down
                to the trivial 0-dimensional leaf). Defaults to `None`.

        Returns:
            HasseDiagram: Populated Coulomb-branch Hasse diagram.

        Raises:
            TypeError: If `max_depth` is neither `None` nor an `int`.
            ValueError: If `max_depth < 0` or the root quiver is `"Bad"` (or
                disallowed `"Ugly"`).
        """
        if max_depth is not None:
            if isinstance(max_depth, bool) or not isinstance(max_depth, int):
                raise TypeError("max_depth must be an integer >= 0 or None.")
            if max_depth < 0:
                raise ValueError("max_depth must be >= 0.")

        from ..diagrams.hasse import HasseDiagram

        has_root = self._validate_root(strict_error=True)
        hd = HasseDiagram(self.quiver, auto_build=False)
        hd._reset_state()

        root_q = self._prepared
        root_has_os = _has_os_nodes(root_q)
        if not root_has_os and root_q.n > 0:
            red_root = _reduce_unitary_quiver_components(root_q)
            if len(red_root) > 1:
                root_q = pack_disjoint_quivers(red_root)

        root_id = hd._add_quiver_node(root_q)
        if not has_root or root_q.n == 0:
            hd._built = True
            return hd

        # During full OS Hasse construction, defer equivalence collapsing until
        # the global bottom-up pass so multi-path equivalences merge cleanly.
        step_collapse = (
            False
            if (
                root_has_os
                and self.collapse_equivalences
                and max_depth is None
            )
            else self.collapse_equivalences
        )

        queue: deque[tuple[int, int]] = deque([(root_id, 0)])
        processed: set[int] = set()

        while queue:
            curr_id, depth = queue.popleft()
            if curr_id in processed:
                continue
            if max_depth is not None and depth >= max_depth:
                continue
            processed.add(curr_id)

            curr_q = hd.theory_store[curr_id]
            if curr_q.n == 0 or int(curr_q.dim_cb) <= 0:
                continue

            step_engine = DecayAndFission(
                curr_q,
                allow_ugly=True,
                collapse_equivalences=step_collapse,
                warn=False,
            )
            for tr in step_engine.available_transitions():
                res_q = tr.apply()
                res_id = hd._add_quiver_node(res_q)
                if res_id == curr_id:
                    continue
                if tr.kind == "decay":
                    edata: dict[str, Any] = {
                        "types": [tr.slice],
                        "kp_types": [tr.slice],
                        "decay_types": [tr.slice],
                        "kind": "decay",
                        "delta_cb": tr.delta_cb,
                        "style": "solid",
                    }
                else:
                    edata = {
                        "types": [tr.slice],
                        "quotient_types": [tr.slice],
                        "fission_types": [tr.slice],
                        "kind": "fission",
                        "delta_cb": tr.delta_cb,
                        "style": "dashed",
                    }
                _merge_hasse_edge(hd, curr_id, res_id, edata)
                if res_id not in processed:
                    queue.append((res_id, depth + 1))

        if root_has_os and self.collapse_equivalences:
            _collapse_os_hasse_equivalences(hd)
        else:
            _transitive_reduce_hasse_dag(hd)

        hd._built = True
        return hd


# ---------------------------------------------------------------------------
# Top-Level Convenience Functions, Stability Criterion & Growth and Fusion
# ---------------------------------------------------------------------------


def available_decays(
    quiver: Quiver,
    **kwargs: Any,
) -> list[DecayTransition]:
    """Return all elementary single-step decay transitions of `quiver`.

    Args:
        quiver (Quiver): Input magnetic quiver.
        **kwargs (Any): Keyword options forwarded to `DecayAndFission`
            (`allow_ugly`, `collapse_equivalences`, `warn`).

    Returns:
        list[DecayTransition]: Elementary decay transitions.
    """
    return DecayAndFission(quiver, **kwargs).available_decays()


def available_fissions(
    quiver: Quiver,
    **kwargs: Any,
) -> list[DecayTransition]:
    """Return all elementary single-step fission transitions of `quiver`.

    Args:
        quiver (Quiver): Input magnetic quiver.
        **kwargs (Any): Keyword options forwarded to `DecayAndFission`
            (`allow_ugly`, `collapse_equivalences`, `warn`).

    Returns:
        list[DecayTransition]: Elementary fission transitions.
    """
    return DecayAndFission(quiver, **kwargs).available_fissions()


def decay_and_fission(
    quiver: Quiver,
    *,
    max_depth: int | None = None,
    **kwargs: Any,
) -> HasseDiagram:
    """Build the Coulomb-branch Hasse diagram via the decay & fission algorithm.

    Args:
        quiver (Quiver): Input magnetic quiver.
        max_depth (int | None, optional): Optional maximum BFS depth from the
            root theory. Defaults to `None`.
        **kwargs (Any): Keyword options forwarded to `DecayAndFission`
            (`allow_ugly`, `collapse_equivalences`, `warn`).

    Returns:
        HasseDiagram: Populated `HasseDiagram` instance.
    """
    return DecayAndFission(quiver, **kwargs).build_hasse_diagram(
        max_depth=max_depth
    )


def is_quiver_stable(quiver: Quiver) -> bool:
    """Test whether `quiver` is stable (engineers an isolated singularity).

    Implements the `Bourget:2025wsp` (`arXiv:2504.05373` Definition 8 and
    Theorem 1) criterion: returns `True` if and only if the prepared quiver is
    connected, irreducible, free of decoupled hypermultiplets (`"Good"`), and
    its unique elementary decay or fission transition is complete terminal
    decay to the trivial 0-dimensional quiver.

    Args:
        quiver (Quiver): Candidate magnetic quiver.

    Returns:
        bool: `True` if `quiver` engineers an isolated conical symplectic
        singularity (ICSS), `False` otherwise.

    Raises:
        TypeError: If `quiver` is not a `Quiver` instance.
    """
    if not isinstance(quiver, Quiver):
        raise TypeError(
            f"quiver must be a Quiver instance, got {type(quiver).__name__}."
        )
    q = quiver._prepare_for_deformation()
    if q.n == 0 or q.free_hypers > 0 or q.ncc != 1 or int(q.dim_cb) <= 0:
        return False

    has_os = q.graph_type == "OS" or any(
        nd.algebra in ("SO", "USp") for nd in q.nodes
    )
    if has_os:
        _, ok = _os_effective_balances(q, allow_b_minus_1=False)
        if not ok:
            return False
    else:
        if classify_quiver(q) != "Good":
            return False
        if len(_reduce_unitary_quiver_components(q)) != 1:
            return False
        gauge_ids = [
            idx
            for idx in sorted(q.graph.nodes())
            if not q.graph.nodes[idx]["data"].is_flavor
        ]
        k_vec = tuple(q.graph.nodes[idx]["data"].N for idx in gauge_ids)
        if _has_abelian_edge_free_hyper(q, gauge_ids, k_vec):
            return False

    transitions = DecayAndFission(
        q,
        allow_ugly=False,
        warn=False,
    ).available_transitions()
    return (
        len(transitions) == 1
        and transitions[0].kind == "decay"
        and len(transitions[0].children) == 1
        and transitions[0].children[0].n == 0
    )


def is_isolated_singularity(quiver: Quiver) -> bool:
    """Alias for `is_quiver_stable` (`arXiv:2504.05373` ICSS criterion).

    Args:
        quiver (Quiver): Candidate magnetic quiver.

    Returns:
        bool: `True` if `quiver` engineers an isolated conical symplectic
        singularity.
    """
    return is_quiver_stable(quiver)


def _resolve_growth_slice_template(target_slice: str) -> Quiver | None:
    """Resolve `target_slice` into its unitary elementary slice `Quiver`.

    Args:
        target_slice (str): Target transverse slice name (e.g. `"A1"`, `"a2"`,
            `"d4"`, `"g2"`, `"m"`).

    Returns:
        Quiver | None: Elementary slice `Quiver`, or `None` if unresolvable.
    """
    norm = _normalize_slice_query(target_slice)
    for query in (target_slice.strip(), norm):
        try:
            return ElementarySliceQuivers.get(query)
        except (ValueError, KeyError, TypeError):
            # Try next normalized alias if catalog lookup rejects raw spelling
            continue
    return None


def _dedup_isomorphic_quivers(candidates: Sequence[Quiver]) -> list[Quiver]:
    """Deduplicate a sequence of `Quiver` objects up to graph isomorphism.

    Args:
        candidates (Sequence[Quiver]): Candidate quiver list.

    Returns:
        list[Quiver]: Isomorphism-deduplicated list preserving discovery order.
    """
    unique: list[Quiver] = []
    by_hash: dict[str, list[Quiver]] = {}
    for q in candidates:
        h_val = q.get_wl_hash(include_rebalancing=False)
        bucket = by_hash.setdefault(h_val, [])
        if any(
            q.is_isomorphic(prev, include_rebalancing=False) for prev in bucket
        ):
            continue
        bucket.append(q)
        unique.append(q)
    return unique


def _enumerate_single_quiver_growth(
    child_q: Quiver,
    norm_target: str,
    max_rank_sum: int,
) -> list[Quiver]:
    """Enumerate good parent quivers whose elementary decay yields `child_q`.

    Reverses the rebalancing construction of `2401.08757` Section 2.3: deletes
    one `U(1)` node from the target slice quiver `Q_S` to form subtracted
    template `T_delta` and embeds `T_delta` partially or wholly onto `child_q`
    (allowing new appended vertices) within `max_rank_sum`.

    Args:
        child_q (Quiver): Prepared non-empty unitary child quiver.
        norm_target (str): Normalized target slice identifier.
        max_rank_sum (int): Maximum total gauge rank sum on parent quivers.

    Returns:
        list[Quiver]: Verified isomorphism-deduplicated parent quivers.
    """
    if child_q.n == 0:
        tmpl_0 = _resolve_growth_slice_template(norm_target)
        if (
            tmpl_0 is not None
            and sum(nd.N for nd in tmpl_0.nodes) <= max_rank_sum
            and is_quiver_stable(tmpl_0)
        ):
            return [tmpl_0]
        return []

    c_gids = [
        idx
        for idx in sorted(child_q.graph.nodes())
        if not child_q.graph.nodes[idx]["data"].is_flavor
    ]
    n_c = len(c_gids)
    k_child = [child_q.graph.nodes[idx]["data"].N for idx in c_gids]
    sum_child = sum(k_child)
    if sum_child >= max_rank_sum:
        return []

    tmpl = _resolve_growth_slice_template(norm_target)
    if tmpl is None:
        return []

    a_c_off, _, _, _, _ = _build_unitary_excess_tables(child_q, c_gids)
    w_child = _compute_component_colengths(child_q, set(c_gids))
    g_child = 0
    if w_child is not None:
        for pos_i, gid_i in enumerate(c_gids):
            g_child = math.gcd(g_child, k_child[pos_i] * w_child[gid_i])
    else:
        for val_k in k_child:
            g_child = math.gcd(g_child, val_k)
    g_child = max(1, g_child)

    # Precompute current child balance B_child[i] = (A_c * k_child)_i
    b_child: list[int] = []
    for pos_i, gid_i in enumerate(c_gids):
        diag_ii = -2
        if child_q.graph.has_edge(gid_i, gid_i):
            l_ch = _unpack_self_loop_channels(
                child_q.graph.edges[gid_i, gid_i].get("weight", 1),
                "U",
            )
            g_l = sum(
                m
                for m, qs, rep, _ in l_ch
                if m > 0 and rep in (None, "adjoint") and abs(qs) <= 1
            )
            diag_ii = -2 + 2 * g_l
        val_b = diag_ii * k_child[pos_i] + sum(
            int(a_c_off[pos_i, j]) * k_child[j]
            for j in range(n_c)
            if j != pos_i
        )
        b_child.append(val_b)

    raw_parents: list[Quiver] = []
    t_ids = sorted(tmpl.graph.nodes())

    # Special case: slice `m` (`U(1)@` single node with 1 loop, dim_cb == 0)
    if norm_target == "m":
        for pos_i, gid_i in enumerate(c_gids):
            if sum_child + 1 > max_rank_sum:
                continue
            if child_q.graph.has_edge(gid_i, gid_i):
                k_new = list(k_child)
                k_new[pos_i] += 1
                raw_parents.append(
                    _rebuild_unitary_with_ranks(child_q, c_gids, k_new)
                )
        return _filter_verified_growth_parents(
            raw_parents,
            child_q,
            norm_target,
        )

    # Delete each rank-1 vertex `u_reb` of `tmpl` to extract `T_delta`
    seen_reb_orbits: set[tuple[Any, ...]] = set()
    for u_reb in t_ids:
        nd_reb = tmpl.graph.nodes[u_reb]["data"]
        if nd_reb.N != 1 or tmpl.graph.has_edge(u_reb, u_reb):
            continue
        rem_t = [u for u in t_ids if u != u_reb]
        if not rem_t:
            continue
        delta_ranks = [tmpl.graph.nodes[u]["data"].N for u in rem_t]
        delta_sum = sum(delta_ranks)
        if sum_child + delta_sum > max_rank_sum:
            continue

        # Required flavor charge B_req[a] seen by rem_t[a] from u_reb
        b_req: list[int] = []
        for u_a in rem_t:
            if not tmpl.graph.has_edge(u_a, u_reb):
                b_req.append(0)
            else:
                ch = _unpack_edge_channels(
                    tmpl.graph.edges[u_a, u_reb].get("weight", 1),
                    u_a,
                    u_reb,
                    False,
                    False,
                )
                b_req.append(sum(m * abs(qa) for m, qa, _ in ch if m > 0))

        orbit_sig = (
            tuple(delta_ranks),
            tuple(b_req),
            len(rem_t),
        )
        if orbit_sig in seen_reb_orbits and len(rem_t) > 1:
            # Avoid duplicate symmetric U(1) deletions on cyclic templates
            pass_check = False
        else:
            pass_check = True
        if not pass_check:
            continue
        seen_reb_orbits.add(orbit_sig)

        raw_parents.extend(
            _embed_delta_onto_child(
                child_q,
                c_gids,
                k_child,
                b_child,
                g_child,
                tmpl,
                rem_t,
                delta_ranks,
                b_req,
            )
        )

    return _filter_verified_growth_parents(raw_parents, child_q, norm_target)


def _rebuild_unitary_with_ranks(
    base_q: Quiver,
    gauge_ids: list[int],
    new_ranks: Sequence[int],
) -> Quiver:
    """Return a copy of `base_q` with updated unitary gauge ranks `new_ranks`.

    Args:
        base_q (Quiver): Unframed unitary quiver.
        gauge_ids (list[int]): Ordered gauge node IDs `0..n-1`.
        new_ranks (Sequence[int]): New positive integer rank per gauge node.

    Returns:
        Quiver: Cloned `Quiver` with updated node ranks.
    """
    id_map = {gid: idx for idx, gid in enumerate(gauge_ids)}
    nodes = [
        QuiverNode(
            rank=int(new_ranks[idx]),
            algebra="U",
            is_flavor=False,
            N=int(new_ranks[idx]),
        )
        for idx in range(len(gauge_ids))
    ]
    edges = [
        (id_map[u], id_map[v], d.get("weight", 1))
        for u, v, d in base_q.graph.edges(data=True)
    ]
    return Quiver(nodes, edges, graph_type="U")


def _ways_to_partition_balance_over_child(
    k_child: Sequence[int],
    target_b: int,
) -> list[list[int]]:
    """Enumerate integer edge vectors `e` with `e . k_child == target_b`.

    Args:
        k_child (Sequence[int]): Positive integer ranks on `child_q`.
        target_b (int): Target non-negative integer inner product.

    Returns:
        list[list[int]]: List of non-negative edge-weight vectors of length
        `len(k_child)`.
    """
    n_c = len(k_child)
    out: list[list[int]] = []
    cur = [0] * n_c

    def _rec(pos: int, rem: int) -> None:
        """Backtrack non-negative integer solutions `e . k_child == target_b`.

        Args:
            pos (int): Current child node index.
            rem (int): Remaining balance to allocate.
        """
        if rem == 0:
            out.append(list(cur))
            return
        if pos == n_c or len(out) >= 64:
            return
        ki = int(k_child[pos])
        for mult in range(rem // ki, -1, -1):
            cur[pos] = mult
            _rec(pos + 1, rem - mult * ki)
        cur[pos] = 0

    _rec(0, target_b)
    return out


def _embed_delta_onto_child(
    child_q: Quiver,
    c_gids: list[int],
    k_child: Sequence[int],
    b_child: Sequence[int],
    g_child: int,
    tmpl: Quiver,
    rem_t: list[int],
    delta_ranks: Sequence[int],
    b_req: Sequence[int],
) -> list[Quiver]:
    """Embed subtracted template `rem_t` onto existing/new nodes of `child_q`.

    Args:
        child_q (Quiver): Prepared unitary child quiver.
        c_gids (list[int]): Child gauge node IDs `0..n_c - 1`.
        k_child (Sequence[int]): Child rank vector.
        b_child (Sequence[int]): Child internal balance vector `A_c k_child`.
        g_child (int): Weighted rank gcd of `child_q`.
        tmpl (Quiver): Elementary slice template quiver.
        rem_t (list[int]): Node IDs of `T_delta` (`tmpl` excluding `{u_reb}`).
        delta_ranks (Sequence[int]): Ranks of `rem_t` in `tmpl`.
        b_req (Sequence[int]): Required rebalancing charges of `rem_t`.

    Returns:
        list[Quiver]: Candidate grown parent quivers.
    """
    n_c = len(c_gids)
    m_d = len(rem_t)
    # Map each `a` in `0..m_d - 1` either to an existing child node `0..n_c - 1`
    # or to a fresh vertex `-1` (appended to child_q).
    candidates: list[Quiver] = []
    mapping = [-1] * m_d
    used_child: set[int] = set()

    def _edges_compatible_on_existing(a_idx: int, c_pos: int) -> bool:
        """Verify induced edges between mapped `rem_t` vertices match `child_q`.

        Args:
            a_idx (int): Index in `rem_t` being mapped to `c_pos`.
            c_pos (int): Target vertex position in `c_gids`.

        Returns:
            bool: `True` if all edges to previously mapped existing vertices
            agree.
        """
        ua = rem_t[a_idx]
        ga = c_gids[c_pos]
        if tmpl.graph.has_edge(ua, ua) != child_q.graph.has_edge(ga, ga):
            return False
        for b_idx in range(a_idx):
            cb = mapping[b_idx]
            if cb < 0:
                continue
            ub = rem_t[b_idx]
            gb = c_gids[cb]
            has_t = tmpl.graph.has_edge(ua, ub)
            has_c = child_q.graph.has_edge(ga, gb)
            if has_t != has_c:
                return False
            if has_t:
                ct = _unpack_edge_channels(
                    tmpl.graph.edges[ua, ub].get("weight", 1),
                    ua,
                    ub,
                    False,
                    False,
                )
                cc = _unpack_edge_channels(
                    child_q.graph.edges[ga, gb].get("weight", 1),
                    ga,
                    gb,
                    False,
                    False,
                )
                if ct != cc:
                    return False
        return True

    def _materialize_from_mapping() -> None:
        """Build candidate parent quivers for a complete `rem_t` mapping."""
        # Check balance match on every vertex mapped onto an existing child node
        scale_factors = [1] if g_child == 1 else [1, g_child]
        for s_fac in scale_factors:
            existing_ok = True
            for a_idx in range(m_d):
                c_pos = mapping[a_idx]
                if c_pos >= 0 and b_child[c_pos] != b_req[a_idx] * s_fac:
                    existing_ok = False
                    break
            if not existing_ok:
                continue

            new_a_indices = [
                a_idx for a_idx in range(m_d) if mapping[a_idx] < 0
            ]
            if not new_a_indices:
                k_new = list(k_child)
                for a_idx in range(m_d):
                    k_new[mapping[a_idx]] += int(delta_ranks[a_idx])
                candidates.append(
                    _rebuild_unitary_with_ranks(child_q, c_gids, k_new)
                )
                continue

            # For each new vertex `a_idx`, subtract flavor charge already
            # supplied by template edges to mapped child vertices before
            # partitioning remaining balance across unmapped child vertices.
            per_new_ways: list[list[list[int]]] = []
            possible = True
            for a_idx in new_a_indices:
                ua = rem_t[a_idx]
                already_b = 0
                for b_idx in range(m_d):
                    cb = mapping[b_idx]
                    if cb >= 0 and tmpl.graph.has_edge(ua, rem_t[b_idx]):
                        ch_ab = _unpack_edge_channels(
                            tmpl.graph.edges[ua, rem_t[b_idx]].get("weight", 1),
                            ua,
                            rem_t[b_idx],
                            False,
                            False,
                        )
                        mult_ab = sum(
                            m * abs(qa) for m, qa, _ in ch_ab if m > 0
                        )
                        already_b += mult_ab * int(k_child[cb])
                rem_req = b_req[a_idx] * s_fac - already_b
                if rem_req < 0:
                    possible = False
                    break
                ways = _ways_to_partition_balance_over_child(k_child, rem_req)
                if not ways:
                    possible = False
                    break
                per_new_ways.append(ways)
            if not possible:
                continue

            _emit_new_node_combinations(
                child_q,
                c_gids,
                k_child,
                tmpl,
                rem_t,
                delta_ranks,
                mapping,
                new_a_indices,
                per_new_ways,
                candidates,
            )

    def _search_map(a_idx: int) -> None:
        """Backtrack assignments of `rem_t[a_idx]` to existing or new vertices.

        Args:
            a_idx (int): Current index in `0..m_d`.
        """
        if len(candidates) >= 96:
            return
        if a_idx == m_d:
            _materialize_from_mapping()
            return
        for c_pos in range(n_c):
            if c_pos in used_child:
                continue
            if _edges_compatible_on_existing(a_idx, c_pos):
                used_child.add(c_pos)
                mapping[a_idx] = c_pos
                _search_map(a_idx + 1)
                mapping[a_idx] = -1
                used_child.remove(c_pos)
        # Option `-1`: add `rem_t[a_idx]` as a newly grown vertex
        mapping[a_idx] = -1
        _search_map(a_idx + 1)

    _search_map(0)
    return candidates


def _emit_new_node_combinations(
    child_q: Quiver,
    c_gids: list[int],
    k_child: Sequence[int],
    tmpl: Quiver,
    rem_t: list[int],
    delta_ranks: Sequence[int],
    mapping: Sequence[int],
    new_a_indices: Sequence[int],
    per_new_ways: Sequence[Sequence[Sequence[int]]],
    out_candidates: list[Quiver],
) -> None:
    """Combine edge attachments for newly grown vertices into parent `Quiver`s.

    Args:
        child_q (Quiver): Base child quiver.
        c_gids (list[int]): Child gauge node IDs.
        k_child (Sequence[int]): Child gauge ranks.
        tmpl (Quiver): Slice template quiver.
        rem_t (list[int]): Template node IDs in `T_delta`.
        delta_ranks (Sequence[int]): Ranks of `T_delta` nodes.
        mapping (Sequence[int]): Mapping from `0..m_d-1` to `0..n_c-1` or `-1`.
        new_a_indices (Sequence[int]): Indices `a` with `mapping[a] == -1`.
        per_new_ways (Sequence[Sequence[Sequence[int]]]): Candidate edge-weight
            lists per new vertex.
        out_candidates (list[Quiver]): Output list accumulating parent quivers.
    """
    n_c = len(c_gids)
    chosen_ways: list[Sequence[int]] = []

    def _rec_ways(idx: int) -> None:
        """Select one attachment vector per new node and construct the `Quiver`.

        Args:
            idx (int): Index into `new_a_indices`.
        """
        if len(out_candidates) >= 96:
            return
        if idx == len(new_a_indices):
            id_map = {gid: p for p, gid in enumerate(c_gids)}
            k_tot = list(k_child)
            a_to_pnode: dict[int, int] = {}
            for a_i, c_p in enumerate(mapping):
                if c_p >= 0:
                    k_tot[c_p] += int(delta_ranks[a_i])
                    a_to_pnode[a_i] = c_p
            p_nodes = [
                QuiverNode(rank=r, algebra="U", is_flavor=False, N=r)
                for r in k_tot
            ]
            for a_i in new_a_indices:
                a_to_pnode[a_i] = len(p_nodes)
                dr = int(delta_ranks[a_i])
                p_nodes.append(
                    QuiverNode(rank=dr, algebra="U", is_flavor=False, N=dr)
                )

            p_edges: list[tuple[int, int, Any]] = [
                (id_map[u], id_map[v], d.get("weight", 1))
                for u, v, d in child_q.graph.edges(data=True)
            ]
            existing_pairs = {
                (min(u, v), max(u, v)) for u, v, _ in p_edges
            }

            # Internal template edges touching at least one new vertex
            conflict = False
            for i_a in range(len(rem_t)):
                ua = rem_t[i_a]
                pa = a_to_pnode[i_a]
                if mapping[i_a] < 0 and tmpl.graph.has_edge(ua, ua):
                    p_edges.append(
                        (pa, pa, tmpl.graph.edges[ua, ua].get("weight", 1))
                    )
                for i_b in range(i_a + 1, len(rem_t)):
                    if mapping[i_a] >= 0 and mapping[i_b] >= 0:
                        continue
                    ub = rem_t[i_b]
                    pb = a_to_pnode[i_b]
                    if tmpl.graph.has_edge(ua, ub):
                        w_ab = tmpl.graph.edges[ua, ub].get("weight", 1)
                        ch = _unpack_edge_channels(w_ab, ua, ub, False, False)
                        lo, hi = (pa, pb) if pa < pb else (pb, pa)
                        if (lo, hi) in existing_pairs:
                            conflict = True
                            break
                        existing_pairs.add((lo, hi))
                        ch_ord = (
                            ch
                            if pa < pb
                            else [(m, q2, q1) for m, q1, q2 in ch]
                        )
                        p_edges.append((lo, hi, _pack_channels_weight(ch_ord)))
                if conflict:
                    break
            if conflict:
                return

            # Add chosen rebalancing-derived edges from new nodes to `child_q`
            for w_idx, a_i in enumerate(new_a_indices):
                pa = a_to_pnode[a_i]
                way_vec = chosen_ways[w_idx]
                for c_p in range(n_c):
                    mult_e = int(way_vec[c_p])
                    if mult_e <= 0:
                        continue
                    lo, hi = (c_p, pa)
                    if (lo, hi) in existing_pairs:
                        # If template already placed an edge here, require exact
                        # match rather than double-counting!
                        conflict = True
                        break
                    existing_pairs.add((lo, hi))
                    p_edges.append((lo, hi, mult_e))
                if conflict:
                    break
            if not conflict:
                out_candidates.append(Quiver(p_nodes, p_edges, graph_type="U"))
            return

        for way in per_new_ways[idx]:
            chosen_ways.append(way)
            _rec_ways(idx + 1)
            chosen_ways.pop()

    _rec_ways(0)


def _filter_verified_growth_parents(
    candidates: Sequence[Quiver],
    child_q: Quiver,
    norm_target: str,
) -> list[Quiver]:
    """Keep connected irreducible good parent quivers decaying to `child_q`.

    Args:
        candidates (Sequence[Quiver]): Raw candidate parent quivers.
        child_q (Quiver): Target child quiver.
        norm_target (str): Normalized target slice name.

    Returns:
        list[Quiver]: Deduplicated verified parent quivers.
    """
    verified: list[Quiver] = []
    for cand in _dedup_isomorphic_quivers(candidates):
        if cand.n == 0 or cand.ncc != 1:
            continue
        if classify_quiver(cand) != "Good":
            continue
        if len(_reduce_unitary_quiver_components(cand)) != 1:
            continue
        gids = sorted(cand.graph.nodes())
        k_vec = tuple(cand.graph.nodes[u]["data"].N for u in gids)
        if _has_abelian_edge_free_hyper(cand, gids, k_vec):
            continue
        decays = DecayAndFission(
            cand,
            allow_ugly=False,
            warn=False,
        ).available_decays()
        for tr in decays:
            if (
                _normalize_slice_query(tr.slice) == norm_target
                and tr.apply().is_isomorphic(child_q, include_rebalancing=False)
            ):
                verified.append(cand)
                break
    return verified


def _enumerate_two_quiver_fusion(
    q1: Quiver,
    q2: Quiver,
    norm_target: str,
    max_rank_sum: int,
) -> list[Quiver]:
    """Enumerate good parent quivers whose elementary fission yields `(q1, q2)`.

    Constructs connected union graphs `G_1 U_phi G_2` across all partial
    induced-subgraph-preserving vertex overlaps `phi: S_1 -> S_2` (`|S_1| >= 1`)
    with `K_parent = K_1 + K_2`, verifying via `DecayAndFission` that `(q1, q2)`
    appears as an elementary fission with slice `norm_target`.

    Args:
        q1 (Quiver): First prepared connected unitary fission fragment.
        q2 (Quiver): Second prepared connected unitary fission fragment.
        norm_target (str): Normalized target fission slice (e.g. `"A1"`, `"m"`).
        max_rank_sum (int): Maximum total gauge rank sum on parent quivers.

    Returns:
        list[Quiver]: Verified isomorphism-deduplicated parent quivers.
    """
    gids1 = sorted(q1.graph.nodes())
    gids2 = sorted(q2.graph.nodes())
    k1 = [q1.graph.nodes[u]["data"].N for u in gids1]
    k2 = [q2.graph.nodes[u]["data"].N for u in gids2]
    if sum(k1) + sum(k2) > max_rank_sum:
        return []

    target_packed = pack_disjoint_quivers([q1, q2])
    n1 = len(gids1)
    n2 = len(gids2)

    def _edge_sig(q_obj: Quiver, u: int, v: int) -> Any:
        """Return canonical channel tuple on `(u, v)` or `None` if non-adjacent.

        Args:
            q_obj (Quiver): Quiver to query.
            u (int): First node ID.
            v (int): Second node ID.

        Returns:
            Any: Canonical channel tuple or `None`.
        """
        if not q_obj.graph.has_edge(u, v):
            return None
        w = q_obj.graph.edges[u, v].get("weight", 1)
        if u == v:
            return tuple(_unpack_self_loop_channels(w, "U"))
        return tuple(_unpack_edge_channels(w, u, v, False, False))

    raw_parents: list[Quiver] = []
    # Partial injective mapping `phi[i] in {-1, 0..n2-1}` for `i in 0..n1-1`
    phi = [-1] * n1
    used2: set[int] = set()

    def _materialize_overlap() -> None:
        """Construct the union quiver for non-empty partial overlap `phi`."""
        if all(x < 0 for x in phi):
            return
        p_ranks = list(k1)
        j_to_p: dict[int, int] = {}
        for i_idx, j_idx in enumerate(phi):
            if j_idx >= 0:
                p_ranks[i_idx] += k2[j_idx]
                j_to_p[j_idx] = i_idx
        for j_idx in range(n2):
            if j_idx not in j_to_p:
                j_to_p[j_idx] = len(p_ranks)
                p_ranks.append(k2[j_idx])

        p_nodes = [
            QuiverNode(rank=r, algebra="U", is_flavor=False, N=r)
            for r in p_ranks
        ]
        id_map1 = {gid: pos for pos, gid in enumerate(gids1)}
        p_edges: list[tuple[int, int, Any]] = [
            (id_map1[u], id_map1[v], d.get("weight", 1))
            for u, v, d in q1.graph.edges(data=True)
        ]
        seen_pairs = {(min(u, v), max(u, v)) for u, v, _ in p_edges}
        id_map2 = {gid: pos for pos, gid in enumerate(gids2)}

        for u2, v2, d2 in q2.graph.edges(data=True):
            pu = j_to_p[id_map2[u2]]
            pv = j_to_p[id_map2[v2]]
            if pu == pv:
                if (pu, pu) not in seen_pairs:
                    seen_pairs.add((pu, pu))
                    p_edges.append((pu, pu, d2.get("weight", 1)))
                continue
            lo, hi = (pu, pv) if pu < pv else (pv, pu)
            if (lo, hi) in seen_pairs:
                continue
            seen_pairs.add((lo, hi))
            w2 = d2.get("weight", 1)
            if pu < pv:
                ch2 = _unpack_edge_channels(w2, u2, v2, False, False)
            else:
                ch2 = _unpack_edge_channels(w2, v2, u2, False, False)
            p_edges.append((lo, hi, _pack_channels_weight(ch2)))

        raw_parents.append(Quiver(p_nodes, p_edges, graph_type="U"))

    def _search_phi(i_idx: int) -> None:
        """Backtrack induced-subgraph-preserving partial overlaps `phi`.

        Args:
            i_idx (int): Current index in `0..n1`.
        """
        if len(raw_parents) >= 256:
            return
        if i_idx == n1:
            _materialize_overlap()
            return
        u1 = gids1[i_idx]
        self1 = _edge_sig(q1, u1, u1)
        for j_idx in range(n2):
            if j_idx in used2:
                continue
            u2 = gids2[j_idx]
            if self1 != _edge_sig(q2, u2, u2):
                continue
            compat = True
            for prev_i in range(i_idx):
                prev_j = phi[prev_i]
                if prev_j < 0:
                    continue
                if _edge_sig(q1, gids1[prev_i], u1) != _edge_sig(
                    q2,
                    gids2[prev_j],
                    u2,
                ):
                    compat = False
                    break
            if compat:
                used2.add(j_idx)
                phi[i_idx] = j_idx
                _search_phi(i_idx + 1)
                phi[i_idx] = -1
                used2.remove(j_idx)
        phi[i_idx] = -1
        _search_phi(i_idx + 1)

    _search_phi(0)

    verified: list[Quiver] = []
    for cand in _dedup_isomorphic_quivers(raw_parents):
        if cand.n == 0 or cand.ncc != 1:
            continue
        if classify_quiver(cand) != "Good":
            continue
        if len(_reduce_unitary_quiver_components(cand)) != 1:
            continue
        fissions = DecayAndFission(
            cand,
            allow_ugly=False,
            warn=False,
        ).available_fissions()
        for tr in fissions:
            if _normalize_slice_query(
                tr.slice
            ) == norm_target and tr.apply().is_isomorphic(
                target_packed,
                include_rebalancing=False,
            ):
                verified.append(cand)
                break
    return verified


def growth_and_fusion(
    quivers: Sequence[Quiver],
    target_slice: str = "A1",
    *,
    max_rank_sum: int = 12,
) -> list[Quiver]:
    """Find good parent quivers whose elementary decay/fission yields `quivers`.

    Implements the Coulomb-branch unHiggsing algorithm (`arXiv:2411.14531`,
    `arXiv:2510.14489`):
    - Given 1 quiver `[Q_1]`, performs **quiver growth** to enumerate connected
      good parent quivers `Q` (with total gauge rank `<= max_rank_sum`) having
      an elementary decay `Q -> Q_1` with transverse slice `target_slice`.
    - Given 2 quivers `[Q_1, Q_2]`, performs **quiver fusion** on overlapping
      union topologies to enumerate connected good parent quivers `Q` (with
      total gauge rank `<= max_rank_sum`) having an elementary fission
      `Q -> Q_1 x Q_2` with transverse slice `target_slice`.

    Args:
        quivers (Sequence[Quiver]): Sequence of 1 quiver (for growth) or 2
            quivers (for fusion).
        target_slice (str, optional): Target elementary transverse slice label
            (e.g. `"A1"`, `"a2"`, `"a3"`, `"d4"`, `"m"`). Defaults to `"A1"`.
        max_rank_sum (int, optional): Upper bound on the sum of gauge node
            ranks of candidate parent quivers (`>= 1`). Defaults to `12`.

    Returns:
        list[Quiver]: Isomorphism-deduplicated list of valid good parent
        quivers.

    Raises:
        TypeError: If `quivers` is not a sequence of `Quiver` objects,
            `target_slice` is not a `str`, or `max_rank_sum` is not an `int`.
        ValueError: If `len(quivers)` is not `1` or `2`, `max_rank_sum < 1`, or
            an input quiver uses unsupported non-unitary gauge nodes.
    """
    if isinstance(quivers, (str, bytes)) or not isinstance(quivers, Sequence):
        raise TypeError("quivers must be a Sequence of 1 or 2 Quiver objects.")
    if len(quivers) not in (1, 2):
        raise ValueError(
            f"quivers must contain 1 quiver (growth) or 2 quivers (fusion), "
            f"got {len(quivers)}."
        )
    for item in quivers:
        if not isinstance(item, Quiver):
            raise TypeError(
                f"Every element of quivers must be a Quiver instance, got "
                f"{type(item).__name__}."
            )
    if not isinstance(target_slice, str) or not target_slice.strip():
        raise TypeError("target_slice must be a non-empty str.")
    if isinstance(max_rank_sum, bool) or not isinstance(max_rank_sum, int):
        raise TypeError("max_rank_sum must be an integer >= 1.")
    if max_rank_sum < 1:
        raise ValueError(f"max_rank_sum must be >= 1, got {max_rank_sum}.")

    prepared_list = [q._prepare_for_deformation() for q in quivers]
    for pq in prepared_list:
        if any(nd.algebra != "U" for nd in pq.nodes if not nd.is_flavor):
            raise ValueError(
                "growth_and_fusion currently requires unitary ('U') quivers."
            )

    norm_target = _normalize_slice_query(target_slice)
    if len(prepared_list) == 1:
        return _enumerate_single_quiver_growth(
            prepared_list[0],
            norm_target,
            max_rank_sum,
        )
    return _enumerate_two_quiver_fusion(
        prepared_list[0],
        prepared_list[1],
        norm_target,
        max_rank_sum,
    )


__all__ = [
    "DecayAndFission",
    "DecayTransition",
    "available_decays",
    "available_fissions",
    "decay_and_fission",
    "growth_and_fusion",
    "is_isolated_singularity",
    "is_quiver_stable",
]
