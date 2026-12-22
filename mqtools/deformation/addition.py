"""Inverse quiver addition and affine Grassmannian magnetic quiver builders.

Inverts Kraft--Procesi quiver subtraction by absorbing rebalancing nodes into
elementary slice templates with exact round-trip subtraction verification, and
constructs Braverman--Finkelberg--Nakajima (BFN) magnetic quivers for affine
Grassmannian slices following Bourget et al. (arXiv:2102.06190) and Gledhill
and Hanany (arXiv:2109.07237).
"""

from __future__ import annotations

import copy
import itertools
import re
from collections.abc import Sequence
from typing import Any

import networkx as nx
import sympy as sp

from ..analysis import _to_directed_charge_graph
from ..core import QuiverNode, _require_int_not_bool
from ..generation.dynkin import AffineDynkinQuivers
from ..generation.slices import (
    ElementarySliceQuivers,
    _strip_rebalancing_copy,
    elementary_slice_quiver,
    identify_elementary_slice,
)
from ..liealgebras.properties import (
    dynkin_bourbaki_to_slansky,
    kac_marks,
)
from ..liealgebras.root_space import RootSpace
from ..physics import (
    _compute_gauge_lacing_ratios,
    _get_quiver_hyperedges,
    _unpack_edge_channels,
)
from ..quiver import Quiver
from .base import BaseDeformer


__all__ = [
    "QuiverAddition",
    "add_slice",
    "affine_grassmannian_quiver",
    "available_additions",
]

_KLEINIAN_A_RE = re.compile(r"^A_?(\d+)$")
_UNTWISTED_MIN_RE = re.compile(r"^([a-g])_?(\d+)$")


def _coerce_addition_quiver(quiver: Quiver | str) -> Quiver:
    """Coerce a `Quiver` or quiver string and check unitary node algebras.

    Args:
        quiver (Quiver | str): Input `Quiver` instance or quiver string.

    Returns:
        Quiver: Validated unitary `Quiver` instance.

    Raises:
        TypeError: If `quiver` is neither a `Quiver` nor a `str`.
        ValueError: If any node in `quiver` does not have algebra `"U"`.
    """
    if isinstance(quiver, str):
        q = Quiver(quiver) if quiver.strip() else Quiver([], [])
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
                f"QuiverAddition requires a unitary ('U') quiver; "
                f"node {idx} has algebra {nd.algebra!r}."
            )
    return q


def _is_kleinian_template(quiver: Quiver) -> bool:
    """Check whether `quiver` is a two-node Kleinian `U(1) =k= U(1)` (`k >= 3`).

    Args:
        quiver (Quiver): Unframed unitary template quiver.

    Returns:
        bool: `True` if `quiver` is `U(1) =k= U(1)` with integer `k >= 3`.
    """
    if quiver.n != 2 or quiver.graph.number_of_edges() != 1:
        return False
    if any(
        quiver.graph.nodes[i]["data"].is_flavor
        or quiver.graph.nodes[i]["data"].rank != 1
        for i in quiver.graph.nodes()
    ):
        return False
    if not quiver.graph.has_edge(0, 1):
        return False
    w = quiver.graph.edges[0, 1].get("weight", 1)
    return isinstance(w, int) and not isinstance(w, bool) and w >= 3


def _prepare_unframed_template(quiver: Quiver) -> Quiver:
    """Unframe and clear rebalancing flags on a slice template quiver.

    Args:
        quiver (Quiver): Raw slice template quiver.

    Returns:
        Quiver: Unframed unitary template with `is_rebalancing=False` and
        recomputed node excesses.

    Raises:
        ValueError: If `quiver` is empty, non-unitary, or non-unframeable.
    """
    q_u = _coerce_addition_quiver(quiver)
    if q_u.n == 0:
        raise ValueError("Slice template quiver cannot be empty.")
    if any(nd.is_flavor for nd in q_u.nodes):
        q_u = q_u.unframe()
    clean = _strip_rebalancing_copy(q_u)
    clean.compute_excess()
    clean.compute_connection()
    return clean


def _resolve_single_slice_template(
    spec: str | Quiver,
) -> tuple[str, Quiver, bool]:
    """Resolve a slice identifier or template `Quiver` to `(name, tmpl, klein)`.

    Args:
        spec (str | Quiver): Slice label (e.g. `"a2"`, `"b3"`, `"e6"`, `"A3"`,
            `"E6^(1)"`, `"cg2"`, `"ac_2"`) or template `Quiver`.

    Returns:
        tuple[str, Quiver, bool]: Canonical `(slice_label, template_quiver,
        is_kleinian_flag)`.

    Raises:
        TypeError: If `spec` is neither a `str` nor a `Quiver`.
        ValueError: If `spec` cannot be resolved to a valid unitary slice.
    """
    if isinstance(spec, Quiver):
        tmpl = _prepare_unframed_template(spec)
        ident = identify_elementary_slice(tmpl)
        lbl = ident if ident is not None else "custom"
        return (lbl, tmpl, _is_kleinian_template(tmpl))

    if not isinstance(spec, str):
        raise TypeError(
            f"slice_name must be a str or Quiver, got {type(spec).__name__}."
        )

    s = spec.strip()
    if not s:
        raise ValueError("slice_name cannot be empty.")

    if s in ("A1", "A_1", "a1", "a_1", "A1^(1)"):
        tmpl = _prepare_unframed_template(AffineDynkinQuivers.get_an(1))
        lbl = "A1" if s[0] == "A" and not s.endswith("^(1)") else "a1"
        return (lbl, tmpl, False)

    m_klein = _KLEINIAN_A_RE.match(s)
    if m_klein is not None:
        k_val = int(m_klein.group(1))
        if k_val >= 2:
            tmpl = _prepare_unframed_template(
                ElementarySliceQuivers.kleinian_a(k_val)
            )
            return (f"A{k_val}", tmpl, True)

    if s.endswith("^(1)"):
        tmpl = _prepare_unframed_template(AffineDynkinQuivers.get(s))
        ident = identify_elementary_slice(tmpl)
        return (ident if ident is not None else s, tmpl, False)

    m_min = _UNTWISTED_MIN_RE.match(s)
    if m_min is not None:
        fam_low, rk_str = m_min.group(1), m_min.group(2)
        rk = int(rk_str)
        if fam_low == "a" and rk >= 2:
            tmpl = _prepare_unframed_template(AffineDynkinQuivers.get_an(rk))
            return (f"a{rk}", tmpl, False)
        if fam_low == "b" and rk >= 2:
            if rk == 2:
                tmpl = _prepare_unframed_template(
                    AffineDynkinQuivers.get_cn(2)
                )
                return ("c2", tmpl, False)
            b_q = AffineDynkinQuivers.get_bn(rk)
            if b_q is not None:
                return (f"b{rk}", _prepare_unframed_template(b_q), False)
        if fam_low == "c" and rk >= 2:
            c_q = AffineDynkinQuivers.get_cn(rk)
            if c_q is not None:
                return (f"c{rk}", _prepare_unframed_template(c_q), False)
        if fam_low == "d" and rk >= 3:
            if rk == 3:
                tmpl = _prepare_unframed_template(
                    AffineDynkinQuivers.get_an(3)
                )
                return ("a3", tmpl, False)
            d_q = AffineDynkinQuivers.get_dn(rk)
            if d_q is not None:
                return (f"d{rk}", _prepare_unframed_template(d_q), False)
        if fam_low == "e" and rk in (6, 7, 8):
            tmpl = _prepare_unframed_template(
                getattr(AffineDynkinQuivers, f"get_e{rk}")()
            )
            return (f"e{rk}", tmpl, False)
        if fam_low == "f" and rk == 4:
            tmpl = _prepare_unframed_template(AffineDynkinQuivers.get_f4())
            return ("f4", tmpl, False)
        if fam_low == "g" and rk == 2:
            tmpl = _prepare_unframed_template(AffineDynkinQuivers.get_g2())
            return ("g2", tmpl, False)

    # Fallback to ElementarySliceQuivers or AffineDynkinQuivers (e.g. "cg2",
    # "ag2", "ac_2", "E6", "D4^(3)", "SU(3)")
    try:
        raw_q = elementary_slice_quiver(s)
        tmpl = _prepare_unframed_template(raw_q)
        ident = identify_elementary_slice(tmpl)
        lbl = ident if ident is not None else s
        return (lbl, tmpl, _is_kleinian_template(tmpl))
    except (ValueError, KeyError):
        # Fall through to Cartan / physics group name resolution
        raw_q = AffineDynkinQuivers.get(s)
        tmpl = _prepare_unframed_template(raw_q)
        ident = identify_elementary_slice(tmpl)
        lbl = ident if ident is not None else s
        return (lbl, tmpl, _is_kleinian_template(tmpl))


def _resolve_addition_catalog(
    slice_name: str | Sequence[str] | Quiver | None,
    rank_limit: int,
    *,
    include_twisted: bool = False,
) -> list[tuple[str, Quiver, bool]]:
    """Build the ordered catalog of `(slice_label, template, is_kleinian)`.

    Args:
        slice_name (str | Sequence[str] | Quiver | None): Target slice selector
            or `None` for the default elementary slice catalog.
        rank_limit (int): Maximum Cartan / Kleinian rank bound (`>= 1`).
        include_twisted (bool, optional): Whether to include twisted affine /
            quasi-minimal slices when `slice_name is None`. Defaults to
            `False`.

    Returns:
        list[tuple[str, Quiver, bool]]: Resolved slice templates.

    Raises:
        TypeError: If `rank_limit` or `slice_name` has an invalid type.
        ValueError: If `rank_limit < 1`.
    """
    rk_lim = _require_int_not_bool(rank_limit, "rank_limit")
    if rk_lim < 1:
        raise ValueError(f"rank_limit must be >= 1, got {rk_lim}.")

    if isinstance(slice_name, (str, Quiver)):
        return [_resolve_single_slice_template(slice_name)]

    if slice_name is not None:
        if isinstance(slice_name, (bytes, bytearray)) or not isinstance(
            slice_name, Sequence
        ):
            raise TypeError(
                "slice_name must be a str, sequence of str, Quiver, or None, "
                f"got {type(slice_name).__name__}."
            )
        return [_resolve_single_slice_template(tok) for tok in slice_name]

    catalog: list[tuple[str, Quiver, bool]] = []
    # 1. A1 (= a1) and Kleinian A_2 .. A_{rank_limit}
    catalog.append(
        ("A1", _prepare_unframed_template(AffineDynkinQuivers.get_an(1)), False)
    )
    for k_kl in range(2, rk_lim + 1):
        catalog.append(
            (
                f"A{k_kl}",
                _prepare_unframed_template(
                    ElementarySliceQuivers.kleinian_a(k_kl)
                ),
                True,
            )
        )
    # 2. Untwisted minimal nilpotent orbit slices
    for r_a in range(2, rk_lim + 1):
        catalog.append(
            (
                f"a{r_a}",
                _prepare_unframed_template(AffineDynkinQuivers.get_an(r_a)),
                False,
            )
        )
    for r_d in range(4, rk_lim + 1):
        d_q = AffineDynkinQuivers.get_dn(r_d)
        if d_q is not None:
            catalog.append(
                (f"d{r_d}", _prepare_unframed_template(d_q), False)
            )
    if rk_lim >= 6:
        catalog.append(
            (
                "e6",
                _prepare_unframed_template(AffineDynkinQuivers.get_e6()),
                False,
            )
        )
    if rk_lim >= 7:
        catalog.append(
            (
                "e7",
                _prepare_unframed_template(AffineDynkinQuivers.get_e7()),
                False,
            )
        )
    if rk_lim >= 8:
        catalog.append(
            (
                "e8",
                _prepare_unframed_template(AffineDynkinQuivers.get_e8()),
                False,
            )
        )
    for r_c in range(2, rk_lim + 1):
        c_q = AffineDynkinQuivers.get_cn(r_c)
        if c_q is not None:
            catalog.append(
                (f"c{r_c}", _prepare_unframed_template(c_q), False)
            )
    for r_b in range(3, rk_lim + 1):
        b_q = AffineDynkinQuivers.get_bn(r_b)
        if b_q is not None:
            catalog.append(
                (f"b{r_b}", _prepare_unframed_template(b_q), False)
            )
    if rk_lim >= 4:
        catalog.append(
            (
                "f4",
                _prepare_unframed_template(AffineDynkinQuivers.get_f4()),
                False,
            )
        )
    if rk_lim >= 2:
        catalog.append(
            (
                "g2",
                _prepare_unframed_template(AffineDynkinQuivers.get_g2()),
                False,
            )
        )
    if include_twisted:
        for tw_name, tw_q in AffineDynkinQuivers.get_templates(
            rank_limit=rk_lim, include_twisted=True
        ):
            if not tw_name.endswith("^(1)"):
                tmpl_tw = _prepare_unframed_template(tw_q)
                ident_tw = identify_elementary_slice(tmpl_tw) or tw_name
                catalog.append((ident_tw, tmpl_tw, False))
    return catalog


def _template_automorphisms(template: Quiver) -> list[dict[int, int]]:
    """Compute all directed-charge graph automorphisms of `template`.

    Args:
        template (Quiver): Unframed unitary slice template quiver.

    Returns:
        list[dict[int, int]]: Automorphism permutations `{t_u: perm(t_u)}`.
    """
    t_dir = _to_directed_charge_graph(template.graph)
    for u in t_dir.nodes():
        if isinstance(u, tuple) and len(u) > 0 and u[0] == "__hyperedge__":
            continue
        t_dir.nodes[u]["rank"] = template.graph.nodes[u]["data"].rank
    matcher = nx.isomorphism.DiGraphMatcher(
        t_dir,
        t_dir,
        node_match=lambda a, b: a.get("rank") == b.get("rank"),
        edge_match=lambda a, b: a.get("weight", 1) == b.get("weight", 1),
    )
    auts: list[dict[int, int]] = []
    for mp in matcher.isomorphisms_iter():
        clean = {
            int(k): int(v)
            for k, v in mp.items()
            if not (isinstance(k, tuple) and k and k[0] == "__hyperedge__")
        }
        auts.append(clean)
    return auts


def _flavor_coupling_seen_by_u(
    quiver: Quiver,
    u: int,
    v: int,
) -> int | None:
    """Return total flavor charge `c_{u <- v}` seen by `u` from `v`.

    Args:
        quiver (Quiver): Host unframed quiver.
        u (int): Receiving gauge node index.
        v (int): Neighbor gauge node index.

    Returns:
        int | None: Non-negative flavor coupling `sum(m_e * q_u)` on `(u, v)`,
        or `None` if negative/incompatible charges occur.
    """
    if not quiver.graph.has_edge(u, v):
        return 0
    w = quiver.graph.edges[u, v].get("weight", 1)
    chans = _unpack_edge_channels(w, u, v, False, False)
    tot = 0
    for m_e, q_u, q_v in chans:
        if m_e <= 0:
            continue
        if q_u <= 0 or q_v <= 0:
            return None
        tot += int(m_e) * int(q_u)
    return tot


def _quiver_has_nsl_bonds(quiver: Quiver) -> bool:
    """Check whether `quiver` carries any non-simply-laced `(p != q)` bond.

    Args:
        quiver (Quiver): Quiver to inspect.

    Returns:
        bool: `True` if any two-node edge has `q_u != 1` or `q_v != 1`.
    """
    for u, v, data in quiver.graph.edges(data=True):
        if u == v:
            continue
        nd_u = quiver.graph.nodes[u]["data"]
        nd_v = quiver.graph.nodes[v]["data"]
        for m_e, q_u, q_v in _unpack_edge_channels(
            data.get("weight", 1), u, v, nd_u.is_flavor, nd_v.is_flavor
        ):
            if m_e > 0 and (abs(q_u) != 1 or abs(q_v) != 1):
                return True
    return False


def _enumerate_deficit_bonds(
    rem_deficit: int,
    van_t_nodes: Sequence[int],
    tau_ranks: Sequence[int],
    allowed_ratios: Sequence[tuple[int, int]],
) -> list[tuple[tuple[int, int, int, int], ...]]:
    """Enumerate bond tuples `((t_idx, m_e, p_i, q_t), ...)` matching `rem`.

    Solves `rem_deficit = sum_{t in van_t_nodes} (m_e * p_i) * tau_ranks[t]`
    over non-negative edge multiplicities `m_e` and allowed lacing charge
    ratios `(p_i, q_t)`.

    Args:
        rem_deficit (int): Positive excess deficit on spectator node `i`.
        van_t_nodes (Sequence[int]): Vanished template node indices.
        tau_ranks (Sequence[int]): Template rank vector `tau`.
        allowed_ratios (Sequence[tuple[int, int]]): Allowed coprime `(p_i, q_t)`
            charge pairs on `(spectator_i, template_t)`.

    Returns:
        list[tuple[tuple[int, int, int, int], ...]]: Valid bond tuples for
        spectator node `i`.
    """
    results: list[tuple[tuple[int, int, int, int], ...]] = []

    def backtrack(
        pos: int,
        remaining: int,
        acc: list[tuple[int, int, int, int]],
    ) -> None:
        """Recursively assign bonds to `van_t_nodes[pos:]`.

        Args:
            pos (int): Current index in `van_t_nodes`.
            remaining (int): Remaining deficit to satisfy.
            acc (list[tuple[int, int, int, int]]): Partial bond list.
        """
        if remaining == 0:
            results.append(tuple(acc))
            return
        if pos >= len(van_t_nodes):
            return
        t_u = van_t_nodes[pos]
        t_rk = tau_ranks[t_u]
        # Option 0: no bond to t_u
        backtrack(pos + 1, remaining, acc)
        if t_rk > remaining:
            return
        max_c = remaining // t_rk
        for c_val in range(1, max_c + 1):
            for p_i, q_t in allowed_ratios:
                if c_val % p_i == 0:
                    m_e = c_val // p_i
                    acc.append((t_u, m_e, p_i, q_t))
                    backtrack(pos + 1, remaining - c_val * t_rk, acc)
                    acc.pop()

    backtrack(0, rem_deficit, [])
    return results


class QuiverAddition(BaseDeformer):
    """Engine for inverse Kraft--Procesi quiver addition on unitary quivers.

    Absorbs a `U(1)` rebalancing node of `self.quiver` (or starts from an empty
    quiver) and embeds an elementary slice template so that every gauge node in
    the parent quiver satisfies `excess >= 0`, `dim_cb` increases by
    `dim_cb(slice)`, and `QuiverSubtraction` on the resulting parent quiver
    recovers `self.quiver` up to graph isomorphism (`arXiv:2102.06190`,
    `arXiv:2109.07237`).
    """

    def __init__(
        self,
        quiver: Quiver | str,
        rebalancing_mode: str = "unitary",
        *,
        warn: bool = True,
    ) -> None:
        """Initialize `QuiverAddition` on a child unitary quiver.

        Args:
            quiver (Quiver | str): Child `Quiver` instance or quiver string.
            rebalancing_mode (str, optional): Rebalancing convention label.
                Defaults to `"unitary"`.
            warn (bool, optional): Whether to emit diagnostic warnings.
                Defaults to `True`.
        """
        coerced = _coerce_addition_quiver(quiver)
        super().__init__(coerced, rebalancing_mode=rebalancing_mode, warn=warn)

    def _prepare_working_quiver(
        self,
        rebalancing_node: int | None,
    ) -> tuple[Quiver, list[int]]:
        """Prepare unframed working child quiver and candidate `U(1)` nodes.

        Args:
            rebalancing_node (int | None): Optional target `U(1)` node index in
                `self.quiver`.

        Returns:
            tuple[Quiver, list[int]]: `(q_work, candidate_rebalancing_indices)`.

        Raises:
            TypeError: If `rebalancing_node` is not an integer or `None`.
            ValueError: If `self.quiver` touches hyperedges or
                `rebalancing_node` is invalid, flavor, self-looped, or not rank
                `1`.
        """
        if _get_quiver_hyperedges(self.quiver):
            raise ValueError(
                "QuiverAddition is not supported on quivers with multi-node "
                "hyperedges."
            )
        if self.quiver.n == 0:
            if rebalancing_node is not None:
                raise ValueError(
                    f"rebalancing_node={rebalancing_node} does not exist in "
                    "an empty quiver."
                )
            return Quiver([], []), []

        q_work, idx_map = self.quiver._prepare_for_deformation_with_map()
        if any(nd.is_flavor for nd in q_work.nodes):
            raise ValueError(
                "QuiverAddition requires an unframed or Crawley--Boevey "
                "unframeable unitary quiver."
            )

        if rebalancing_node is not None:
            r_raw = _require_int_not_bool(rebalancing_node, "rebalancing_node")
            if r_raw not in self.quiver.graph:
                raise ValueError(
                    f"rebalancing_node {r_raw} not found in quiver."
                )
            if self.quiver.graph.nodes[r_raw]["data"].is_flavor:
                raise ValueError(
                    f"rebalancing_node {r_raw} cannot be a flavor node."
                )
            r_mapped = idx_map[r_raw]
            r_nd = q_work.graph.nodes[r_mapped]["data"]
            if r_nd.rank != 1:
                raise ValueError(
                    f"rebalancing_node {r_raw} must be a U(1) gauge node, "
                    f"got {r_nd.label}."
                )
            if q_work.graph.has_edge(r_mapped, r_mapped):
                raise ValueError(
                    f"rebalancing_node {r_raw} cannot carry a self-loop."
                )
            return q_work, [r_mapped]

        reb_flagged: list[int] = []
        other_u1: list[int] = []
        for u in sorted(q_work.graph.nodes()):
            nd = q_work.graph.nodes[u]["data"]
            if nd.rank == 1 and not q_work.graph.has_edge(u, u):
                if nd.is_rebalancing:
                    reb_flagged.append(u)
                else:
                    other_u1.append(u)
        return q_work, reb_flagged + other_u1

    def _generate_parents_for_template(
        self,
        q_work: Quiver,
        r_candidates: Sequence[int],
        slice_label: str,
        tmpl: Quiver,
        is_kleinian: bool,
    ) -> list[Quiver]:
        """Construct and verify all non-isomorphic parent quivers for `tmpl`.

        Args:
            q_work (Quiver): Unframed working child quiver.
            r_candidates (Sequence[int]): Candidate `U(1)` rebalancing nodes.
            slice_label (str): Canonical slice name.
            tmpl (Quiver): Unframed slice template quiver.
            is_kleinian (bool): Whether `tmpl` is a multi-edge Kleinian `A_k`.

        Returns:
            list[Quiver]: Deduplicated verified parent `Quiver` instances.
        """
        from .subtraction import QuiverSubtraction

        if q_work.n == 0:
            q_cand = _strip_rebalancing_copy(tmpl)
            if q_cand.classify_quiver() not in ("Good", "Ugly"):
                return []
            matches = QuiverSubtraction(q_cand, warn=False).find_subtractions(
                templates=[(slice_label, tmpl)],
                include_kleinian=is_kleinian,
            )
            if any(
                m.result is not None and m.result.n == 0 for m in matches
            ):
                return [q_cand]
            return []

        if not r_candidates:
            return []

        target_cb = int(q_work.dim_cb) + int(tmpl.dim_cb)
        tau = [tmpl.graph.nodes[t]["data"].rank for t in range(tmpl.n)]
        t_excess = [
            int(tmpl.graph.nodes[t]["data"].excess_number)
            for t in range(tmpl.n)
        ]
        t_excess_set = set(t_excess)
        aut_t = _template_automorphisms(tmpl)
        tmpl_dir = _to_directed_charge_graph(tmpl.graph)
        work_has_nsl = _quiver_has_nsl_bonds(q_work)
        tmpl_has_nsl = _quiver_has_nsl_bonds(tmpl)

        scored_parents: list[tuple[tuple[int, int, int], Quiver]] = []
        seen_by_hash: dict[str, list[Quiver]] = {}

        def register_verified(
            q_cand: Quiver,
            overlap_size: int,
        ) -> None:
            """Verify `q_cand` with `QuiverSubtraction` and deduplicate.

            Args:
                q_cand (Quiver): Candidate parent quiver.
                overlap_size (int): Number of existing nodes `|A|` reused.
            """
            if int(q_cand.dim_cb) != target_cb:
                return
            _, _, comps = _compute_gauge_lacing_ratios(q_cand)
            if not all(c_ok for _, c_ok in comps):
                return
            if q_cand.classify_quiver() not in ("Good", "Ugly"):
                return

            wl_h = q_cand.get_wl_hash(include_rebalancing=False)
            for prev_q in seen_by_hash.get(wl_h, []):
                if q_cand.is_isomorphic(prev_q, include_rebalancing=False):
                    return

            sub_eng = QuiverSubtraction(q_cand, warn=False)
            t_matches = sub_eng.find_subtractions(
                templates=[(slice_label, tmpl)],
                include_kleinian=is_kleinian,
            )
            if not t_matches:
                return

            any_iso = False
            exact_reb = 0
            first_recovers = 0
            for idx_m, m_item in enumerate(t_matches):
                child_res = m_item.apply()
                if child_res is None:
                    continue
                if child_res.is_isomorphic(q_work, include_rebalancing=False):
                    any_iso = True
                    if idx_m == 0:
                        first_recovers = 1
                    if child_res.is_isomorphic(
                        q_work, include_rebalancing=True
                    ):
                        exact_reb = 1
            if not any_iso:
                return

            # Also check whether default catalog subtraction recovers q_work
            # first when subtracting by slice_label
            def_matches = sub_eng.find_subtractions(
                algebra=slice_label,
                include_kleinian=is_kleinian,
            )
            if def_matches:
                first_def = def_matches[0].apply()
                if first_def is not None and not first_def.is_isomorphic(
                    q_work, include_rebalancing=False
                ):
                    first_recovers = 0

            seen_by_hash.setdefault(wl_h, []).append(q_cand)
            scored_parents.append(
                ((exact_reb, first_recovers, overlap_size), q_cand)
            )

        for r_idx in r_candidates:
            s_surv = [u for u in sorted(q_work.graph.nodes()) if u != r_idx]
            if not s_surv:
                continue

            diff: dict[int, int] = {}
            valid_r = True
            for i_u in s_surv:
                d_val = _flavor_coupling_seen_by_u(q_work, i_u, r_idx)
                if d_val is None:
                    valid_r = False
                    break
                diff[i_u] = d_val
            if not valid_r:
                continue

            b_plus = [i_u for i_u in s_surv if diff[i_u] > 0]
            if not b_plus:
                continue
            u_zero = [i_u for i_u in s_surv if diff[i_u] == 0]

            # Valid components of U_zero eligible for inclusion in A
            u0_sub = q_work.graph.subgraph(u_zero)
            u0_comps: list[tuple[int, ...]] = []
            if 0 in t_excess_set:
                for comp in nx.connected_components(u0_sub):
                    if len(comp) <= tmpl.n and not any(
                        q_work.graph.has_edge(u, u) for u in comp
                    ):
                        u0_comps.append(tuple(sorted(comp)))

            eligible_b = [
                i_u
                for i_u in b_plus
                if diff[i_u] in t_excess_set
                and not q_work.graph.has_edge(i_u, i_u)
            ]

            candidate_a_sets: list[tuple[int, ...]] = []
            for r_b in range(min(len(eligible_b), tmpl.n) + 1):
                for b_comb in itertools.combinations(eligible_b, r_b):
                    max_rem_n = tmpl.n - r_b
                    for r_c in range(len(u0_comps) + 1):
                        for c_comb in itertools.combinations(u0_comps, r_c):
                            tot_c = sum(len(c) for c in c_comb)
                            if tot_c <= max_rem_n:
                                merged_a = tuple(
                                    sorted(
                                        list(b_comb)
                                        + [u for c in c_comb for u in c]
                                    )
                                )
                                candidate_a_sets.append(merged_a)

            for a_nodes in candidate_a_sets:
                a_set = set(a_nodes)
                # Enumerate partial embeddings phi_A: A_tmpl -> A
                partial_phis: list[dict[int, int]] = []
                if len(a_nodes) == 0:
                    partial_phis.append({})
                else:
                    a_sub_dir = _to_directed_charge_graph(
                        q_work.graph.subgraph(a_nodes)
                    )
                    seen_phi_orbits: set[tuple[tuple[int, int], ...]] = set()
                    for t_comb in itertools.combinations(
                        range(tmpl.n), len(a_nodes)
                    ):
                        if sorted(t_excess[t] for t in t_comb) != sorted(
                            diff[u] for u in a_nodes
                        ):
                            continue
                        t_sub_dir = tmpl_dir.subgraph(t_comb)
                        gm = nx.isomorphism.DiGraphMatcher(
                            t_sub_dir,
                            a_sub_dir,
                            edge_match=lambda e1, e2: (
                                e1.get("weight", 1) == e2.get("weight", 1)
                            ),
                        )
                        for mp in gm.isomorphisms_iter():
                            phi_a = {
                                int(t_k): int(q_v)
                                for t_k, q_v in mp.items()
                                if not (
                                    isinstance(t_k, tuple)
                                    and t_k
                                    and t_k[0] == "__hyperedge__"
                                )
                            }
                            if any(
                                diff[q_v] != t_excess[t_k]
                                for t_k, q_v in phi_a.items()
                            ):
                                continue
                            canon_phi = min(
                                tuple(
                                    sorted(
                                        (g_aut[t_k], q_v)
                                        for t_k, q_v in phi_a.items()
                                    )
                                )
                                for g_aut in aut_t
                            )
                            if canon_phi not in seen_phi_orbits:
                                seen_phi_orbits.add(canon_phi)
                                partial_phis.append(phi_a)

                for phi_a in partial_phis:
                    rem: dict[int, int] = {}
                    possible_rem = True
                    for i_u in s_surv:
                        if i_u in a_set:
                            continue
                        used_d = 0
                        for t_k, q_v in phi_a.items():
                            c_iq = _flavor_coupling_seen_by_u(
                                q_work, i_u, q_v
                            )
                            if c_iq is None:
                                possible_rem = False
                                break
                            used_d += c_iq * tau[t_k]
                        if not possible_rem or diff[i_u] - used_d < 0:
                            possible_rem = False
                            break
                        rem[i_u] = diff[i_u] - used_d
                    if not possible_rem:
                        continue

                    need_specs = [i_u for i_u, r_d in rem.items() if r_d > 0]
                    van_t = [t for t in range(tmpl.n) if t not in phi_a]
                    if need_specs and not van_t:
                        continue

                    use_nsl = work_has_nsl or tmpl_has_nsl
                    ratios: list[tuple[int, int]] = (
                        [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1)]
                        if use_nsl
                        else [(1, 1)]
                    )

                    per_spec_options: list[
                        list[tuple[tuple[int, int, int, int], ...]]
                    ] = []
                    feasible = True
                    for i_u in need_specs:
                        opts = _enumerate_deficit_bonds(
                            rem[i_u], van_t, tau, ratios
                        )
                        if not opts:
                            feasible = False
                            break
                        per_spec_options.append(opts)
                    if not feasible:
                        continue

                    stab_t = [
                        g_aut
                        for g_aut in aut_t
                        if all(g_aut[t_k] == t_k for t_k in phi_a)
                    ]
                    seen_assigns: set[
                        tuple[tuple[tuple[int, int, int, int], ...], ...]
                    ] = set()

                    iter_combos = (
                        itertools.product(*per_spec_options)
                        if per_spec_options
                        else [()]
                    )
                    for combo in iter_combos:
                        canon_combo = min(
                            tuple(
                                tuple(
                                    sorted(
                                        (g_aut[t_u], m_e, p_i, q_t)
                                        for t_u, m_e, p_i, q_t in sp_bonds
                                    )
                                )
                                for sp_bonds in combo
                            )
                            for g_aut in stab_t
                        )
                        if canon_combo in seen_assigns:
                            continue
                        seen_assigns.add(canon_combo)

                        # Build candidate parent quiver
                        surv_map = {
                            old_u: new_u
                            for new_u, old_u in enumerate(s_surv)
                        }
                        new_nodes: list[QuiverNode] = []
                        for old_u in s_surv:
                            orig_nd = q_work.graph.nodes[old_u]["data"]
                            new_nodes.append(
                                QuiverNode(
                                    rank=orig_nd.rank,
                                    algebra="U",
                                    is_flavor=False,
                                    is_rebalancing=orig_nd.is_rebalancing,
                                    decoration=orig_nd.decoration,
                                )
                            )

                        t_to_cand: dict[int, int] = {}
                        for t_k, old_q in phi_a.items():
                            c_idx = surv_map[old_q]
                            new_nodes[c_idx].rank += tau[t_k]
                            new_nodes[c_idx].is_rebalancing = False
                            t_to_cand[t_k] = c_idx
                        for t_v in van_t:
                            c_idx = len(new_nodes)
                            new_nodes.append(
                                QuiverNode(
                                    rank=tau[t_v],
                                    algebra="U",
                                    is_flavor=False,
                                    is_rebalancing=False,
                                )
                            )
                            t_to_cand[t_v] = c_idx

                        new_edges: list[tuple[int, int, Any]] = []
                        added_pairs: set[tuple[int, int]] = set()

                        # Existing edges among surviving nodes
                        for u_o, v_o, edata in q_work.graph.edges(data=True):
                            if u_o == r_idx or v_o == r_idx:
                                continue
                            cu, cv = surv_map[u_o], surv_map[v_o]
                            pair_e = (min(cu, cv), max(cu, cv))
                            new_edges.append(
                                (
                                    pair_e[0],
                                    pair_e[1],
                                    copy.deepcopy(edata.get("weight", 1)),
                                )
                            )
                            added_pairs.add(pair_e)

                        # Missing template edges incident to van_t
                        for tu, tv, tdata in tmpl.graph.edges(data=True):
                            cu, cv = t_to_cand[tu], t_to_cand[tv]
                            pair = (min(cu, cv), max(cu, cv))
                            if pair in added_pairs:
                                continue
                            w_t = tdata.get("weight", 1)
                            if (
                                (tu < tv and cu > cv) or (tu > tv and cu < cv)
                            ) and (
                                isinstance(w_t, tuple)
                                and len(w_t) == 3
                                and all(isinstance(x, int) for x in w_t)
                            ):
                                w_t = (w_t[0], w_t[2], w_t[1])
                            new_edges.append((pair[0], pair[1], w_t))
                            added_pairs.add(pair)

                        # New bonds between spectators and van_t
                        for i_u, sp_bonds in zip(
                            need_specs, combo, strict=True
                        ):
                            ci = surv_map[i_u]
                            for t_u, m_e, p_i, q_t in sp_bonds:
                                ct = t_to_cand[t_u]
                                w_new: Any = (
                                    m_e
                                    if (p_i == 1 and q_t == 1)
                                    else (
                                        (m_e, p_i, q_t)
                                        if ci < ct
                                        else (m_e, q_t, p_i)
                                    )
                                )
                                if ci < ct:
                                    new_edges.append((ci, ct, w_new))
                                else:
                                    new_edges.append((ct, ci, w_new))

                        q_cand = Quiver(new_nodes, new_edges)
                        register_verified(q_cand, len(a_nodes))

        scored_parents.sort(key=lambda item: item[0], reverse=True)
        return [q_p for _, q_p in scored_parents]

    def find_additions(
        self,
        slice_name: str | Sequence[str] | Quiver | None = None,
        *,
        rebalancing_node: int | None = None,
        rank_limit: int = 8,
        include_twisted: bool = False,
    ) -> list[tuple[str, Quiver]]:
        """Enumerate all valid inverse quiver additions on `self.quiver`.

        Args:
            slice_name (str | Sequence[str] | Quiver | None, optional): Target
                slice identifier(s) or template `Quiver`. When `None`, scans
                the elementary slice catalog (`A_k`, `a_k`, `b_k`, `c_k`,
                `d_k`, `e_{6,7,8}`, `f_4`, `g_2`) up to `rank_limit`. Defaults
                to `None`.
            rebalancing_node (int | None, optional): Specific `U(1)` gauge node
                index to absorb (`None` tests all `U(1)` gauge nodes). Defaults
                to `None`.
            rank_limit (int, optional): Maximum Cartan / Kleinian rank bound
                when `slice_name` is `None`. Defaults to `8`.
            include_twisted (bool, optional): If `True` and `slice_name` is
                `None`, also scan twisted affine slice templates. Defaults to
                `False`.

        Returns:
            list[tuple[str, Quiver]]: Verified `(slice_label, parent_quiver)`
            pairs.
        """
        q_work, r_candidates = self._prepare_working_quiver(rebalancing_node)
        catalog = _resolve_addition_catalog(
            slice_name, rank_limit, include_twisted=include_twisted
        )
        results: list[tuple[str, Quiver]] = []
        for s_lbl, tmpl, is_kl in catalog:
            parents = self._generate_parents_for_template(
                q_work, r_candidates, s_lbl, tmpl, is_kl
            )
            for p_q in parents:
                results.append((s_lbl, p_q))
        return results

    def add_slice(
        self,
        slice_name: str | Quiver,
        *,
        rebalancing_node: int | None = None,
        rank_limit: int = 8,
        return_all: bool = False,
    ) -> Quiver | list[Quiver]:
        """Add an elementary slice `slice_name` to `self.quiver`.

        Args:
            slice_name (str | Quiver): Target slice name (e.g. `"a2"`, `"d4"`,
                `"e6"`, `"A3"`) or template `Quiver`.
            rebalancing_node (int | None, optional): Specific `U(1)` gauge node
                index to absorb (`None` tests all `U(1)` gauge nodes). Defaults
                to `None`.
            rank_limit (int, optional): Rank limit forwarded to catalog
                resolution. Defaults to `8`.
            return_all (bool, optional): If `True`, return all non-isomorphic
                valid parent `Quiver` instances; if `False`, return the
                highest-priority parent `Quiver`. Defaults to `False`.

        Returns:
            Quiver | list[Quiver]: Single parent `Quiver` when
            `return_all=False`, or `list[Quiver]` when `return_all=True`.

        Raises:
            ValueError: If `return_all=False` and no valid inverse addition
                exists for `slice_name` on `self.quiver`.
        """
        pairs = self.find_additions(
            slice_name=slice_name,
            rebalancing_node=rebalancing_node,
            rank_limit=rank_limit,
        )
        quivers = [q_p for _, q_p in pairs]
        if return_all:
            return quivers
        if not quivers:
            raise ValueError(
                f"No valid inverse quiver addition for slice {slice_name!r} "
                "found on the given quiver."
            )
        return quivers[0]


def available_additions(
    quiver: Quiver | str,
    slice_name: str | Sequence[str] | None = None,
    *,
    rebalancing_node: int | None = None,
    rank_limit: int = 8,
) -> list[tuple[str, Quiver]]:
    """Return all valid inverse quiver additions on `quiver`.

    Args:
        quiver (Quiver | str): Child unitary quiver or quiver string.
        slice_name (str | Sequence[str] | None, optional): Optional slice name
            or list of slice names to test (`None` scans all elementary slices
            up to `rank_limit`). Defaults to `None`.
        rebalancing_node (int | None, optional): Specific `U(1)` gauge node
            index to absorb (`None` tests all `U(1)` gauge nodes). Defaults to
            `None`.
        rank_limit (int, optional): Maximum Cartan / Kleinian rank bound when
            `slice_name` is `None`. Defaults to `8`.

    Returns:
        list[tuple[str, Quiver]]: Verified `(slice_label, parent_quiver)`
        pairs whose Kraft--Procesi subtraction recovers `quiver`.
    """
    engine = QuiverAddition(quiver, warn=False)
    return engine.find_additions(
        slice_name=slice_name,
        rebalancing_node=rebalancing_node,
        rank_limit=rank_limit,
    )


def add_slice(
    quiver: Quiver | str,
    slice_name: str | Quiver,
    *,
    rebalancing_node: int | None = None,
    return_all: bool = False,
) -> Quiver | list[Quiver]:
    """Invert Kraft--Procesi subtraction by adding `slice_name` to `quiver`.

    Args:
        quiver (Quiver | str): Child unitary quiver or quiver string.
        slice_name (str | Quiver): Elementary slice name (e.g. `"a2"`, `"b3"`,
            `"d4"`, `"e6"`, `"f4"`, `"g2"`, `"A3"`) or template `Quiver`.
        rebalancing_node (int | None, optional): Specific `U(1)` gauge node
            index to absorb (`None` tests all `U(1)` gauge nodes). Defaults to
            `None`.
        return_all (bool, optional): If `True`, return all non-isomorphic
            parent `Quiver` instances; if `False`, return the primary parent
            `Quiver`. Defaults to `False`.

    Returns:
        Quiver | list[Quiver]: Verified parent `Quiver` (or `list[Quiver]` when
        `return_all=True`).

    Raises:
        ValueError: If `return_all=False` and no valid inverse addition exists.
    """
    engine = QuiverAddition(quiver, warn=False)
    return engine.add_slice(
        slice_name=slice_name,
        rebalancing_node=rebalancing_node,
        return_all=return_all,
    )


def _parse_coweight_spec(
    spec: Sequence[int] | str | None,
    rs: RootSpace,
    param_name: str,
) -> tuple[int, ...]:
    """Parse a coweight vector or symbolic shorthand in Dynkin basis.

    Args:
        spec (Sequence[int] | str | None): Sequence of `r` integer Dynkin
            labels, numeric string (e.g. `"[0, 2, 0]"` or `"0, 2, 0"`), or
            shorthand (`"0"`, `"zero"`, `"minimal"`, `"theta"`). `None`
            defaults to the zero coweight `(0, ..., 0)`.
        rs (RootSpace): Simple Lie algebra `RootSpace` of rank `r`.
        param_name (str): Parameter name for error diagnostics.

    Returns:
        tuple[int, ...]: Validated `r`-tuple of integer Dynkin labels.

    Raises:
        TypeError: If `spec` or any coordinate has an invalid type.
        ValueError: If the coordinate count does not match `rs.rank` or a
            string cannot be parsed.
    """
    r = rs.rank
    if spec is None:
        return (0,) * r

    if isinstance(spec, str):
        s = spec.strip()
        low = s.lower()
        if low in ("0", "zero", "trivial"):
            return (0,) * r
        if low in ("minimal", "min", "theta", "theta_v", "short_coroot"):
            bourbaki_comarks = list(
                kac_marks(rs.algebra, twist=1, dual=True)[1:]
            )
            if rs.slansky:
                perm = dynkin_bourbaki_to_slansky(
                    rs.algebra, tuple(range(r))
                )
                fin_v = [bourbaki_comarks[p] for p in perm]
            else:
                fin_v = bourbaki_comarks
            lam_vec = rs.cartan_matrix @ fin_v
            return tuple(int(x) for x in lam_vec.tolist())

        inner = s.strip("[]()")
        if "," in inner or " " in inner:
            tokens = [tok for tok in re.split(r"[,\s]+", inner) if tok]
            try:
                vals = tuple(int(tok) for tok in tokens)
            except ValueError as exc:
                raise ValueError(
                    f"Cannot parse {param_name}={spec!r} as integer coweight "
                    "Dynkin labels."
                ) from exc
        elif inner.isdigit() and len(inner) == r:
            vals = tuple(int(ch) for ch in inner)
        else:
            raise ValueError(
                f"Cannot parse {param_name}={spec!r} for rank-{r} algebra "
                f"{rs.algebra}."
            )
    elif isinstance(spec, Sequence) and not isinstance(
        spec, (bytes, bytearray)
    ):
        vals = tuple(
            _require_int_not_bool(x, f"{param_name} entry") for x in spec
        )
    else:
        raise TypeError(
            f"{param_name} must be a sequence of ints or str, "
            f"got {type(spec).__name__}."
        )

    if len(vals) != r:
        raise ValueError(
            f"{param_name} length {len(vals)} does not match rank {r} of "
            f"{rs.algebra}."
        )
    return vals


def affine_grassmannian_quiver(
    algebra: str | RootSpace,
    coweight_top: Sequence[int] | str,
    coweight_bottom: Sequence[int] | str | None = None,
    *,
    unframed: bool = False,
    slansky: bool = False,
    allow_generalized: bool = False,
) -> Quiver:
    """Build the BFN magnetic quiver for the affine Grassmannian slice.

    Constructs the 3d N=4 unitary magnetic quiver whose Coulomb branch is the
    affine Grassmannian transverse slice `W_mu^lambda` of simple Lie algebra
    `algebra` (`A_r`, `B_r`, `C_r`, `D_r`, `E_{6,7,8}`, `F_4`, `G_2`) for
    coweights `lambda = coweight_top` and `mu = coweight_bottom` expressed in
    fundamental coweight Dynkin labels (`arXiv:2102.06190`, Section 3.1):

    * Flavor framing vector: `N = lambda` (`[U(lambda_i)]` attached to Dynkin
      node `i`).
    * Gauge rank vector: `v = C_g^{-1} (lambda - mu)` solved exactly over the
      rationals, requiring `v_i in Z_{>= 0}` (so `lambda - mu` lies in the
      non-negative coroot cone and `dim_cb == sum(v) == <rho, lambda - mu>`).
    * Node excess on active gauge nodes: `excess_i = lambda_i - (C_g v)_i =
      mu_i`.

    Args:
        algebra (str | RootSpace): Simple Lie algebra identifier (`"A3"`,
            `"B3"`, `"C3"`, `"D4"`, `"E6"`, `"E7"`, `"E8"`, `"F4"`, `"G2"`, or
            physics group string such as `"SU(4)"`, `"SO(7)"`, `"USp(6)"`) or
            `RootSpace` instance.
        coweight_top (Sequence[int] | str): Top coweight `lambda` in
            fundamental coweight Dynkin labels (or `"minimal"` for the minimal
            nilpotent orbit short dominant coroot).
        coweight_bottom (Sequence[int] | str | None, optional): Bottom coweight
            `mu` in fundamental coweight Dynkin labels. Defaults to `None`
            (`(0, ..., 0)`).
        unframed (bool, optional): If `True`, apply Crawley--Boevey unframing
            via `.unframe()`; if `False`, return the framed BFN Dynkin quiver.
            Defaults to `False`.
        slansky (bool, optional): If `True`, interpret `coweight_top` and
            `coweight_bottom` in Slansky Dynkin numbering instead of Bourbaki
            numbering. Defaults to `False`.
        allow_generalized (bool, optional): If `True`, permit non-dominant
            coweights (`lambda_i < 0` with `lambda_i == 0` or `mu_i < 0`) for
            generalized BFN slices (`arXiv:1604.03625`); if `False`, require
            dominant `lambda_i >= 0` and `mu_i >= 0`. Defaults to `False`.

    Returns:
        Quiver: Framed (or unframed when `unframed=True`) BFN magnetic quiver.

    Raises:
        ValueError: If `algebra` is not a simple Lie algebra, coweight lengths
            mismatch `rank(algebra)`, coweights violate dominance when
            `allow_generalized=False`, or `coweight_top - coweight_bottom` does
            not lie in the non-negative coroot cone.
    """
    rs = RootSpace(algebra, slansky=slansky)
    if " + " in rs.algebra or rs.algebra in ("A0", "U1", "D2"):
        raise ValueError(
            "affine_grassmannian_quiver requires a simple Lie algebra of "
            f"rank >= 1, got {rs.algebra!r}."
        )

    r = rs.rank
    lam = _parse_coweight_spec(coweight_top, rs, "coweight_top")
    mu = _parse_coweight_spec(coweight_bottom, rs, "coweight_bottom")

    if not allow_generalized:
        if any(x < 0 for x in lam):
            raise ValueError(
                f"coweight_top={list(lam)} is not dominant; all Dynkin labels "
                "must be >= 0."
            )
        if any(x < 0 for x in mu):
            raise ValueError(
                f"coweight_bottom={list(mu)} is not dominant; all Dynkin "
                "labels must be >= 0 (pass allow_generalized=True for "
                "generalized BFN slices)."
            )
    elif any(x < 0 for x in lam):
        raise ValueError(
            f"coweight_top={list(lam)} cannot have negative framing ranks."
        )

    c_mat = sp.Matrix(rs.cartan_matrix.tolist())
    diff_vec = sp.Matrix([lam[i] - mu[i] for i in range(r)])
    v_sol = c_mat.LUsolve(diff_vec)

    v_ranks: list[int] = []
    for idx in range(r):
        val = v_sol[idx]
        if not val.is_integer:
            raise ValueError(
                f"coweight_top - coweight_bottom = "
                f"{[lam[i] - mu[i] for i in range(r)]} is not in the coroot "
                f"lattice of {rs.algebra} (non-integral coordinate "
                f"v[{idx}] = {val})."
            )
        iv = int(val)
        if iv < 0:
            raise ValueError(
                f"coweight_top - coweight_bottom = "
                f"{[lam[i] - mu[i] for i in range(r)]} is not in the "
                f"non-negative coroot cone of {rs.algebra} "
                f"(v[{idx}] = {iv} < 0)."
            )
        v_ranks.append(iv)

    active_ids = [i for i in range(r) if v_ranks[i] > 0]
    if not active_ids:
        return Quiver([], [])

    id_map = {old_i: new_i for new_i, old_i in enumerate(active_ids)}
    nodes: list[QuiverNode] = [
        QuiverNode(rank=v_ranks[old_i], algebra="U", is_flavor=False)
        for old_i in active_ids
    ]
    edges: list[tuple[int, int, int | tuple[int, int, int]]] = []

    cartan = rs.cartan_matrix
    for pos_a, i_old in enumerate(active_ids):
        for j_old in active_ids[pos_a + 1 :]:
            cij = int(cartan[i_old, j_old])
            cji = int(cartan[j_old, i_old])
            if cij == 0 and cji == 0:
                continue
            p = -cij
            q_c = -cji
            w_edge: int | tuple[int, int, int] = (
                1 if (p == 1 and q_c == 1) else (1, p, q_c)
            )
            edges.append((id_map[i_old], id_map[j_old], w_edge))

    for old_i in active_ids:
        if lam[old_i] > 0:
            fl_idx = len(nodes)
            nodes.append(
                QuiverNode(rank=lam[old_i], algebra="U", is_flavor=True)
            )
            edges.append((id_map[old_i], fl_idx, 1))

    q_framed = Quiver(nodes, edges)
    if unframed:
        return q_framed.unframe()
    return q_framed
