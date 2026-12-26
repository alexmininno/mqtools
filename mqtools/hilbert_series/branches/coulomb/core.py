"""Core orchestration routines for Coulomb branch Hilbert series.

Provides entry points for computing unrefined and refined Coulomb branch
Hilbert series and wreathed discrete quotient averages for 3d N=4 quivers.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np
import sympy as sp

from ....physics import _get_quiver_hyperedges, _has_collective_zero_monopole
from ....utils import _emit_user_warning
from ...result import SeriesResult
from ...utils.factorization import (
    _decompose_branches_graph,
    _get_best_cut_vertex_graph,
    _make_branch_subgraph,
)
from ...utils.utils import (
    _validate_hs_order,
    _with_quiver_hs_kwargs,
    free_hypers_hilbert_series,
)
from .evaluation import (
    _average_twisted_hs,
    _evaluate_hs_coulomb,
    _expand_dg_generators,
    _extract_refined_deg_buckets,
    _normalize_baryonic_flux,
    _normalize_discrete_gauging,
    _normalize_lattice_constraints,
    _project_and_dress_lattice_constraints,
    _resolve_active_baryonic_pack_set,
    _resolve_refined_set,
    _warn_quiver_quality,
)
from .hall_littlewood import (
    _recognize_hl_tail,
    _should_collapse_hl_tail,
    _try_evaluate_mode_b_coulomb_hs,
)
from .numba_compute import _configure_numba_threads, _validate_max_mem_gb
from .utils import (
    _resolve_cyclic_flux_cosets,
    _resolve_half_integer_coset,
    _resolve_half_integer_cosets,
    _select_decoupling_nodes_per_component,
    _validate_exceptional_ad_dirac_quantization,
)


if TYPE_CHECKING:
    from mqtools.quiver import Quiver
    from mqtools.union import QuiverUnion


def _has_intrinsic_cyclic_quotient(quiver: Any) -> bool:
    """Return whether `quiver` has any gauge node with intrinsic `Z_k` quotient.

    Args:
        quiver (Any): Quiver graph representation.

    Returns:
        bool: `True` if any gauge node carries `cyclic_quotient_order > 1` or
        an intrinsic cyclic center-quotient `global_form` (`"PSU"`, `"SU/Z{d}"`,
        or `"U/Z{k}"`).
    """
    for u_id in quiver.graph.nodes():
        nd = quiver.graph.nodes[u_id].get("data")
        if nd is None or getattr(nd, "is_flavor", False):
            continue
        if int(getattr(nd, "cyclic_quotient_order", 1) or 1) > 1:
            return True
        gf = getattr(nd, "global_form", None)
        if isinstance(gf, str):
            gf_up = gf.strip().upper()
            if (
                gf_up == "PSU"
                or "/Z" in gf_up
                or (
                    getattr(nd, "algebra", "U") in ("SU", "U")
                    and gf_up.startswith("Z")
                )
            ):
                return True
    return False


def _combine_flux_series(
    hs_int: list | sp.Expr,
    hs_half: list | sp.Expr,
    as_list: bool,
    refined: bool,
) -> list | sp.Expr:
    """Combines integer and half-integer flux sector Hilbert series.

    For orthosymplectic quivers, integer and half-integer magnetic fluxes
    contribute respectively to integer and half-integer powers of t. When
    `refined=True`, the half-integer sector is weighted by the discrete
    Z2 magnetic flux parity fugacity `w`. When `refined=False`, `w = 1`.

    Args:
        hs_int (list | sp.Expr): Series from integer flux sector.
        hs_half (list | sp.Expr): Series from half-integer flux sector.
        as_list (bool): Whether the inputs/outputs are coefficient lists.
        refined (bool): Whether discrete fugacity `w` is preserved.

    Returns:
        list | sp.Expr: Unified series.
    """
    if as_list:
        max_len = max(len(hs_int), len(hs_half))
        pad_int = list(hs_int) + [0] * (max_len - len(hs_int))
        pad_half = list(hs_half) + [0] * (max_len - len(hs_half))
        if refined:
            w = sp.Symbol("w", positive=True)
            return [
                sp.expand(sp.sympify(a) + sp.sympify(b) * w)
                for a, b in zip(pad_int, pad_half, strict=False)
            ]
        else:
            return [
                int(a) + int(b)
                if (
                    isinstance(a, (int, np.integer))
                    and isinstance(b, (int, np.integer))
                )
                else sp.expand(sp.sympify(a) + sp.sympify(b))
                for a, b in zip(pad_int, pad_half, strict=False)
            ]
    else:
        if refined:
            w = sp.Symbol("w", positive=True)
            return sp.expand(hs_int + w * hs_half)
        else:
            return sp.expand(hs_int + hs_half)


def _sum_coset_sectors(
    sectors: Sequence[list[Any] | sp.Expr],
    as_list: bool,
    order_2x: int,
) -> list[Any] | sp.Expr:
    """Sum multiple non-empty half-integer coset sector Hilbert series.

    Args:
        sectors (Sequence[list[Any] | sp.Expr]): Evaluated coset sector series.
        as_list (bool): Whether inputs and outputs are coefficient lists.
        order_2x (int): Truncation length `2 * order` for zero padding.

    Returns:
        list[Any] | sp.Expr: Sum across all supplied coset sectors.
    """
    if not sectors:
        return [0] * (order_2x + 1) if as_list else sp.Integer(0)
    if len(sectors) == 1:
        return sectors[0]
    if as_list and all(isinstance(s, list) for s in sectors):
        max_len = max((len(s) for s in sectors), default=order_2x + 1)
        padded = [list(s) + [0] * (max_len - len(s)) for s in sectors]
        out: list[Any] = []
        for vals in zip(*padded, strict=False):
            if all(isinstance(v, (int, np.integer)) for v in vals):
                out.append(sum(int(v) for v in vals))
            else:
                out.append(sp.expand(sp.Add(*(sp.sympify(v) for v in vals))))
        return out
    return sp.expand(sp.Add(*(sp.sympify(s) for s in sectors)))


def _warn_if_unexpected_c0(
    quiver: Quiver,
    res: Any,
    *,
    warn: bool,
    stacklevel: int = 3,
) -> None:
    """Emit a post-evaluation warning if a 'Good' quiver yields c_0 > 1.

    Args:
        quiver (Quiver): Quiver graph representation.
        res (Any): Raw coefficient list or symbolic Coulomb branch series.
        warn (bool): Whether diagnostic warnings are enabled.
        stacklevel (int, optional): Caller stack offset forwarded to
            `_emit_user_warning`. Defaults to `3`.
    """
    if not warn:
        return

    c0_val = 0.0
    if isinstance(res, list):
        if not res:
            return
        item0 = res[0]
        if isinstance(item0, (int, np.integer)):
            c0_val = float(int(item0))
        else:
            e0 = sp.sympify(item0)
            if e0.free_symbols:
                e0 = e0.subs(dict.fromkeys(e0.free_symbols, 1))
            if e0.is_number:
                c0_val = float(e0)
    elif isinstance(res, sp.Basic):
        t_syms = [s for s in res.free_symbols if s.name == "t"]
        if not t_syms:
            e0 = res
            if e0.free_symbols:
                e0 = e0.subs(dict.fromkeys(e0.free_symbols, 1))
            if e0.is_number:
                c0_val = float(e0)
        else:
            t_set = set(t_syms)
            c0_sum = sp.Integer(0)
            for term in sp.Add.make_args(res):
                p_d = term.as_powers_dict()
                if any(p_d.get(ts, 0) != 0 for ts in t_set):
                    continue
                if t_set & term.free_symbols:
                    for sub_t in sp.Add.make_args(sp.expand(term)):
                        sp_d = sub_t.as_powers_dict()
                        if not any(sp_d.get(ts, 0) != 0 for ts in t_set):
                            c0_sum += sub_t
                else:
                    c0_sum += term
            if c0_sum != 0:
                if c0_sum.free_symbols:
                    c0_sum = c0_sum.subs(dict.fromkeys(c0_sum.free_symbols, 1))
                if c0_sum.is_number:
                    c0_val = float(c0_sum)

    if c0_val <= 1.0:
        return

    try:
        quality = quiver.classify_quiver()
    except AttributeError:
        return

    if quality == "Good" and not _has_collective_zero_monopole(quiver):
        _emit_user_warning(
            "Quiver contains gauge-nontrivial Delta=0 monopoles "
            "(monopole sum has c_0 > 1). Proceeding...",
            warn=warn,
            stacklevel=stacklevel,
        )


def _validate_coulomb_method_and_refined(method: Any, refined: Any) -> None:
    """Validate `method` and string `refined` selectors on the Coulomb branch.

    Args:
        method (Any): Requested Coulomb branch evaluation strategy.
        refined (Any): Requested refinement selector (`bool`, sequence/set of
            node indices, `'w'`, or `None`).

    Raises:
        ValueError: If `method` is not `'auto'`, `'monopole'`, or
            `'hall_littlewood'`, or if `refined` is a string other than `'w'`.
    """
    if not isinstance(method, str) or method not in (
        "auto",
        "monopole",
        "hall_littlewood",
    ):
        raise ValueError(
            "method must be 'auto', 'monopole', or 'hall_littlewood', "
            f"got {method!r}."
        )
    if isinstance(refined, str) and refined != "w":
        raise ValueError(
            f"Invalid string refined={refined!r}; expected True, False, "
            "a collection of node indices, or 'w'."
        )


def _inspect_hl_continuous_refinement(
    quiver: Any,
    method: str,
    eff_refined: Any,
    unrefine_nodes: Sequence[int] | int | None,
    fugacities: dict[Any, Any] | Sequence[Any] | None,
    max_flux: int | dict[int, int] | None,
    *,
    cc_nodes: set[int] | None = None,
    baryonic_nodes: set[int] | None = None,
    has_constraints: bool = False,
) -> tuple[bool, set[int]]:
    """Detect active continuous Hall--Littlewood tail fugacities on `quiver`.

    Args:
        quiver (Any): Quiver graph representation.
        method (str): Coulomb evaluation method (`'auto'`, `'monopole'`, or
            `'hall_littlewood'`).
        eff_refined (Any): Effective refinement selector.
        unrefine_nodes (Sequence[int] | int | None): Excluded node indices.
        fugacities (dict[Any, Any] | Sequence[Any] | None): Custom fugacity
            mapping or sequence.
        max_flux (int | dict[int, int] | None): Optional flux cutoff.
        cc_nodes (set[int] | None, optional): Charge-conjugated node set.
            Defaults to `None`.
        baryonic_nodes (set[int] | None, optional): Nodes carrying baryonic
            flux constraints or summation. Defaults to `None`.
        has_constraints (bool, optional): Whether linear lattice constraints
            are active. Defaults to `False`.

    Returns:
        tuple[bool, set[int]]: Pair `(has_hl_cont_ref,
        hl_refined_unitary_nodes)` indicating whether at least one recognized
        collapsible `T_rho[G]` tail retains continuous fugacities and which
        unitary gauge nodes belong to such collapsed `SU` tails.
    """
    if (
        has_constraints
        or method == "monopole"
        or not bool(eff_refined)
        or eff_refined == "w"
    ):
        return (False, set())

    all_non_flavor = {
        int(u)
        for u in quiver.graph.nodes()
        if not getattr(quiver.graph.nodes[u]["data"], "is_flavor", False)
    }
    if eff_refined is True:
        req_nodes = set(all_non_flavor)
    elif isinstance(eff_refined, (Sequence, set, frozenset)) and not isinstance(
        eff_refined, (str, bytes)
    ):
        req_nodes = {int(u) for u in eff_refined} & all_non_flavor
    else:
        return (False, set())

    if unrefine_nodes is not None:
        if isinstance(unrefine_nodes, (int, np.integer)) and not isinstance(
            unrefine_nodes, bool
        ):
            req_nodes.discard(int(unrefine_nodes))
        else:
            req_nodes -= {int(u) for u in unrefine_nodes}

    str_unit_fugs: set[str] = set()
    if isinstance(fugacities, dict):
        for k, v in fugacities.items():
            if v == 1 or v == "1" or v is False:
                if isinstance(k, (int, np.integer)) and not isinstance(
                    k, bool
                ):
                    req_nodes.discard(int(k))
                elif isinstance(k, str):
                    str_unit_fugs.add(k.strip())

    if not req_nodes:
        return (False, set())

    cv = _get_best_cut_vertex_graph(quiver)
    if cv is None:
        return (False, set())

    has_hl_cont_ref = False
    hl_refined_unitary_nodes: set[int] = set()
    for b in _decompose_branches_graph(quiver, cv):
        sp_b = _recognize_hl_tail(
            quiver,
            b,
            cv,
            cc_nodes=cc_nodes,
            baryonic_nodes=baryonic_nodes,
        )
        if sp_b is None:
            continue
        if max_flux is not None and method == "auto" and not sp_b.is_bad:
            continue
        if not _should_collapse_hl_tail(
            sp_b, method, is_refined=True, omega_only=False
        ):
            continue
        if sp_b.family == "SU":
            u_hit = {
                u
                for u in (set(sp_b.path_head_to_leaf) & req_nodes)
                if f"z{u}" not in str_unit_fugs
                and f"z_{u}" not in str_unit_fugs
            }
            if u_hit:
                has_hl_cont_ref = True
                hl_refined_unitary_nodes |= u_hit
        elif sp_b.centralizer_rank > 0:
            head_u = int(sp_b.path_head_to_leaf[0])
            r_c = int(sp_b.centralizer_rank)
            all_x_unit = (
                (f"x{head_u}" in str_unit_fugs)
                if r_c == 1
                else all(
                    f"x{head_u}_{a}" in str_unit_fugs
                    for a in range(1, r_c + 1)
                )
            )
            if not all_x_unit and any(
                u in req_nodes for u in sp_b.path_head_to_leaf
            ):
                has_hl_cont_ref = True

    return (has_hl_cont_ref, hl_refined_unitary_nodes)


def _postprocess_coulomb_result(
    quiver: Quiver,
    res: list[Any] | sp.Expr,
    order: int | float | None,
    as_list: bool,
    eff_refined: bool | Sequence[int] | set[int] | str,
    unrefine_nodes: Sequence[int] | int | None,
    fugacities: dict[Any, Any] | Sequence[Any] | None,
    double_charge: bool,
    branch: str,
    has_ortho: bool,
    baryonic_flux: Any = None,
) -> list[Any] | SeriesResult:
    """Wrap Coulomb branch output in SeriesResult and apply fugacities.

    Args:
        quiver (Quiver): Quiver object for which the Coulomb branch series was
            computed.
        res (list[Any] | sp.Expr): Raw coefficient list or symbolic rational
            expression returned by the Coulomb branch evaluator.
        order (int | float | None): Maximum monopole scaling dimension for
            series truncation (defaults to `10` when `None`).
        as_list (bool): If `True`, returns the raw list of series
            coefficients.
        eff_refined (bool | Sequence[int] | set[int]): Effective refinement
            flag or collection of refined gauge node indices.
        unrefine_nodes (Sequence[int] | int | None): Node index or sequence of
            node indices whose topological fugacities are specialized to 1.
        fugacities (dict[Any, Any] | Sequence[Any] | None): Custom topological
            fugacity mapping or sequence.
        double_charge (bool): Whether exponents of `t` use the doubled
            U(1)_R charge convention `2*Delta`.
        branch (str): Moduli space branch identifier passed to
            `SeriesResult`.
        has_ortho (bool): Whether the quiver contains orthosymplectic gauge or
            flavor nodes.
        baryonic_flux (Any, optional): Baryonic `U(1)_B` flux specification on
            `"SU"` gauge nodes. Defaults to `None`.

    Returns:
        list[Any] | SeriesResult: Raw coefficient list when `as_list` is
        `True`, or a wrapped `SeriesResult` instance otherwise.
    """
    k_ft = int(getattr(quiver, "free_twisted_hypers", 0))
    q_ft = getattr(quiver, "free_twisted_hypers_quotient", None)
    was_list = isinstance(res, list)
    if as_list and was_list and fugacities is None and k_ft == 0:
        return res

    _, b_sum_nodes = _normalize_baryonic_flux(quiver, baryonic_flux)
    b_pack = _resolve_active_baryonic_pack_set(
        b_sum_nodes, unrefine_nodes, fugacities
    )

    node_fugacities: dict[int, tuple[sp.Symbol, ...]] = {}
    free_by_name = (
        {s.name: s for s in res.free_symbols}
        if isinstance(res, sp.Basic)
        else {}
    )
    if not has_ortho:
        refined_set = _resolve_refined_set(quiver, eff_refined, unrefine_nodes)
        for n in sorted(refined_set):
            if f"z{n}" in free_by_name:
                node_fugacities[n] = (free_by_name[f"z{n}"],)
            elif f"z_{n}" in free_by_name:
                node_fugacities[n] = (free_by_name[f"z_{n}"],)
            elif not free_by_name:
                node_fugacities[n] = (sp.Symbol(f"z{n}", positive=True),)
    else:
        for n in sorted(quiver.graph.nodes()):
            nd_n = quiver.graph.nodes[n].get("data")
            if (
                nd_n is not None
                and not getattr(nd_n, "is_flavor", False)
                and getattr(nd_n, "algebra", "U") == "U"
            ):
                if f"z{n}" in free_by_name:
                    node_fugacities[int(n)] = (free_by_name[f"z{n}"],)
                elif f"z_{n}" in free_by_name:
                    node_fugacities[int(n)] = (free_by_name[f"z_{n}"],)
        hl_x_groups: dict[int, list[tuple[int, sp.Symbol]]] = {}
        for s_name, s_obj in free_by_name.items():
            m_x = re.match(r"^x(\d+)(?:_(\d+))?$", s_name)
            if m_x is not None:
                head_u = int(m_x.group(1))
                if head_u in quiver.graph:
                    idx_a = int(m_x.group(2) or 1)
                    hl_x_groups.setdefault(head_u, []).append((idx_a, s_obj))
        for head_u, pairs_u in sorted(hl_x_groups.items()):
            pairs_u.sort(key=lambda item: item[0])
            node_fugacities[head_u] = tuple(s for _, s in pairs_u)
    for n in sorted(b_pack):
        if f"b{n}" in free_by_name:
            node_fugacities[n] = (free_by_name[f"b{n}"],)
        elif f"b_{n}" in free_by_name:
            node_fugacities[n] = (free_by_name[f"b_{n}"],)
        else:
            node_fugacities[n] = (sp.Symbol(f"b{n}", positive=True),)

    sub_dict: dict[Any, Any] = {}
    if fugacities is not None:
        if isinstance(fugacities, dict):
            for k, v in fugacities.items():
                if (
                    isinstance(k, (int, np.integer))
                    and not isinstance(k, bool)
                    and int(k) in quiver.graph
                    and getattr(
                        quiver.graph.nodes[int(k)]["data"], "algebra", "U"
                    )
                    in ("SO", "USp")
                ):
                    k_int = int(k)
                    cur_x = node_fugacities.get(k_int, ())
                    if (
                        isinstance(v, (list, tuple))
                        and len(cur_x) >= 2
                        and len(v) == len(cur_x)
                    ):
                        v_syms = [
                            sp.Integer(1)
                            if (vi is False or vi == "1")
                            else (
                                sp.Symbol(vi, positive=True)
                                if isinstance(vi, str)
                                else sp.sympify(vi)
                            )
                            for vi in v
                        ]
                        for old_s, vi_s in zip(cur_x, v_syms, strict=False):
                            sub_dict[
                                sp.Symbol(old_s.name, positive=True)
                            ] = vi_s
                            sub_dict[sp.Symbol(old_s.name)] = vi_s
                            sub_dict[old_s] = vi_s
                        kept_x = tuple(
                            s for s in v_syms if isinstance(s, sp.Symbol)
                        )
                        if kept_x:
                            node_fugacities[k_int] = kept_x
                        else:
                            node_fugacities.pop(k_int, None)
                        continue

                if v is False or v == "1":
                    v_sym: Any = sp.Integer(1)
                elif isinstance(v, str):
                    v_sym = sp.Symbol(v, positive=True)
                elif isinstance(v, (list, tuple)) and len(v) == 1:
                    v_sym = (
                        sp.Symbol(v[0], positive=True)
                        if isinstance(v[0], str)
                        else sp.sympify(v[0])
                    )
                else:
                    v_sym = sp.sympify(v)

                if isinstance(k, (int, np.integer)) and not isinstance(k, bool):
                    k_int = int(k)
                    alg_k = (
                        getattr(
                            quiver.graph.nodes[k_int]["data"], "algebra", "U"
                        )
                        if k_int in quiver.graph
                        else "U"
                    )
                    if alg_k in ("SO", "USp"):
                        cur_x = node_fugacities.get(k_int, ())
                        if v_sym == 1 and len(cur_x) >= 2:
                            for old_s in cur_x:
                                sub_dict[
                                    sp.Symbol(old_s.name, positive=True)
                                ] = sp.Integer(1)
                                sub_dict[sp.Symbol(old_s.name)] = sp.Integer(1)
                                sub_dict[old_s] = sp.Integer(1)
                            node_fugacities.pop(k_int, None)
                        elif len(cur_x) <= 1:
                            names_x = {f"x{k_int}"} | {s.name for s in cur_x}
                            for nm in names_x:
                                sub_dict[sp.Symbol(nm, positive=True)] = v_sym
                                sub_dict[sp.Symbol(nm)] = v_sym
                            if isinstance(v_sym, sp.Symbol):
                                node_fugacities[k_int] = (v_sym,)
                            elif v_sym == 1:
                                node_fugacities.pop(k_int, None)
                        continue
                    is_su_k = alg_k == "SU"
                    names_k = (
                        (f"b{k_int}", f"b_{k_int}")
                        if is_su_k
                        else (f"z{k_int}", f"z_{k_int}")
                    )
                    for nm in names_k:
                        sub_dict[sp.Symbol(nm, positive=True)] = v_sym
                        sub_dict[sp.Symbol(nm)] = v_sym
                    if isinstance(v_sym, sp.Symbol):
                        node_fugacities[k_int] = (v_sym,)
                    elif v_sym == 1:
                        node_fugacities.pop(k_int, None)
                elif isinstance(k, str):
                    sub_dict[sp.Symbol(k, positive=True)] = v_sym
                    sub_dict[sp.Symbol(k)] = v_sym
                    if k.startswith("z_") and k[2:].isdigit():
                        idx_k = int(k[2:])
                        sub_dict[sp.Symbol(f"z{idx_k}", positive=True)] = v_sym
                        sub_dict[sp.Symbol(f"z{idx_k}")] = v_sym
                        if isinstance(v_sym, sp.Symbol):
                            node_fugacities[idx_k] = (v_sym,)
                    elif k.startswith("z") and k[1:].isdigit():
                        idx_k = int(k[1:])
                        sub_dict[sp.Symbol(f"z_{idx_k}", positive=True)] = v_sym
                        sub_dict[sp.Symbol(f"z_{idx_k}")] = v_sym
                        if isinstance(v_sym, sp.Symbol):
                            node_fugacities[idx_k] = (v_sym,)
                    elif k.startswith("b_") and k[2:].isdigit():
                        idx_k = int(k[2:])
                        sub_dict[sp.Symbol(f"b{idx_k}", positive=True)] = v_sym
                        sub_dict[sp.Symbol(f"b{idx_k}")] = v_sym
                        if isinstance(v_sym, sp.Symbol):
                            node_fugacities[idx_k] = (v_sym,)
                        elif v_sym == 1:
                            node_fugacities.pop(idx_k, None)
                    elif k.startswith("b") and k[1:].isdigit():
                        idx_k = int(k[1:])
                        sub_dict[sp.Symbol(f"b_{idx_k}", positive=True)] = v_sym
                        sub_dict[sp.Symbol(f"b_{idx_k}")] = v_sym
                        if isinstance(v_sym, sp.Symbol):
                            node_fugacities[idx_k] = (v_sym,)
                        elif v_sym == 1:
                            node_fugacities.pop(idx_k, None)
                    elif k.startswith("x"):
                        m_xk = re.match(r"^x(\d+)(?:_(\d+))?$", k)
                        if m_xk is not None:
                            hk = int(m_xk.group(1))
                            if hk in node_fugacities:
                                upd = tuple(
                                    v_sym if s.name == k else s
                                    for s in node_fugacities[hk]
                                )
                                kept = tuple(
                                    s for s in upd if isinstance(s, sp.Symbol)
                                )
                                if kept:
                                    node_fugacities[hk] = kept
                                else:
                                    node_fugacities.pop(hk, None)
                            elif hk in quiver.graph and isinstance(
                                v_sym, sp.Symbol
                            ):
                                node_fugacities[hk] = (v_sym,)
                elif isinstance(k, sp.Basic):
                    sub_dict[k] = v_sym
        elif isinstance(fugacities, (list, tuple, str)):
            if isinstance(fugacities, str):
                fugacities = [
                    tok.strip()
                    for tok in re.split(r"[,\s]+", fugacities.strip())
                    if tok.strip()
                ]
            if (
                has_ortho
                and len(fugacities) >= 1
                and ("w" in free_by_name or not node_fugacities)
            ):
                v0 = fugacities[0]
                v_sym = (
                    sp.Symbol(v0, positive=True)
                    if isinstance(v0, str)
                    else sp.sympify(v0)
                )
                sub_dict[sp.Symbol("w", positive=True)] = v_sym
                sub_dict[sp.Symbol("w")] = v_sym
            else:
                flat_targets = [
                    (n_idx, s_i)
                    for n_idx in sorted(node_fugacities.keys())
                    for s_i in node_fugacities[n_idx]
                ]
                new_nf_map: dict[int, list[sp.Symbol]] = {
                    n_idx: list(syms)
                    for n_idx, syms in node_fugacities.items()
                }
                for (n_idx, old_s), v in zip(
                    flat_targets, fugacities, strict=False
                ):
                    v_sym = (
                        sp.Symbol(v, positive=True)
                        if isinstance(v, str)
                        else sp.sympify(v)
                    )
                    sub_dict[sp.Symbol(old_s.name, positive=True)] = v_sym
                    sub_dict[sp.Symbol(old_s.name)] = v_sym
                    sub_dict[old_s] = v_sym
                    if old_s.name.startswith("z") and old_s.name[1:].isdigit():
                        sub_dict[
                            sp.Symbol(f"z_{n_idx}", positive=True)
                        ] = v_sym
                        sub_dict[sp.Symbol(f"z_{n_idx}")] = v_sym
                    elif (
                        old_s.name.startswith("b")
                        and old_s.name[1:].isdigit()
                    ):
                        sub_dict[
                            sp.Symbol(f"b_{n_idx}", positive=True)
                        ] = v_sym
                        sub_dict[sp.Symbol(f"b_{n_idx}")] = v_sym
                    cur_list = new_nf_map.get(n_idx, [])
                    for idx_pos, s_item in enumerate(cur_list):
                        if s_item == old_s and isinstance(v_sym, sp.Symbol):
                            cur_list[idx_pos] = v_sym
                for n_idx, cur_list in list(new_nf_map.items()):
                    node_fugacities[n_idx] = tuple(cur_list)
        if sub_dict and isinstance(res, sp.Basic):
            res = sp.expand(res.subs(sub_dict))

    if isinstance(res, list):
        if sub_dict:
            res = [
                sp.expand(sp.sympify(item).subs(sub_dict))
                if isinstance(item, sp.Basic)
                else item
                for item in res
            ]
        if as_list and k_ft == 0:
            return res
        t_sym = sp.Symbol("t", positive=True)
        res = sp.Add(
            *(
                sp.sympify(c)
                * (
                    t_sym
                    ** (sp.Integer(k) if double_charge else sp.Rational(k, 2))
                )
                for k, c in enumerate(res)
                if c != 0
            )
        )

    if double_charge and order is not None and order != np.inf:
        eff_sr_order: int | float | None = (
            2 * order
            if isinstance(order, int)
            else (
                int(2 * order) if float(2 * order).is_integer() else 2 * order
            )
        )
    else:
        eff_sr_order = order

    sr = SeriesResult(
        res,
        grading_var=sp.Symbol("t", positive=True),
        order=eff_sr_order,
        branch=branch,
        node_fugacities=node_fugacities,
        double_charge=double_charge,
    )
    if k_ft > 0:
        sr = sr.convolve_free_hypers(k_ft, quotient=q_ft, order=sr.order)
    if as_list:
        return sr.to_list(
            order=eff_sr_order,
            half_steps=(not double_charge) if was_list else None,
        )
    return sr


def _eval_coulomb_sector_with_constraints(
    quiver: Quiver,
    constraints: Sequence[dict[int, int]],
    order: int | float,
    max_flux: int | dict[int, int] | None,
    decoupling_node: int | bool | Sequence[int] | set[int] | None,
    as_list: bool,
    max_mem_gb: float,
    dp_width_threshold: int,
    dp_state_threshold: int,
    num_cpus: int,
    force_dfs: bool,
    eff_refined: bool | Sequence[int] | set[int],
    unrefine_nodes: Sequence[int] | int | None,
    fugacities: dict | Sequence | None,
    half_integer: Any,
    double_charge: bool,
    ungauge_mode: str,
    cc_set: set[int] | None,
    flavor_refs: dict[int, int] | None = None,
    group_elements: Sequence[Sequence[Sequence[int]]] | None = None,
    flux_scale: int = 1,
    coset_map: Mapping[int, int] | None = None,
    baryonic_flux: Any = None,
    warn: bool = True,
) -> list[int] | sp.Expr:
    """Evaluate a Coulomb sector subject to linear determinant constraints.

    Factorizes disconnected components when not wreathed, groups refined
    monomials by their constraint charge signature `tau = (sum c_{r,u} n_u)_r`,
    convolves across components, projects onto `tau = (0, ..., 0)`, and dresses
    by `(1 - t^d)^C`.

    Args:
        quiver (Quiver): Input quiver instance.
        constraints (Sequence[dict[int, int]]): Independent linear constraint
            weight maps `{u: c_u}`.
        order (int | float): Truncation order.
        max_flux (int | dict[int, int] | None): Flux cutoff specification.
        decoupling_node (int | bool | Sequence[int] | set[int] | None):
            Decoupling node specification.
        as_list (bool): Whether to return an unrefined coefficient list.
        max_mem_gb (float): Memory cap in GB for DP tables.
        dp_width_threshold (int): Max DP cutwidth before DFS.
        dp_state_threshold (int): Max DP state count before DFS.
        num_cpus (int): Number of parallel CPU threads.
        force_dfs (bool): Whether to force DFS summation.
        eff_refined (bool | Sequence[int] | set[int]): Effective user refinement
            specification.
        unrefine_nodes (Sequence[int] | int | None): Nodes excluded from user
            refinement.
        fugacities (dict | Sequence | None): User fugacity mapping.
        half_integer (Any): Half-integer sector specification.
        double_charge (bool): Whether `t` exponents are doubled.
        ungauge_mode (str): Overall `U(1)` gauge-fixing mode.
        cc_set (set[int] | None): Active `Z_2` charge-conjugation gauge nodes.
        flavor_refs (dict[int, int] | None, optional): Active `Z_2` flavor
            reflection parity code map. Defaults to `None`.
        group_elements (Sequence | None): Wreathed permutation group elements,
            or `None` for standard evaluation. Defaults to `None`.
        flux_scale (int): Positive integer magnetic flux denominator `k >= 1`.
            Defaults to `1`.
        coset_map (Mapping[int, int] | None): Per-node `Z_k` coset residue map
            `{u: r_u}`. Defaults to `None`.
        baryonic_flux (Any): Baryonic `U(1)_B` flux specification on `"SU"`
            gauge nodes. Defaults to `None`.
        warn (bool): Whether to emit quality warnings. Defaults to `True`.

    Returns:
        list[int] | sp.Expr: Constrained Coulomb branch sector series.
    """
    b_fixed_c, b_sum_c = _normalize_baryonic_flux(quiver, baryonic_flux)
    b_pack_c = _resolve_active_baryonic_pack_set(
        b_sum_c, unrefine_nodes, fugacities
    )
    user_refined_set = (
        _resolve_refined_set(quiver, eff_refined, unrefine_nodes, fugacities)
        | b_pack_c
    )
    is_user_refined = len(user_refined_set) > 0
    constrained_nodes = {u for w_map in constraints for u in w_map}
    full_refined_set = (user_refined_set - b_pack_c) | constrained_nodes

    t_sym = sp.Symbol("t", positive=True)
    all_nodes = sorted(quiver.graph.nodes())
    z_sym_map = {
        u: (
            sp.Symbol(f"b{u}", positive=True)
            if u in b_pack_c
            else sp.Symbol(f"z{u}", positive=True)
        )
        for u in all_nodes
    }
    z_sym_to_node = {sym: u for u, sym in z_sym_map.items()}

    conn_g = quiver.graph.copy()
    for he in _get_quiver_hyperedges(quiver):
        he_ns = list(he.get("nodes", ()))
        for idx_a in range(len(he_ns)):
            for idx_b in range(idx_a + 1, len(he_ns)):
                if he_ns[idx_a] != he_ns[idx_b]:
                    conn_g.add_edge(he_ns[idx_a], he_ns[idx_b])

    if group_elements is not None:
        if decoupling_node is None:
            unconstr_decs = [
                u_d
                for u_d in _select_decoupling_nodes_per_component(quiver)
                if not (
                    nx.node_connected_component(conn_g, u_d) & constrained_nodes
                )
            ]
            comp_dec_w: Any = unconstr_decs if unconstr_decs else False
        else:
            comp_dec_w = decoupling_node
        expr = _average_twisted_hs(
            quiver,
            group_elements,
            max_flux,
            order,
            comp_dec_w,
            False,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            refined=full_refined_set,
            half_integer=half_integer,
            double_charge=double_charge,
            flux_scale=flux_scale,
            coset_map=coset_map,
            warn=warn,
            ungauge_mode=ungauge_mode,
            _charge_conj_nodes=cc_set,
            _flavor_refs=flavor_refs,
        )
        deg_buckets = _extract_refined_deg_buckets(expr, t_sym, z_sym_to_node)
        return _project_and_dress_lattice_constraints(
            deg_buckets,
            constraints,
            user_refined_set,
            order,
            double_charge,
            as_list,
            is_user_refined,
            z_sym_map,
        )

    raw_comps = [sorted(c) for c in nx.connected_components(conn_g)]
    gauge_comps = [
        c
        for c in raw_comps
        if any(not quiver.graph.nodes[u]["data"].is_flavor for u in c)
    ]

    order_2x = 2 * order if isinstance(order, int) else int(round(2 * order))
    max_power = order_2x if double_charge else sp.Rational(order_2x, 2)
    shift_deg = sp.Integer(2) if double_charge else sp.Integer(1)
    num_c = len(constraints)
    zero_tau = tuple([sp.Integer(0)] * num_c)

    # Accumulate `{t_deg: {(tau_tuple, kept_zk): coeff}}` across components
    accum_tau: dict[
        sp.Expr,
        dict[
            tuple[tuple[sp.Expr, ...], tuple[tuple[int, sp.Expr], ...]],
            sp.Rational,
        ],
    ] = {sp.Integer(0): {(zero_tau, ()): sp.Integer(1)}}

    if len(gauge_comps) > 1 and warn:
        _warn_quiver_quality(quiver, warn=warn, stacklevel=6)

    for comp_idx, comp_nodes in enumerate(gauge_comps):
        comp_set = set(comp_nodes)
        if len(gauge_comps) == 1:
            comp_q: Any = quiver
        else:
            import types

            sub_g = _make_branch_subgraph(quiver, comp_nodes)
            comp_q = types.SimpleNamespace(
                graph=sub_g,
                hyperedges=list(sub_g.graph.get("hyperedges", ())),
            )
        comp_ref = full_refined_set & comp_set
        comp_has_constr = bool(constrained_nodes & comp_set)
        if isinstance(decoupling_node, int) and not isinstance(
            decoupling_node, bool
        ):
            comp_dec: Any = (
                decoupling_node if decoupling_node in comp_set else False
            )
        elif isinstance(decoupling_node, (list, tuple, set, frozenset)):
            c_decs = [int(u) for u in decoupling_node if int(u) in comp_set]
            comp_dec = (
                c_decs[0] if len(c_decs) == 1 else (c_decs if c_decs else False)
            )
        elif decoupling_node is None and comp_has_constr:
            comp_dec = False
        else:
            comp_dec = decoupling_node

        comp_mf = (
            {u: v for u, v in max_flux.items() if u in comp_set}
            if isinstance(max_flux, dict)
            else max_flux
        )
        comp_hi = (
            frozenset(half_integer & comp_set)
            if isinstance(half_integer, (set, frozenset))
            else half_integer
        )
        comp_coset = (
            {u: int(r) for u, r in coset_map.items() if u in comp_set}
            if coset_map is not None
            else None
        )
        if b_fixed_c:
            comp_bf: Any = {
                u: m_b for u, m_b in b_fixed_c.items() if u in comp_set
            }
        elif b_sum_c:
            comp_bf = sorted(b_sum_c & comp_set)
        else:
            comp_bf = None
        comp_cc = (cc_set & comp_set) if cc_set else None
        comp_fref = (
            {f_n: hc for f_n, hc in flavor_refs.items() if f_n in comp_set}
            if flavor_refs
            else None
        )

        comp_expr = _evaluate_hs_coulomb(
            comp_q,
            comp_mf,
            order,
            comp_dec,
            False,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            refined=comp_ref if comp_ref else False,
            half_integer=comp_hi,
            double_charge=double_charge,
            unrefine_nodes=unrefine_nodes,
            fugacities=fugacities,
            flux_scale=flux_scale,
            coset_map=comp_coset,
            baryonic_flux=comp_bf,
            warn=(warn and len(gauge_comps) == 1 and comp_idx == 0),
            ungauge_mode=ungauge_mode,
            _charge_conj_nodes=comp_cc,
            _flavor_refs=comp_fref,
        )
        comp_deg_b = _extract_refined_deg_buckets(
            comp_expr, t_sym, z_sym_to_node
        )
        comp_tau_b: dict[
            sp.Expr,
            dict[
                tuple[tuple[sp.Expr, ...], tuple[tuple[int, sp.Expr], ...]],
                sp.Rational,
            ],
        ] = {}
        for d, inner in comp_deg_b.items():
            if d > max_power or not inner:
                continue
            b_d = comp_tau_b.setdefault(d, {})
            for zk, c_val in inner.items():
                if c_val == 0:
                    continue
                exp_d = dict(zk)
                tau_c = tuple(
                    sum(
                        c_u * exp_d.get(u, sp.Integer(0))
                        for u, c_u in w_map.items()
                        if u in comp_set
                    )
                    for w_map in constraints
                )
                kept_zk = (
                    tuple((u, e_u) for u, e_u in zk if u in user_refined_set)
                    if is_user_refined
                    else ()
                )
                key_c = (tau_c, kept_zk)
                nv = b_d.get(key_c, sp.Integer(0)) + c_val
                if nv != 0:
                    b_d[key_c] = nv
                else:
                    b_d.pop(key_c, None)

        new_accum: dict[
            sp.Expr,
            dict[
                tuple[tuple[sp.Expr, ...], tuple[tuple[int, sp.Expr], ...]],
                sp.Rational,
            ],
        ] = {}
        for d1, in1 in accum_tau.items():
            if not in1 or d1 > max_power:
                continue
            for d2, in2 in comp_tau_b.items():
                deg = d1 + d2
                if deg > max_power or not in2:
                    continue
                out_d = new_accum.setdefault(deg, {})
                for (tau1, zk1), c1 in in1.items():
                    for (tau2, zk2), c2 in in2.items():
                        tau_sum = tuple(
                            t1 + t2 for t1, t2 in zip(tau1, tau2, strict=False)
                        )
                        zk_sum = (
                            zk1
                            if not zk2
                            else (zk2 if not zk1 else tuple(sorted(zk1 + zk2)))
                        )
                        k_out = (tau_sum, zk_sum)
                        nv = out_d.get(k_out, sp.Integer(0)) + c1 * c2
                        if nv != 0:
                            out_d[k_out] = nv
                        else:
                            out_d.pop(k_out, None)
        accum_tau = {d: b for d, b in new_accum.items() if b}

    proj_buckets: dict[
        sp.Expr, dict[tuple[tuple[int, sp.Expr], ...], sp.Rational]
    ] = {}
    for d, inner in accum_tau.items():
        for (tau_val, zk), c_val in inner.items():
            if tau_val == zero_tau and c_val != 0:
                b_d = proj_buckets.setdefault(d, {})
                b_d[zk] = b_d.get(zk, sp.Integer(0)) + c_val

    for _ in range(num_c):
        next_buckets: dict[
            sp.Expr, dict[tuple[tuple[int, sp.Expr], ...], sp.Rational]
        ] = {d: dict(b) for d, b in proj_buckets.items() if b}
        for d, b in proj_buckets.items():
            if not b:
                continue
            d_up = d + shift_deg
            if d_up <= max_power:
                b_up = next_buckets.setdefault(d_up, {})
                for zk, c_val in b.items():
                    nv = b_up.get(zk, sp.Integer(0)) - c_val
                    if nv != 0:
                        b_up[zk] = nv
                    else:
                        b_up.pop(zk, None)
        proj_buckets = {d: b for d, b in next_buckets.items() if b}

    if not is_user_refined and as_list:
        out_list = [0] * (order_2x + 1)
        for d, b in proj_buckets.items():
            c_tot = b.get((), sp.Integer(0))
            if c_tot != 0:
                idx_2x = int(d) if double_charge else int(2 * d)
                if 0 <= idx_2x <= order_2x:
                    out_list[idx_2x] = int(c_tot)
        return out_list

    terms: list[sp.Expr] = []
    for d, b in sorted(proj_buckets.items(), key=lambda x: float(x[0])):
        if d < 0 or d > max_power or not b:
            continue
        t_fac = t_sym**d if d != 0 else sp.Integer(1)
        for zk, c_val in b.items():
            if c_val == 0:
                continue
            facs: list[sp.Expr] = [c_val, t_fac]
            for u, e_u in zk:
                facs.append(z_sym_map[u] ** e_u)
            terms.append(sp.Mul(*facs))
    return sp.Add(*terms) if terms else sp.Integer(0)


def _even_unframed_cc_components(
    quiver: Quiver,
    cc_set: set[int] | None,
    decoupling_node: Any,
) -> list[frozenset[int]]:
    """Find unframed all-even-rank `U(2k)` CC components admitting `1/2` shift.

    In `(prod_{u in C} U(2k_u)) / U(1)_diag`, simultaneous charge conjugation
    fixes both integer self-conjugate fluxes (`m_a = -m_{2k-1-a}`) and
    half-integer self-conjugate fluxes (`m in (Z + 1/2)^{2k}`,
    `m_a = -m_{2k-1-a}`, representing `m + w_0(m) = -1` modulo `U(1)_diag`).

    Args:
        quiver (Quiver): Input quiver instance.
        cc_set (set[int] | None): Active `Z_2` charge-conjugation node set.
        decoupling_node (Any): Decoupling node specification.

    Returns:
        list[frozenset[int]]: Dirac-admissible all-even-rank unframed unitary
        component node sets twisted by `cc_set`.
    """
    if not cc_set or decoupling_node is False:
        return []
    conn_g = quiver.graph.copy()
    for he in _get_quiver_hyperedges(quiver):
        he_ns = list(he.get("nodes", ()))
        for idx_a in range(len(he_ns)):
            for idx_b in range(idx_a + 1, len(he_ns)):
                if he_ns[idx_a] != he_ns[idx_b]:
                    conn_g.add_edge(he_ns[idx_a], he_ns[idx_b])
    out_comps: list[frozenset[int]] = []
    for comp in nx.connected_components(conn_g):
        if any(quiver.graph.nodes[u]["data"].is_flavor for u in comp):
            continue
        g_comp = sorted(comp)
        if not g_comp:
            continue
        if not all(
            u in cc_set
            and getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
            and quiver.graph.nodes[u]["data"].rank % 2 == 0
            for u in g_comp
        ):
            continue
        try:
            sh_c = _resolve_half_integer_coset(quiver, g_comp, cc_nodes=cc_set)
        except ValueError:
            continue
        if sh_c == set(g_comp):
            out_comps.append(frozenset(g_comp))
    return out_comps


def _average_over_dg_elements(
    eval_fn: Any,
    dg_elements: list[tuple[set[int], dict[int, int]]],
    as_list: bool,
) -> list[Any] | sp.Expr:
    """Average a sector evaluator over `Z_2^k` discrete gauging elements.

    Args:
        eval_fn (Callable): Sector evaluator accepting
            `(cc_set, flavor_ref_map, warn_flag)`.
        dg_elements (list[tuple[set[int], dict[int, int]]]): Distinct
            `(cc_set, flavor_ref_map)` group elements.
        as_list (bool): Whether output is a coefficient list.

    Returns:
        list[Any] | sp.Expr: Orbit-averaged Hilbert series.
    """
    if len(dg_elements) <= 1:
        cc0, f0 = dg_elements[0] if dg_elements else (set(), {})
        return eval_fn(cc0 if cc0 else None, f0 if f0 else None, True)

    results = [
        eval_fn(cc_s if cc_s else None, f_s if f_s else None, idx == 0)
        for idx, (cc_s, f_s) in enumerate(dg_elements)
    ]
    n_dg = len(dg_elements)
    if as_list and all(isinstance(r, list) for r in results):
        max_len = max(len(r) for r in results)
        padded = [list(r) + [0] * (max_len - len(r)) for r in results]
        out = []
        for vals in zip(*padded, strict=False):
            if all(isinstance(v, (int, np.integer)) for v in vals):
                out.append(sum(int(v) for v in vals) // n_dg)
            else:
                out.append(
                    sp.expand(sp.Add(*(sp.sympify(v) for v in vals)) / n_dg)
                )
        return out
    return sp.expand(sp.Add(*(sp.sympify(r) for r in results)) / n_dg)


@_with_quiver_hs_kwargs(
    excluded_keys=frozenset(
        {
            "branch",
            "max_terms",
            "verbose",
            "slansky",
            "parity",
            "discrete_theta",
            "flavor_reflection",
        }
    )
)
def hilbert_series_coulomb_branch(
    quiver: Quiver | QuiverUnion,
    order: int | float | None = 10,
    refined: bool | Sequence[int] | set[int] | str | None = None,
    as_list: bool = False,
    max_flux: int | dict[int, int] | None = None,
    decoupling_node: int | bool | None = None,
    double_charge: bool = False,
    max_mem_gb: float = 0.0,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
    num_cpus: int = 1,
    force_dfs: bool = False,
    unrefine_nodes: Sequence[int] | int | None = None,
    fugacities: dict | Sequence | None = None,
    half_integer: (
        bool
        | Sequence[int]
        | set[int]
        | frozenset[int]
        | dict[int, int | bool]
        | None
    ) = None,
    cyclic_quotient: int | Sequence[int] | Mapping[int, int] | None = None,
    baryonic_flux: Mapping[int, int] | Sequence[int] | bool | None = None,
    group: str | list | bool | None = None,
    subgroup: str | list | bool | None = None,
    generators: list | None = None,
    wreathed: bool | str | list | None = False,
    ungauge_mode: str = "standard",
    lattice_constraints: Sequence[dict[str, Any]] | None = None,
    discrete_gauging: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
    method: str = "auto",
    *,
    warn: bool = True,
) -> list | SeriesResult:
    """Computes the Coulomb Branch Hilbert Series of the given quiver theory.

    This function implements the monopole formula and Hall--Littlewood tail
    gluing. It automatically determines whether to use a Dynamic Programming
    (DP) algorithm or Depth-First Search (DFS) algorithm based on the estimated
    computational complexity (width of the gauge node dependency graph). For
    orthosymplectic quivers, it evaluates both integer and half-integer flux
    sectors. When `wreathed`, `group`, or `generators` is supplied, delegates
    to `hilbert_series_coulomb_branch_wreathed`.

    Args:
        quiver (Quiver | QuiverUnion): The quiver diagram or multi-cone
            `QuiverUnion` object.
        order (int | float | None): The maximum order of the t expansion.
            Defaults to 10.
        refined (bool | Sequence[int] | set[int] | str | None, optional): If
            True, retains global symmetry fugacities (topological fugacities,
            recognized `T_rho[G]` Hall--Littlewood fugacities, and the discrete
            `Z_2` fugacity `w` on orthosymplectic quivers). Pass `'w'` to
            retain only the discrete `Z_2` parity fugacity `w`. If a sequence
            or set of node indices is given, refines only those nodes. Defaults
            to `None` (inherits `quiver.hs_kwargs.get("refined", False)`).
        as_list (bool): If True, returns a list of coefficients. If False,
            returns a `SeriesResult` object. Defaults to False.
        max_flux (int | dict[int, int] | None, optional): Uniform magnetic
            flux cutoff, per-node `{node_idx: bound}` mapping, or `None` for
            automatic lacing-scaled per-node bounds. Defaults to `None`.
        decoupling_node (int | bool | None, optional): Gauge node index or
            boolean selector for decoupling an overall `U(1)` gauge factor.
            When `None` or `True`, selects a long `U(N)` node preferring the
            optimal cut-vertex. Defaults to `None`.
        double_charge (bool, optional): If True, rescales the R-charge
            grading `t -> t^2` so half-integer conformal dimensions map to
            integer powers. Defaults to False.
        max_mem_gb (float): Maximum memory in GB allowed for the DP state
            space (0.0 disables the cap). Defaults to 0.0.
        dp_width_threshold (int): Max dependency width before switching to DFS.
            Defaults to 5.
        dp_state_threshold (int): Max expected DP states before switching to
            DFS. Defaults to 1000000.
        num_cpus (int): Number of CPU threads to use for parallel Numba
            execution. Defaults to 1.
        force_dfs (bool): If True, forces the use of the DFS algorithm.
            Defaults to False.
        unrefine_nodes (Sequence[int] | int | None, optional): Gauge node
            index or indices whose topological fugacity is set to 1 during
            kernel evaluation. Defaults to None.
        fugacities (dict | Sequence | None, optional): Custom topological
            fugacity names or symbols, specified either as a mapping
            `{node_id: name_or_symbol}` or a sequence. Defaults to None.
        half_integer (bool | Sequence[int] | set[int] | dict | None, optional):
            Half-integer magnetic flux sector specification. If `True`, sums
            over both integer and Dirac-admissible half-integer flux sectors.
            If a sequence, set, or `{node_id: phase}` mapping is given,
            shifts only the specified Dirac-admissible subset of gauge nodes
            by `1/2` in the nontrivial coset. If `False`, sums only over the
            integer flux sector. If `None`, defaults to `True` when
            orthosymplectic gauge nodes are present without any `SO(2r+1)`
            gauge nodes, and `False` otherwise. Defaults to `None`.
        cyclic_quotient (int | Sequence[int] | Mapping[int, int] | None):
            Cyclic center-quotient magnetic flux coset specification (`None`,
            integer `k >= 1`, sequence of gauge node indices, or
            `{node_id: divisor}` mapping). Defaults to `None`.
        baryonic_flux (Mapping[int, int] | Sequence[int] | bool | None):
            Baryonic `U(1)_B` background flux sector `{node_id: m_B}` or
            baryonic fugacity `b{u}` summation selector (`True` or sequence of
            `"SU"` gauge node indices). Defaults to `None`.
        group (str | list | bool | None, optional): Discrete wreathing subgroup
            specification. Defaults to None.
        subgroup (str | list | bool | None, optional): Alias for `group`
            specifying the discrete wreathing subgroup. Defaults to None.
        generators (list | None, optional): Explicit permutation generators for
            discrete wreathing. Defaults to None.
        wreathed (bool | str | list | None, optional): If True (or a group
            specification), evaluates the wreathed Coulomb branch Hilbert
            series. Defaults to False.
        ungauge_mode (str, optional): Overall `U(1)` gauge-fixing convention,
            either `'standard'` (`m_{u, N_u-1} = 0`) or `'fixed-charge'`
            (`0 in m_u`). Defaults to `'standard'`.
        lattice_constraints (Sequence[dict[str, Any]] | None, optional):
            Linear determinant/trace constraints on `U(N)` gauge nodes, e.g.
            `[{"type": "determinant", "nodes": [u_1, u_2], "coefficients":
            [1, 1]}]`. Defaults to `None`.
        discrete_gauging (dict | Sequence | None, optional): Discrete
            outer-automorphism gauging specification, such as simultaneous
            `Z_2` charge conjugation `{"group": "Z2", "action":
            "charge_conjugation", "nodes": [u_1, u_2]}`. Defaults to `None`.
        method (str, optional): Coulomb branch evaluation strategy (`'auto'`,
            `'monopole'`, or `'hall_littlewood'`). Defaults to `'auto'`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`s
            (`UserWarning`) for `'Ugly'` or `'Bad'` quiver balance or mixed
            orthosymplectic-unitary refinement. Defaults to `True`.

    Returns:
        list | SeriesResult: The evaluated Coulomb branch Hilbert series.
    """
    _validate_coulomb_method_and_refined(method, refined)
    order = _validate_hs_order(order)
    max_mem_gb = _validate_max_mem_gb(max_mem_gb)
    from mqtools.union import QuiverUnion

    if isinstance(quiver, QuiverUnion):
        return quiver.coulomb_hs(
            order=order,
            refined=refined,
            as_list=as_list,
            max_flux=max_flux,
            decoupling_node=decoupling_node,
            double_charge=double_charge,
            max_mem_gb=max_mem_gb,
            dp_width_threshold=dp_width_threshold,
            dp_state_threshold=dp_state_threshold,
            num_cpus=num_cpus,
            force_dfs=force_dfs,
            unrefine_nodes=unrefine_nodes,
            fugacities=fugacities,
            half_integer=half_integer,
            cyclic_quotient=cyclic_quotient,
            baryonic_flux=baryonic_flux,
            group=group,
            subgroup=subgroup,
            generators=generators,
            wreathed=wreathed,
            ungauge_mode=ungauge_mode,
            lattice_constraints=lattice_constraints,
            discrete_gauging=discrete_gauging,
            method=method,
            warn=warn,
        )
    with _configure_numba_threads(num_cpus, warn=warn) as eff_num_cpus:
        return _hilbert_series_coulomb_branch_impl(
            quiver=quiver,
            order=order,
            refined=refined,
            as_list=as_list,
            max_flux=max_flux,
            decoupling_node=decoupling_node,
            double_charge=double_charge,
            max_mem_gb=max_mem_gb,
            dp_width_threshold=dp_width_threshold,
            dp_state_threshold=dp_state_threshold,
            num_cpus=eff_num_cpus,
            force_dfs=force_dfs,
            unrefine_nodes=unrefine_nodes,
            fugacities=fugacities,
            half_integer=half_integer,
            cyclic_quotient=cyclic_quotient,
            baryonic_flux=baryonic_flux,
            group=group,
            subgroup=subgroup,
            generators=generators,
            wreathed=wreathed,
            ungauge_mode=ungauge_mode,
            lattice_constraints=lattice_constraints,
            discrete_gauging=discrete_gauging,
            method=method,
            warn=warn,
        )


def _hilbert_series_coulomb_branch_impl(
    quiver: Quiver,
    order: int | float,
    refined: bool | Sequence[int] | set[int] | str | None,
    as_list: bool,
    max_flux: int | dict[int, int] | None,
    decoupling_node: int | bool | None,
    double_charge: bool,
    max_mem_gb: float,
    dp_width_threshold: int,
    dp_state_threshold: int,
    num_cpus: int,
    force_dfs: bool,
    unrefine_nodes: Sequence[int] | int | None,
    fugacities: dict[Any, Any] | Sequence[Any] | None,
    half_integer: bool | Sequence[int] | set[int] | dict[int, Any] | None,
    cyclic_quotient: int | Sequence[int] | Mapping[int, int] | None,
    baryonic_flux: Mapping[int, int] | Sequence[int] | bool | None,
    group: str | list | bool | None,
    subgroup: str | list | bool | None,
    generators: list | None,
    wreathed: bool | str | list | None,
    ungauge_mode: str,
    lattice_constraints: Sequence[dict[str, Any]] | None,
    discrete_gauging: dict[str, Any] | Sequence[dict[str, Any]] | None,
    warn: bool,
    method: str = "auto",
) -> list | SeriesResult:
    """Internal worker for `hilbert_series_coulomb_branch` after validation.

    Args:
        quiver (Quiver): Quiver graph representation.
        order (int | float): Validated non-negative truncation order.
        refined (bool | Sequence[int] | set[int] | str | None): Refinement
            selector.
        as_list (bool): Whether to return raw coefficient list.
        max_flux (int | dict[int, int] | None): Per-node or uniform flux bound.
        decoupling_node (int | bool | None): Overall `U(1)` decoupling target.
        double_charge (bool): Whether to use `2*Delta` grading exponents.
        max_mem_gb (float): Validated memory cap in gigabytes.
        dp_width_threshold (int): Max frontier width before switching to DFS.
        dp_state_threshold (int): Max state estimate before switching to DFS.
        num_cpus (int): Validated and clamped CPU thread count.
        force_dfs (bool): Whether to force DFS summation.
        unrefine_nodes (Sequence[int] | int | None): Unrefined node subset.
        fugacities (dict[Any, Any] | Sequence[Any] | None): Fugacity mapping.
        half_integer (bool | Sequence[int] | set[int] | dict | None): Coset
            selector.
        cyclic_quotient (int | Sequence[int] | Mapping[int, int] | None):
            Cyclic center-quotient magnetic flux coset specification.
        baryonic_flux (Mapping[int, int] | Sequence[int] | bool | None):
            Baryonic `U(1)_B` flux sector or `"SU"` fugacity selector.
        group (str | list | bool | None): Discrete wreathing group.
        subgroup (str | list | bool | None): Alias for `group`.
        generators (list | None): Explicit wreathing generators.
        wreathed (bool | str | list | None): Wreathing toggle or group spec.
        ungauge_mode (str): Overall `U(1)` fixing convention.
        lattice_constraints (Sequence[dict[str, Any]] | None): Lattice
            constraints.
        discrete_gauging (dict | Sequence | None): Discrete gauging spec.
        warn (bool): Whether to emit diagnostic warnings.
        method (str, optional): Coulomb branch evaluation strategy. Defaults
            to `'auto'`.

    Returns:
        list | SeriesResult: Evaluated Coulomb branch Hilbert series.

    Raises:
        ValueError: If `baryonic_flux` is combined with discrete wreathing, or
            if `half_integer` and `cyclic_quotient` are both active.
    """
    if refined is None:
        refined = False

    if subgroup is not None and group is None:
        group = subgroup
    if wreathed not in (False, None) and group is None:
        group = None if wreathed is True else wreathed
    if (
        (wreathed not in (False, None))
        or (group not in (False, None))
        or (generators is not None)
    ):
        if baryonic_flux is not None:
            raise ValueError(
                "baryonic_flux is not supported for wreathed Coulomb "
                "branch evaluations."
            )
        return hilbert_series_coulomb_branch_wreathed(
            quiver=quiver,
            order=order,
            refined=refined,
            as_list=as_list,
            group=None if group is True else group,
            generators=generators,
            max_flux=max_flux,
            decoupling_node=decoupling_node,
            double_charge=double_charge,
            max_mem_gb=max_mem_gb,
            dp_width_threshold=dp_width_threshold,
            dp_state_threshold=dp_state_threshold,
            num_cpus=num_cpus,
            force_dfs=force_dfs,
            unrefine_nodes=unrefine_nodes,
            fugacities=fugacities,
            half_integer=half_integer,
            cyclic_quotient=cyclic_quotient,
            ungauge_mode=ungauge_mode,
            lattice_constraints=lattice_constraints,
            discrete_gauging=discrete_gauging,
            method=method,
            warn=warn,
        )

    quiver, cc_gens, flavor_refs, has_dg = _normalize_discrete_gauging(
        quiver, discrete_gauging
    )
    _validate_exceptional_ad_dirac_quantization(quiver)
    baryonic_fixed, baryonic_sum_nodes = _normalize_baryonic_flux(
        quiver, baryonic_flux
    )
    b_pack = _resolve_active_baryonic_pack_set(
        baryonic_sum_nodes, unrefine_nodes, fugacities
    )
    dg_elements = _expand_dg_generators(cc_gens, flavor_refs)
    all_cc_union: set[int] = set().union(*(cc_s for cc_s, _ in dg_elements))
    norm_constraints = _normalize_lattice_constraints(
        quiver, lattice_constraints
    )

    eff_refined: bool | Sequence[int] | set[int] = refined
    if fugacities is not None and refined is False and unrefine_nodes is None:
        if isinstance(fugacities, dict):
            non_b_int_keys = [
                int(k)
                for k in fugacities
                if isinstance(k, (int, np.integer))
                and not isinstance(k, bool)
                and not (
                    int(k) in quiver.graph
                    and getattr(
                        quiver.graph.nodes[int(k)]["data"], "algebra", "U"
                    )
                    == "SU"
                )
            ]
            has_non_b_other = any(
                not (
                    (
                        isinstance(k, (int, np.integer))
                        and not isinstance(k, bool)
                    )
                    or (
                        isinstance(k, str)
                        and (
                            (k.startswith("b_") and k[2:].isdigit())
                            or (k.startswith("b") and k[1:].isdigit())
                        )
                    )
                )
                for k in fugacities
            )
            if non_b_int_keys:
                eff_refined = non_b_int_keys
            elif has_non_b_other or not (baryonic_sum_nodes or baryonic_fixed):
                eff_refined = True
        else:
            eff_refined = True

    has_ortho = False
    has_unitary = False
    for n in quiver.graph.nodes():
        node_data = quiver.graph.nodes[n]["data"]
        if not getattr(node_data, "is_flavor", False):
            alg = getattr(node_data, "algebra", "U")
            if alg in ("SO", "USp"):
                has_ortho = True
            elif alg == "U":
                has_unitary = True

    use_cyclic = (cyclic_quotient is not None) or (
        _has_intrinsic_cyclic_quotient(quiver)
    )
    if use_cyclic:
        if half_integer not in (None, False) and cyclic_quotient not in (
            None,
            1,
        ):
            raise ValueError(
                "Cannot combine explicit half_integer and cyclic_quotient; "
                "use cyclic_quotient alone."
            )
        cyclic_scale_0, cyclic_cosets_0 = _resolve_cyclic_flux_cosets(
            quiver,
            cyclic_quotient,
            cc_nodes=all_cc_union if all_cc_union else None,
        )
        cosets: list[set[int]] = []
        shift_mask: set[int] = set()
        use_half_integer = False
    else:
        cyclic_scale_0 = 1
        cyclic_cosets_0 = [{}]
        cosets = _resolve_half_integer_cosets(
            quiver,
            half_integer,
            cc_nodes=all_cc_union if half_integer is None else None,
        )
        shift_mask = cosets[0] if cosets else set()
        use_half_integer = len(cosets) > 0

    if not norm_constraints and not has_dg:
        if quiver.graph.number_of_nodes() > 0:
            sr_mode_b = _try_evaluate_mode_b_coulomb_hs(
                quiver,
                order=order,
                method=method,
                eff_refined=eff_refined,
                unrefine_nodes=unrefine_nodes,
                fugacities=fugacities,
                double_charge=double_charge,
                half_integer=half_integer,
                cyclic_quotient=cyclic_quotient,
                baryonic_flux=baryonic_flux,
                decoupling_node=decoupling_node,
                max_flux=max_flux,
                max_mem_gb=max_mem_gb,
                dp_width_threshold=dp_width_threshold,
                dp_state_threshold=dp_state_threshold,
                num_cpus=num_cpus,
                force_dfs=force_dfs,
                ungauge_mode=ungauge_mode,
                warn=warn,
            )
            if sr_mode_b is not None:
                if as_list:
                    is_mb_ref = bool(
                        sr_mode_b.expr.free_symbols - {sr_mode_b.grading_var}
                    )
                    return sr_mode_b.to_list(
                        order=sr_mode_b.order,
                        half_steps=(
                            (not double_charge) if not is_mb_ref else None
                        ),
                    )
                return sr_mode_b

        conn_g = quiver.graph.copy()
        for he in _get_quiver_hyperedges(quiver):
            he_ns = list(he.get("nodes", ()))
            for idx_a in range(len(he_ns)):
                for idx_b in range(idx_a + 1, len(he_ns)):
                    if he_ns[idx_a] != he_ns[idx_b]:
                        conn_g.add_edge(he_ns[idx_a], he_ns[idx_b])
        raw_comps = [sorted(c) for c in nx.connected_components(conn_g)]
        gauge_comps = [
            c
            for c in raw_comps
            if any(not quiver.graph.nodes[u]["data"].is_flavor for u in c)
        ]
        if len(gauge_comps) == 0:
            k_ft_0 = int(getattr(quiver, "free_twisted_hypers", 0))
            if k_ft_0 > 0:
                sr_ft = free_hypers_hilbert_series(
                    k_ft_0,
                    order=order,
                    quotient=getattr(
                        quiver, "free_twisted_hypers_quotient", None
                    ),
                    double_charge=double_charge,
                    refined=bool(eff_refined),
                    grading_var=sp.Symbol("t", positive=True),
                    branch="coulomb",
                )
                if as_list:
                    return sr_ft.to_list(
                        order=sr_ft.order,
                        half_steps=(
                            (not double_charge)
                            if not bool(eff_refined)
                            else None
                        ),
                    )
                return sr_ft
            order_2x = (
                2 * order if isinstance(order, int) else int(round(2 * order))
            )
            return _postprocess_coulomb_result(
                quiver=quiver,
                res=[1] + [0] * max(0, order_2x),
                order=order,
                as_list=as_list,
                eff_refined=False,
                unrefine_nodes=unrefine_nodes,
                fugacities=fugacities,
                double_charge=double_charge,
                branch="coulomb",
                has_ortho=has_ortho,
                baryonic_flux=baryonic_flux,
            )
        if len(gauge_comps) > 1:
            import copy

            from ....quiver import Quiver as _QuiverCls

            if warn:
                _warn_quiver_quality(quiver, warn=warn, stacklevel=4)

            order_2x = (
                2 * order if isinstance(order, int) else int(round(2 * order))
            )
            is_unref_fast = (
                not bool(eff_refined) and not b_pack and fugacities is None
            )
            acc_ints: list[int] | None = None
            t_sym_c = sp.Symbol("t", positive=True)
            max_t_deg = (
                sp.Integer(order_2x)
                if double_charge
                else sp.Rational(order_2x, 2)
            )
            acc_deg_b: dict[sp.Expr, dict[sp.Expr, sp.Expr]] = {
                sp.Integer(0): {sp.Integer(1): sp.Integer(1)}
            }
            for comp_nodes in gauge_comps:
                orig_to_local = {u: idx_l for idx_l, u in enumerate(comp_nodes)}
                local_to_orig = {idx_l: u for u, idx_l in orig_to_local.items()}
                comp_node_objs = [
                    copy.copy(quiver.graph.nodes[u]["data"]) for u in comp_nodes
                ]
                comp_edges: list[Any] = []
                for u, v, edata in quiver.graph.edges(data=True):
                    if u in orig_to_local and v in orig_to_local:
                        u_lo, u_hi = (u, v) if u <= v else (v, u)
                        comp_edges.append(
                            (
                                orig_to_local[u_lo],
                                orig_to_local[u_hi],
                                edata.get("weight", 1),
                            )
                        )
                for he in _get_quiver_hyperedges(quiver):
                    he_ns = he.get("nodes", ())
                    if he_ns and all(u in orig_to_local for u in he_ns):
                        comp_edges.append(
                            (
                                tuple(orig_to_local[u] for u in he_ns),
                                he.get("multiplicity", 1),
                                he.get("charges"),
                                he.get("matter", "full"),
                                he.get("reps"),
                            )
                        )
                comp_q = _QuiverCls(
                    comp_node_objs,
                    comp_edges,
                    graph_type=getattr(quiver, "graph_type", "A"),
                )
                if isinstance(decoupling_node, bool) or decoupling_node is None:
                    comp_dec: Any = decoupling_node
                elif isinstance(decoupling_node, (int, np.integer)):
                    comp_dec = orig_to_local.get(int(decoupling_node), False)
                elif isinstance(decoupling_node, (list, tuple, set, frozenset)):
                    m_decs = [
                        orig_to_local[int(u)]
                        for u in decoupling_node
                        if int(u) in orig_to_local
                    ]
                    comp_dec = (
                        m_decs[0]
                        if len(m_decs) == 1
                        else (m_decs if m_decs else False)
                    )
                else:
                    comp_dec = False

                if isinstance(half_integer, bool) or half_integer is None:
                    comp_hi: Any = half_integer
                else:
                    m_hi = [
                        orig_to_local[u] for u in comp_nodes if u in shift_mask
                    ]
                    comp_hi = m_hi if m_hi else False

                comp_mf = (
                    {
                        orig_to_local[u]: v
                        for u, v in max_flux.items()
                        if u in orig_to_local
                    }
                    if isinstance(max_flux, dict)
                    else max_flux
                )
                if cyclic_quotient is None or isinstance(
                    cyclic_quotient, (int, np.integer)
                ):
                    comp_cq: Any = cyclic_quotient
                elif isinstance(cyclic_quotient, Mapping):
                    m_cq_map = {
                        orig_to_local[int(u)]: int(d)
                        for u, d in cyclic_quotient.items()
                        if int(u) in orig_to_local
                    }
                    comp_cq = m_cq_map if m_cq_map else None
                else:
                    m_cq_seq = [
                        orig_to_local[int(u)]
                        for u in cyclic_quotient
                        if int(u) in orig_to_local
                    ]
                    comp_cq = m_cq_seq if m_cq_seq else None

                if baryonic_flux is None or isinstance(baryonic_flux, bool):
                    comp_bf: Any = baryonic_flux
                elif baryonic_fixed:
                    m_bf_map = {
                        orig_to_local[u]: m_b
                        for u, m_b in baryonic_fixed.items()
                        if u in orig_to_local
                    }
                    comp_bf = m_bf_map if m_bf_map else None
                else:
                    m_bf_seq = [
                        orig_to_local[u]
                        for u in sorted(baryonic_sum_nodes)
                        if u in orig_to_local
                    ]
                    comp_bf = m_bf_seq if m_bf_seq else None

                if is_unref_fast:
                    comp_raw = hilbert_series_coulomb_branch(
                        comp_q,
                        order=order,
                        refined=False,
                        as_list=True,
                        max_flux=comp_mf,
                        decoupling_node=comp_dec,
                        double_charge=double_charge,
                        max_mem_gb=max_mem_gb,
                        dp_width_threshold=dp_width_threshold,
                        dp_state_threshold=dp_state_threshold,
                        num_cpus=num_cpus,
                        force_dfs=force_dfs,
                        half_integer=comp_hi,
                        cyclic_quotient=comp_cq,
                        baryonic_flux=comp_bf,
                        ungauge_mode=ungauge_mode,
                        method=method,
                        warn=False,
                    )
                    comp_ints = [int(x) for x in comp_raw[: order_2x + 1]]
                    if len(comp_ints) < order_2x + 1:
                        comp_ints.extend([0] * (order_2x + 1 - len(comp_ints)))
                    if acc_ints is None:
                        acc_ints = comp_ints
                    else:
                        new_acc = [0] * (order_2x + 1)
                        for i_a, val_a in enumerate(acc_ints):
                            if val_a == 0:
                                continue
                            lim_b = order_2x + 1 - i_a
                            for i_b in range(lim_b):
                                new_acc[i_a + i_b] += val_a * comp_ints[i_b]
                        acc_ints = new_acc
                else:
                    if isinstance(eff_refined, (bool, str)):
                        comp_ref_arg: Any = eff_refined
                    else:
                        m_refs = [
                            orig_to_local[int(u)]
                            for u in eff_refined
                            if int(u) in orig_to_local
                        ]
                        comp_ref_arg = m_refs if m_refs else False

                    if unrefine_nodes is None:
                        comp_unref_arg: Any = None
                    elif isinstance(unrefine_nodes, (int, np.integer)):
                        comp_unref_arg = (
                            [orig_to_local[int(unrefine_nodes)]]
                            if int(unrefine_nodes) in orig_to_local
                            else None
                        )
                    else:
                        m_unr = [
                            orig_to_local[int(u)]
                            for u in unrefine_nodes
                            if int(u) in orig_to_local
                        ]
                        comp_unref_arg = m_unr if m_unr else None

                    comp_sr = hilbert_series_coulomb_branch(
                        comp_q,
                        order=order,
                        refined=comp_ref_arg,
                        unrefine_nodes=comp_unref_arg,
                        fugacities=None,
                        as_list=False,
                        max_flux=comp_mf,
                        decoupling_node=comp_dec,
                        double_charge=double_charge,
                        max_mem_gb=max_mem_gb,
                        dp_width_threshold=dp_width_threshold,
                        dp_state_threshold=dp_state_threshold,
                        num_cpus=num_cpus,
                        force_dfs=force_dfs,
                        half_integer=comp_hi,
                        cyclic_quotient=comp_cq,
                        baryonic_flux=comp_bf,
                        ungauge_mode=ungauge_mode,
                        method=method,
                        warn=False,
                    )
                    assert isinstance(comp_sr, SeriesResult)
                    c_expr = comp_sr.expr
                    step1_sub: dict[sp.Symbol, sp.Symbol] = {}
                    step2_sub: dict[sp.Symbol, sp.Symbol] = {}
                    for idx_l, u_orig in local_to_orig.items():
                        for pref in ("z", "b"):
                            tmp_s = sp.Symbol(
                                f"_tmp_{pref}_{u_orig}", positive=True
                            )
                            orig_s = sp.Symbol(
                                f"{pref}{u_orig}", positive=True
                            )
                            step1_sub[
                                sp.Symbol(f"{pref}{idx_l}", positive=True)
                            ] = tmp_s
                            step1_sub[sp.Symbol(f"{pref}{idx_l}")] = tmp_s
                            step2_sub[tmp_s] = orig_s
                    for sym_c in c_expr.free_symbols:
                        m_xc = re.match(r"^x(\d+)(_\d+)?$", sym_c.name)
                        if m_xc is not None:
                            idx_l_x = int(m_xc.group(1))
                            sfx_x = m_xc.group(2) or ""
                            if idx_l_x in local_to_orig:
                                u_orig_x = local_to_orig[idx_l_x]
                                tmp_x = sp.Symbol(
                                    f"_tmp_x_{u_orig_x}{sfx_x}", positive=True
                                )
                                orig_x = sp.Symbol(
                                    f"x{u_orig_x}{sfx_x}", positive=True
                                )
                                step1_sub[sym_c] = tmp_x
                                step2_sub[tmp_x] = orig_x
                    if c_expr.free_symbols:
                        c_expr = c_expr.xreplace(step1_sub).xreplace(step2_sub)

                    comp_b: dict[sp.Expr, dict[sp.Expr, sp.Expr]] = {}
                    for term in sp.Add.make_args(sp.expand(c_expr)):
                        coeff_t, rest_t = term.as_coeff_Mul()
                        if coeff_t == 0:
                            continue
                        p_d = rest_t.as_powers_dict()
                        t_d = p_d.get(t_sym_c, sp.Integer(0))
                        if t_d > max_t_deg:
                            continue
                        z_mon = sp.Mul(
                            *(
                                s_k**e_k
                                for s_k, e_k in p_d.items()
                                if s_k != t_sym_c and e_k != 0
                            )
                        )
                        b_td = comp_b.setdefault(t_d, {})
                        b_td[z_mon] = b_td.get(z_mon, sp.Integer(0)) + coeff_t

                    next_acc_b: dict[sp.Expr, dict[sp.Expr, sp.Expr]] = {}
                    for d1, m1 in acc_deg_b.items():
                        for d2, m2 in comp_b.items():
                            d_sum = d1 + d2
                            if d_sum > max_t_deg:
                                continue
                            b_out = next_acc_b.setdefault(d_sum, {})
                            for zm1, c1 in m1.items():
                                for zm2, c2 in m2.items():
                                    zm_p = zm1 * zm2
                                    nv = b_out.get(zm_p, sp.Integer(0)) + (
                                        c1 * c2
                                    )
                                    if nv != 0:
                                        b_out[zm_p] = nv
                                    else:
                                        b_out.pop(zm_p, None)
                    acc_deg_b = {d: b for d, b in next_acc_b.items() if b}

            if is_unref_fast:
                assert acc_ints is not None
                _warn_if_unexpected_c0(
                    quiver, acc_ints, warn=warn, stacklevel=3
                )
                return _postprocess_coulomb_result(
                    quiver=quiver,
                    res=acc_ints,
                    order=order,
                    as_list=as_list,
                    eff_refined=False,
                    unrefine_nodes=unrefine_nodes,
                    fugacities=fugacities,
                    double_charge=double_charge,
                    branch="coulomb",
                    has_ortho=has_ortho,
                    baryonic_flux=baryonic_flux,
                )

            out_terms: list[sp.Expr] = []
            for d_k, m_k in sorted(
                acc_deg_b.items(), key=lambda item: float(item[0])
            ):
                t_pow = t_sym_c**d_k if d_k != 0 else sp.Integer(1)
                for zm_k, c_k in m_k.items():
                    if c_k != 0:
                        out_terms.append(c_k * zm_k * t_pow)
            acc_expr_tot = sp.Add(*out_terms) if out_terms else sp.Integer(0)
            _warn_if_unexpected_c0(
                quiver, acc_expr_tot, warn=warn, stacklevel=3
            )
            return _postprocess_coulomb_result(
                quiver=quiver,
                res=acc_expr_tot,
                order=order,
                as_list=as_list,
                eff_refined=eff_refined,
                unrefine_nodes=unrefine_nodes,
                fugacities=fugacities,
                double_charge=double_charge,
                branch="coulomb",
                has_ortho=has_ortho,
                baryonic_flux=baryonic_flux,
            )

    if isinstance(decoupling_node, (list, tuple, set, frozenset)):
        dec_list = [int(u) for u in decoupling_node]
        decoupling_node = (
            dec_list[0]
            if len(dec_list) == 1
            else (dec_list if dec_list else False)
        )

    bary_nodes_all = set(baryonic_fixed) | set(baryonic_sum_nodes)
    has_hl_cont_ref, hl_refined_unitary_nodes = (
        _inspect_hl_continuous_refinement(
            quiver,
            method,
            eff_refined,
            unrefine_nodes,
            fugacities,
            max_flux,
            cc_nodes=all_cc_union if all_cc_union else None,
            baryonic_nodes=bary_nodes_all if bary_nodes_all else None,
            has_constraints=bool(norm_constraints),
        )
    )
    is_symbolic_cb = bool(b_pack) or has_hl_cont_ref

    if has_ortho and has_unitary and bool(eff_refined):
        all_unitary_gauge = {
            int(u)
            for u in quiver.graph.nodes()
            if not quiver.graph.nodes[u]["data"].is_flavor
            and getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
        }
        if not has_hl_cont_ref:
            _emit_user_warning(
                "Continuous topological fugacities for unitary nodes are "
                "currently not implemented in mixed orthosymplectic-unitary "
                "quivers; refinement is evaluated purely via the discrete Z2 "
                "fugacity 'w'.",
                warn=warn,
                stacklevel=2,
            )
        elif all_unitary_gauge - hl_refined_unitary_nodes:
            _emit_user_warning(
                "Continuous topological fugacities for non-tail unitary nodes "
                "are currently not implemented in mixed "
                "orthosymplectic-unitary quivers; refinement includes the "
                "discrete Z2 fugacity 'w' together with continuous "
                "Hall-Littlewood fugacities associated to recognized "
                "T_rho[G] tails.",
                warn=warn,
                stacklevel=2,
            )

    def _run_single_sector(
        hi_arg: Any,
        cc_set: set[int] | None,
        fref_map: dict[int, int] | None,
        warn_flag: bool,
        *,
        f_scale: int = 1,
        c_map: Mapping[int, int] | None = None,
    ) -> list[Any] | sp.Expr:
        """Evaluate a single flux and discrete-gauging sector.

        Args:
            hi_arg (Any): Half-integer sector specification.
            cc_set (set[int] | None): Active charge-conjugation node set.
            fref_map (dict[int, int] | None): Active flavor-reflection code map.
            warn_flag (bool): Whether to emit quality warnings.
            f_scale (int, optional): Magnetic flux scale `k >= 1`. Defaults to
                `1`.
            c_map (Mapping[int, int] | None, optional): Per-node `Z_k` coset
                residue map. Defaults to `None`.

        Returns:
            list[Any] | sp.Expr: Sector Hilbert series.
        """
        if norm_constraints:
            return _eval_coulomb_sector_with_constraints(
                quiver,
                norm_constraints,
                order,
                max_flux,
                decoupling_node,
                as_list and not is_symbolic_cb,
                max_mem_gb,
                dp_width_threshold,
                dp_state_threshold,
                num_cpus,
                force_dfs,
                False if has_ortho else eff_refined,
                unrefine_nodes,
                fugacities,
                hi_arg,
                double_charge,
                ungauge_mode,
                cc_set,
                flavor_refs=fref_map,
                group_elements=None,
                flux_scale=f_scale,
                coset_map=c_map,
                baryonic_flux=baryonic_flux,
                warn=warn_flag,
            )
        sec_ref = (
            eff_refined
            if (has_ortho and has_hl_cont_ref)
            else (
                False
                if (has_ortho or (use_half_integer and not use_cyclic))
                else eff_refined
            )
        )
        base_sec = _evaluate_hs_coulomb(
            quiver,
            max_flux,
            order,
            decoupling_node,
            as_list and not is_symbolic_cb,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            sec_ref,
            half_integer=hi_arg,
            double_charge=double_charge,
            unrefine_nodes=unrefine_nodes,
            fugacities=fugacities,
            flux_scale=f_scale,
            coset_map=c_map,
            baryonic_flux=baryonic_flux,
            warn=warn_flag,
            ungauge_mode=ungauge_mode,
            _charge_conj_nodes=cc_set,
            _flavor_refs=fref_map,
            method=method,
        )
        if hi_arg is False and c_map is None and cc_set:
            even_cc_comps = _even_unframed_cc_components(
                quiver, cc_set, decoupling_node
            )
            if even_cc_comps:
                import itertools

                for r_sub in range(1, len(even_cc_comps) + 1):
                    for comb_c in itertools.combinations(even_cc_comps, r_sub):
                        sh_union = frozenset().union(*comb_c)
                        extra_sec = _evaluate_hs_coulomb(
                            quiver,
                            max_flux,
                            order,
                            decoupling_node,
                            as_list and not is_symbolic_cb,
                            max_mem_gb,
                            dp_width_threshold,
                            dp_state_threshold,
                            num_cpus,
                            force_dfs,
                            sec_ref,
                            half_integer=sh_union,
                            double_charge=double_charge,
                            unrefine_nodes=unrefine_nodes,
                            fugacities=fugacities,
                            baryonic_flux=baryonic_flux,
                            warn=False,
                            ungauge_mode=ungauge_mode,
                            _charge_conj_nodes=cc_set,
                            _flavor_refs=fref_map,
                            method=method,
                        )
                        if isinstance(base_sec, list) and isinstance(
                            extra_sec, list
                        ):
                            base_sec = [
                                a + b
                                for a, b in zip(
                                    base_sec, extra_sec, strict=False
                                )
                            ]
                        else:
                            base_sec = sp.expand(base_sec + extra_sec)
        return base_sec

    if use_cyclic:
        if decoupling_node is None and not any(
            not quiver.graph.nodes[u]["data"].is_flavor
            and getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
            for u in quiver.graph.nodes()
        ):
            decoupling_node = False
        order_2x_cyc = (
            2 * order if isinstance(order, int) else int(round(2 * order))
        )
        is_cyc_symbolic = (
            bool(eff_refined) and (not has_ortho or has_hl_cont_ref)
        ) or bool(b_pack)

        def _eval_cyclic_elem(
            cc_s: set[int] | None,
            fref_s: dict[int, int] | None,
            w_f: bool,
        ) -> list[Any] | sp.Expr:
            """Evaluate all `Z_k` cyclic flux cosets for one discrete element.

            Args:
                cc_s (set[int] | None): Active charge-conjugation node set.
                fref_s (dict[int, int] | None): Active flavor-reflection map.
                w_f (bool): Whether to emit quality warnings on index 0.

            Returns:
                list[Any] | sp.Expr: Summed cyclic-coset sector series.
            """
            c_sc, c_maps = (
                (cyclic_scale_0, cyclic_cosets_0)
                if not cc_s
                else _resolve_cyclic_flux_cosets(
                    quiver, cyclic_quotient, cc_nodes=cc_s
                )
            )
            sectors = [
                _run_single_sector(
                    False,
                    cc_s,
                    fref_s,
                    warn and w_f and idx_c == 0,
                    f_scale=c_sc,
                    c_map=cm,
                )
                for idx_c, cm in enumerate(c_maps)
            ]
            if (
                has_ortho
                and bool(eff_refined)
                and c_sc == 2
                and len(sectors) > 1
            ):
                hs_0 = sectors[0]
                hs_sh = _sum_coset_sectors(
                    sectors[1:],
                    as_list=as_list and not is_cyc_symbolic,
                    order_2x=order_2x_cyc,
                )
                return _combine_flux_series(
                    hs_0,
                    hs_sh,
                    as_list=as_list and not is_cyc_symbolic,
                    refined=True,
                )
            return _sum_coset_sectors(
                sectors,
                as_list=as_list and not is_cyc_symbolic,
                order_2x=order_2x_cyc,
            )

        res = _average_over_dg_elements(
            _eval_cyclic_elem,
            dg_elements,
            as_list=as_list and not is_cyc_symbolic,
        )
    elif use_half_integer:
        if decoupling_node is None and not any(
            not quiver.graph.nodes[u]["data"].is_flavor
            and getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
            for u in quiver.graph.nodes()
        ):
            decoupling_node = False
        order_2x_hi = (
            2 * order if isinstance(order, int) else int(round(2 * order))
        )

        def _eval_half_elem(
            cc_s: set[int] | None,
            fref_s: dict[int, int] | None,
            _w_f: bool,
        ) -> list[Any] | sp.Expr:
            """Evaluate half-integer cosets for a single discrete element.

            Args:
                cc_s (set[int] | None): Active charge-conjugation node set.
                fref_s (dict[int, int] | None): Active flavor-reflection map.
                _w_f (bool): Unused warning flag.

            Returns:
                list[Any] | sp.Expr: Summed shifted-coset sector series.
            """
            el_cosets = (
                cosets
                if not cc_s
                else _resolve_half_integer_cosets(
                    quiver,
                    True if half_integer in (None, True) else half_integer,
                    cc_nodes=cc_s,
                )
            )
            if not el_cosets:
                return (
                    [0] * (order_2x_hi + 1)
                    if (as_list and not is_symbolic_cb)
                    else sp.Integer(0)
                )
            return _sum_coset_sectors(
                [
                    _run_single_sector(frozenset(s_c), cc_s, fref_s, False)
                    for s_c in el_cosets
                ],
                as_list=as_list and not is_symbolic_cb,
                order_2x=order_2x_hi,
            )

        hs_int = _average_over_dg_elements(
            lambda cc_s, f_s, w_f: _run_single_sector(
                False, cc_s, f_s, warn and w_f
            ),
            dg_elements,
            as_list=as_list and not is_symbolic_cb,
        )
        hs_half = _average_over_dg_elements(
            _eval_half_elem,
            dg_elements,
            as_list=as_list and not is_symbolic_cb,
        )
        res = _combine_flux_series(
            hs_int,
            hs_half,
            as_list=as_list and not is_symbolic_cb,
            refined=bool(eff_refined),
        )
    else:
        res = _average_over_dg_elements(
            lambda cc_s, f_s, w_f: _run_single_sector(
                False, cc_s, f_s, warn and w_f
            ),
            dg_elements,
            as_list=as_list and not is_symbolic_cb,
        )

    _warn_if_unexpected_c0(quiver, res, warn=warn, stacklevel=3)
    return _postprocess_coulomb_result(
        quiver=quiver,
        res=res,
        order=order,
        as_list=as_list,
        eff_refined=(
            False
            if (
                has_ortho
                and not has_hl_cont_ref
                and not use_half_integer
                and not (use_cyclic and cyclic_scale_0 == 2)
            )
            else eff_refined
        ),
        unrefine_nodes=unrefine_nodes,
        fugacities=fugacities,
        double_charge=double_charge,
        branch="coulomb",
        has_ortho=has_ortho,
        baryonic_flux=baryonic_flux,
    )


@_with_quiver_hs_kwargs(
    excluded_keys=frozenset(
        {
            "branch",
            "wreathed",
            "max_terms",
            "verbose",
            "slansky",
            "parity",
            "discrete_theta",
            "flavor_reflection",
        }
    )
)
def hilbert_series_coulomb_branch_wreathed(
    quiver: Quiver,
    order: int | float | None = 10,
    refined: bool | Sequence[int] | set[int] | str | None = None,
    as_list: bool = False,
    group: str | list | None = None,
    subgroup: str | list | None = None,
    generators: list | None = None,
    max_flux: int | dict[int, int] | None = None,
    decoupling_node: int | bool | None = None,
    double_charge: bool = False,
    max_mem_gb: float = 0.0,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
    num_cpus: int = 1,
    force_dfs: bool = False,
    unrefine_nodes: Sequence[int] | int | None = None,
    fugacities: dict | Sequence | None = None,
    half_integer: (
        bool
        | Sequence[int]
        | set[int]
        | frozenset[int]
        | dict[int, int | bool]
        | None
    ) = None,
    cyclic_quotient: int | Sequence[int] | Mapping[int, int] | None = None,
    ungauge_mode: str = "standard",
    lattice_constraints: Sequence[dict[str, Any]] | None = None,
    discrete_gauging: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
    method: str = "auto",
    *,
    warn: bool = True,
) -> list | SeriesResult:
    """Computes Wreathed Coulomb Branch Hilbert Series of quiver theory.

    Averages the twisted monopole formula over conjugacy classes of a discrete
    diagram automorphism subgroup `Gamma <= Aut(Q)`. On unitary quivers,
    per-cycle magnetic trace parities `(-1)^{w_eff(g, c) * sum_a m_{c,a}}` are
    determined from the abelianized Bullimore--Dimofte--Gaiotto chiral-ring
    2-cocycle in `H^2(Gamma, Hom(Lambda_top, Z_2))` (reproducing the 2-cycle
    edge-cutting rule on involutions and star quivers). When `decoupling_node`
    is `None` or `True` and no `Gamma`-fixed primitive long `U(N)` gauge node
    exists, an admissible primitive `g`-cycle is decoupled per twisted sector.

    Args:
        quiver (Quiver): The quiver diagram object.
        order (int | float | None): The maximum order of the t expansion.
            Defaults to 10.
        refined (bool | Sequence[int] | set[int] | str | None, optional): If
            True, retains global symmetry fugacities (or `'w'` for discrete
            `Z_2` parity only). If a sequence or set of node indices is
            provided, refines only those nodes. Defaults to `None` (inherits
            `quiver.hs_kwargs.get("refined", False)`).
        as_list (bool): If True, returns a list of coefficients. If False,
            returns a `SeriesResult` object. Defaults to False.
        group (str | list | None, optional): Explicit group elements
            (permutations) or subgroup name to average over.
        subgroup (str | list | None, optional): Alias for `group` specifying
            the discrete wreathing subgroup. Defaults to None.
        generators (list | None, optional): Group generators to construct the
            group if not provided.
        max_flux (int | dict[int, int] | None, optional): Uniform magnetic
            flux cutoff, per-node `{node_idx: bound}` mapping, or `None` for
            automatic lacing-scaled per-node bounds. Defaults to `None`.
        decoupling_node (int | bool | None, optional): Gauge node index or
            boolean selector for decoupling an overall `U(1)` gauge factor.
            Defaults to `None`.
        double_charge (bool, optional): If True, rescales the R-charge
            grading `t -> t^2` so half-integer conformal dimensions map to
            integer powers. Defaults to False.
        max_mem_gb (float): Maximum memory in GB allowed for the DP state
            space (0.0 disables the cap). Defaults to 0.0.
        dp_width_threshold (int): Max dependency width before switching to DFS.
            Defaults to 5.
        dp_state_threshold (int): Max expected DP states before switching to
            DFS. Defaults to 1000000.
        num_cpus (int): Number of CPU threads to use for parallel execution.
            Defaults to 1.
        force_dfs (bool): If True, forces the use of the DFS algorithm.
            Defaults to False.
        unrefine_nodes (Sequence[int] | int | None, optional): Gauge node
            index or indices whose topological fugacity is set to 1 during
            kernel evaluation. Defaults to None.
        fugacities (dict | Sequence | None, optional): Custom topological
            fugacity names or symbols. Defaults to None.
        half_integer (bool | Sequence[int] | set[int] | dict | None, optional):
            Half-integer magnetic flux sector specification. If `True`, sums
            over both integer and Dirac-admissible half-integer flux sectors.
            If a sequence, set, or `{node_id: phase}` mapping is given,
            shifts only the specified Dirac-admissible subset of gauge nodes
            by `1/2` in the nontrivial coset. If `False`, sums only over the
            integer flux sector. If `None`, defaults to `True` when
            orthosymplectic gauge nodes are present without any `SO(2r+1)`
            gauge nodes, and `False` otherwise. Defaults to `None`.
        cyclic_quotient (int | Sequence[int] | Mapping[int, int] | None):
            Cyclic center-quotient magnetic flux coset specification (`None`,
            integer `k >= 1`, sequence of gauge node indices, or
            `{node_id: divisor}` mapping). Defaults to `None`.
        ungauge_mode (str, optional): Overall `U(1)` gauge-fixing convention,
            either `'standard'` or `'fixed-charge'`. Defaults to `'standard'`.
        lattice_constraints (Sequence[dict[str, Any]] | None, optional):
            Linear determinant/trace constraints on `U(N)` gauge nodes.
            Defaults to `None`.
        discrete_gauging (dict | Sequence | None, optional): Discrete
            outer-automorphism gauging specification. Defaults to `None`.
        method (str, optional): Coulomb branch evaluation strategy (`'auto'`,
            `'monopole'`, or `'hall_littlewood'`). Defaults to `'auto'`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`s
            (`UserWarning`) for `'Ugly'` or `'Bad'` quiver balance or mixed
            orthosymplectic-unitary refinement. Defaults to `True`.

    Returns:
        list | SeriesResult: Averaged twisted Coulomb branch Hilbert series.

    Raises:
        ValueError: If `group` / `subgroup` / `generators` do not form a valid
            automorphism subgroup of `quiver`, or if `Gamma` has a discrete
            wreathing anomaly (`H^2(Gamma, Hom(Lambda_top, Z_2)) != 0`).
    """
    _validate_coulomb_method_and_refined(method, refined)
    order = _validate_hs_order(order)
    max_mem_gb = _validate_max_mem_gb(max_mem_gb)
    with _configure_numba_threads(num_cpus, warn=warn) as eff_num_cpus:
        return _hilbert_series_coulomb_branch_wreathed_impl(
            quiver=quiver,
            order=order,
            refined=refined,
            as_list=as_list,
            group=group,
            subgroup=subgroup,
            generators=generators,
            max_flux=max_flux,
            decoupling_node=decoupling_node,
            double_charge=double_charge,
            max_mem_gb=max_mem_gb,
            dp_width_threshold=dp_width_threshold,
            dp_state_threshold=dp_state_threshold,
            num_cpus=eff_num_cpus,
            force_dfs=force_dfs,
            unrefine_nodes=unrefine_nodes,
            fugacities=fugacities,
            half_integer=half_integer,
            cyclic_quotient=cyclic_quotient,
            ungauge_mode=ungauge_mode,
            lattice_constraints=lattice_constraints,
            discrete_gauging=discrete_gauging,
            warn=warn,
            method=method,
        )


def _hilbert_series_coulomb_branch_wreathed_impl(
    quiver: Quiver,
    order: int | float,
    refined: bool | Sequence[int] | set[int] | str | None,
    as_list: bool,
    group: str | list | None,
    subgroup: str | list | None,
    generators: list | None,
    max_flux: int | dict[int, int] | None,
    decoupling_node: int | bool | None,
    double_charge: bool,
    max_mem_gb: float,
    dp_width_threshold: int,
    dp_state_threshold: int,
    num_cpus: int,
    force_dfs: bool,
    unrefine_nodes: Sequence[int] | int | None,
    fugacities: dict[Any, Any] | Sequence[Any] | None,
    half_integer: bool | Sequence[int] | set[int] | dict[int, Any] | None,
    cyclic_quotient: int | Sequence[int] | Mapping[int, int] | None,
    ungauge_mode: str,
    lattice_constraints: Sequence[dict[str, Any]] | None,
    discrete_gauging: dict[str, Any] | Sequence[dict[str, Any]] | None,
    warn: bool,
    method: str = "auto",
) -> list | SeriesResult:
    """Internal worker for `hilbert_series_coulomb_branch_wreathed`.

    Args:
        quiver (Quiver): Quiver graph representation.
        order (int | float): Validated non-negative truncation order.
        refined (bool | Sequence[int] | set[int] | str | None): Refinement
            selector.
        as_list (bool): Whether to return raw coefficient list.
        group (str | list | None): Discrete wreathing group.
        subgroup (str | list | None): Alias for `group`.
        generators (list | None): Explicit wreathing generators.
        max_flux (int | dict[int, int] | None): Per-node or uniform flux bound.
        decoupling_node (int | bool | None): Overall `U(1)` decoupling target.
        double_charge (bool): Whether to use `2*Delta` grading exponents.
        max_mem_gb (float): Validated memory cap in gigabytes.
        dp_width_threshold (int): Max frontier width before switching to DFS.
        dp_state_threshold (int): Max state estimate before switching to DFS.
        num_cpus (int): Validated and clamped CPU thread count.
        force_dfs (bool): Whether to force DFS summation.
        unrefine_nodes (Sequence[int] | int | None): Unrefined node subset.
        fugacities (dict[Any, Any] | Sequence[Any] | None): Fugacity mapping.
        half_integer (bool | Sequence[int] | set[int] | dict | None): Coset
            selector.
        cyclic_quotient (int | Sequence[int] | Mapping[int, int] | None):
            Cyclic center-quotient magnetic flux coset specification.
        ungauge_mode (str): Overall `U(1)` fixing convention.
        lattice_constraints (Sequence[dict[str, Any]] | None): Lattice
            constraints.
        discrete_gauging (dict | Sequence | None): Discrete gauging spec.
        warn (bool): Whether to emit diagnostic warnings.
        method (str, optional): Coulomb branch evaluation strategy. Defaults
            to `'auto'`.

    Returns:
        list | SeriesResult: Averaged twisted Coulomb branch Hilbert series.

    Raises:
        ValueError: If `half_integer` and `cyclic_quotient` are both active.
    """
    from mqtools.analysis import _resolve_wreathing_group

    if refined is None:
        refined = False

    if subgroup is not None and group is None:
        group = subgroup

    quiver, cc_gens, flavor_refs, _has_dg = _normalize_discrete_gauging(
        quiver, discrete_gauging
    )
    _validate_exceptional_ad_dirac_quantization(quiver)
    dg_elements = _expand_dg_generators(cc_gens, flavor_refs)
    all_cc_union: set[int] = set().union(*(cc_s for cc_s, _ in dg_elements))
    norm_constraints = _normalize_lattice_constraints(
        quiver, lattice_constraints
    )

    group_elements = _resolve_wreathing_group(
        quiver, group=group, generators=generators
    )

    eff_refined: bool | Sequence[int] | set[int] = refined
    if fugacities is not None and refined is False and unrefine_nodes is None:
        if isinstance(fugacities, dict):
            int_keys = [
                int(k)
                for k in fugacities
                if isinstance(k, (int, np.integer)) and not isinstance(k, bool)
            ]
            eff_refined = int_keys if int_keys else True
        else:
            eff_refined = True

    has_ortho = False
    has_unitary = False
    has_any_gauge = False
    for n in quiver.graph.nodes():
        node_data = quiver.graph.nodes[n]["data"]
        if not getattr(node_data, "is_flavor", False):
            has_any_gauge = True
            alg = getattr(node_data, "algebra", "U")
            if alg in ("SO", "USp"):
                has_ortho = True
            elif alg == "U":
                has_unitary = True

    use_cyclic = (cyclic_quotient is not None) or (
        _has_intrinsic_cyclic_quotient(quiver)
    )
    if use_cyclic:
        if half_integer not in (None, False) and cyclic_quotient not in (
            None,
            1,
        ):
            raise ValueError(
                "Cannot combine explicit half_integer and cyclic_quotient; "
                "use cyclic_quotient alone."
            )
        cyclic_scale_w, cyclic_cosets_w = _resolve_cyclic_flux_cosets(
            quiver,
            cyclic_quotient,
            cc_nodes=all_cc_union if all_cc_union else None,
        )
        cosets: list[set[int]] = []
        use_half_integer = False
    else:
        cyclic_scale_w = 1
        cyclic_cosets_w = [{}]
        cosets = _resolve_half_integer_cosets(
            quiver,
            half_integer,
            cc_nodes=all_cc_union if half_integer is None else None,
        )
        use_half_integer = len(cosets) > 0

    if not has_any_gauge and not norm_constraints:
        k_ft_w = int(getattr(quiver, "free_twisted_hypers", 0))
        if k_ft_w > 0:
            sr_ft_w = free_hypers_hilbert_series(
                k_ft_w,
                order=order,
                quotient=getattr(quiver, "free_twisted_hypers_quotient", None),
                double_charge=double_charge,
                refined=bool(eff_refined),
                grading_var=sp.Symbol("t", positive=True),
                branch="wreathed_coulomb",
            )
            if as_list:
                return sr_ft_w.to_list(
                    order=sr_ft_w.order,
                    half_steps=(
                        (not double_charge) if not bool(eff_refined) else None
                    ),
                )
            return sr_ft_w

    has_hl_cont_ref_w, hl_refined_unitary_nodes_w = (
        _inspect_hl_continuous_refinement(
            quiver,
            method,
            eff_refined,
            unrefine_nodes,
            fugacities,
            max_flux,
            cc_nodes=all_cc_union if all_cc_union else None,
            has_constraints=bool(norm_constraints),
        )
    )
    is_symbolic_w = has_hl_cont_ref_w

    if has_ortho and has_unitary and bool(eff_refined):
        all_unitary_gauge_w = {
            int(u)
            for u in quiver.graph.nodes()
            if not quiver.graph.nodes[u]["data"].is_flavor
            and getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
        }
        if not has_hl_cont_ref_w:
            _emit_user_warning(
                "Continuous topological fugacities for unitary nodes are "
                "currently not implemented in mixed orthosymplectic-unitary "
                "quivers; refinement is evaluated purely via the discrete Z2 "
                "fugacity 'w'.",
                warn=warn,
                stacklevel=2,
            )
        elif all_unitary_gauge_w - hl_refined_unitary_nodes_w:
            _emit_user_warning(
                "Continuous topological fugacities for non-tail unitary nodes "
                "are currently not implemented in mixed "
                "orthosymplectic-unitary quivers; refinement includes the "
                "discrete Z2 fugacity 'w' together with continuous "
                "Hall-Littlewood fugacities associated to recognized "
                "T_rho[G] tails.",
                warn=warn,
                stacklevel=2,
            )

    def _run_wreathed_sector(
        hi_arg: Any,
        cc_set: set[int] | None,
        fref_map: dict[int, int] | None,
        warn_flag: bool,
        *,
        f_scale: int = 1,
        c_map: Mapping[int, int] | None = None,
    ) -> list[Any] | sp.Expr:
        """Evaluate a single wreathed flux and discrete-gauging sector.

        Args:
            hi_arg (Any): Half-integer sector specification.
            cc_set (set[int] | None): Active charge-conjugation node set.
            fref_map (dict[int, int] | None): Active flavor-reflection code map.
            warn_flag (bool): Whether to emit quality warnings.
            f_scale (int, optional): Magnetic flux scale `k >= 1`. Defaults to
                `1`.
            c_map (Mapping[int, int] | None, optional): Per-node `Z_k` coset
                residue map. Defaults to `None`.

        Returns:
            list[Any] | sp.Expr: Wreathed sector Hilbert series.
        """
        if norm_constraints:
            return _eval_coulomb_sector_with_constraints(
                quiver,
                norm_constraints,
                order,
                max_flux,
                decoupling_node,
                as_list and not is_symbolic_w,
                max_mem_gb,
                dp_width_threshold,
                dp_state_threshold,
                num_cpus,
                force_dfs,
                False if has_ortho else eff_refined,
                unrefine_nodes,
                fugacities,
                hi_arg,
                double_charge,
                ungauge_mode,
                cc_set,
                flavor_refs=fref_map,
                group_elements=group_elements,
                flux_scale=f_scale,
                coset_map=c_map,
                warn=warn_flag,
            )
        sec_ref_w = (
            eff_refined
            if (has_ortho and has_hl_cont_ref_w)
            else (
                False
                if (has_ortho or (use_half_integer and not use_cyclic))
                else eff_refined
            )
        )
        return _average_twisted_hs(
            quiver,
            group_elements,
            max_flux,
            order,
            decoupling_node,
            as_list and not is_symbolic_w,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            sec_ref_w,
            hi_arg,
            double_charge,
            unrefine_nodes=unrefine_nodes,
            fugacities=fugacities,
            flux_scale=f_scale,
            coset_map=c_map,
            warn=warn_flag,
            ungauge_mode=ungauge_mode,
            _charge_conj_nodes=cc_set,
            _flavor_refs=fref_map,
            method=method,
        )

    if use_cyclic:
        if decoupling_node is None and not any(
            not quiver.graph.nodes[u]["data"].is_flavor
            and getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
            for u in quiver.graph.nodes()
        ):
            decoupling_node = False
        order_2x_wc = (
            2 * order if isinstance(order, int) else int(round(2 * order))
        )
        is_wc_symbolic = bool(eff_refined) and (
            not has_ortho or has_hl_cont_ref_w
        )

        def _eval_wreathed_cyclic(
            cc_s: set[int] | None,
            fref_s: dict[int, int] | None,
            w_f: bool,
        ) -> list[Any] | sp.Expr:
            """Evaluate wreathed `Z_k` cyclic flux cosets for one element.

            Args:
                cc_s (set[int] | None): Active charge-conjugation node set.
                fref_s (dict[int, int] | None): Active flavor-reflection map.
                w_f (bool): Whether to emit quality warnings on index 0.

            Returns:
                list[Any] | sp.Expr: Summed wreathed cyclic-coset series.
            """
            c_sc, c_maps = (
                (cyclic_scale_w, cyclic_cosets_w)
                if not cc_s
                else _resolve_cyclic_flux_cosets(
                    quiver, cyclic_quotient, cc_nodes=cc_s
                )
            )
            sectors = [
                _run_wreathed_sector(
                    False,
                    cc_s,
                    fref_s,
                    warn and w_f and idx_c == 0,
                    f_scale=c_sc,
                    c_map=cm,
                )
                for idx_c, cm in enumerate(c_maps)
            ]
            if (
                has_ortho
                and bool(eff_refined)
                and c_sc == 2
                and len(sectors) > 1
            ):
                hs_0 = sectors[0]
                hs_sh = _sum_coset_sectors(
                    sectors[1:],
                    as_list=as_list and not is_wc_symbolic,
                    order_2x=order_2x_wc,
                )
                return _combine_flux_series(
                    hs_0,
                    hs_sh,
                    as_list=as_list and not is_wc_symbolic,
                    refined=True,
                )
            return _sum_coset_sectors(
                sectors,
                as_list=as_list and not is_wc_symbolic,
                order_2x=order_2x_wc,
            )

        res = _average_over_dg_elements(
            _eval_wreathed_cyclic,
            dg_elements,
            as_list=as_list and not is_wc_symbolic,
        )
    elif use_half_integer:
        if decoupling_node is None and not any(
            not quiver.graph.nodes[u]["data"].is_flavor
            and getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
            for u in quiver.graph.nodes()
        ):
            decoupling_node = False
        order_2x_w = (
            2 * order if isinstance(order, int) else int(round(2 * order))
        )

        def _eval_wreathed_half(
            cc_s: set[int] | None,
            fref_s: dict[int, int] | None,
            _w_f: bool,
        ) -> list[Any] | sp.Expr:
            """Evaluate wreathed half-integer cosets for one discrete element.

            Args:
                cc_s (set[int] | None): Active charge-conjugation node set.
                fref_s (dict[int, int] | None): Active flavor-reflection map.
                _w_f (bool): Unused warning flag.

            Returns:
                list[Any] | sp.Expr: Summed wreathed shifted-coset series.
            """
            el_cosets = (
                cosets
                if not cc_s
                else _resolve_half_integer_cosets(
                    quiver,
                    True if half_integer in (None, True) else half_integer,
                    cc_nodes=cc_s,
                )
            )
            if not el_cosets:
                return (
                    [0] * (order_2x_w + 1)
                    if (as_list and not is_symbolic_w)
                    else sp.Integer(0)
                )
            return _sum_coset_sectors(
                [
                    _run_wreathed_sector(frozenset(s_c), cc_s, fref_s, False)
                    for s_c in el_cosets
                ],
                as_list=as_list and not is_symbolic_w,
                order_2x=order_2x_w,
            )

        hs_int = _average_over_dg_elements(
            lambda cc_s, f_s, w_f: _run_wreathed_sector(
                False, cc_s, f_s, warn and w_f
            ),
            dg_elements,
            as_list=as_list and not is_symbolic_w,
        )
        hs_half = _average_over_dg_elements(
            _eval_wreathed_half,
            dg_elements,
            as_list=as_list and not is_symbolic_w,
        )
        res = _combine_flux_series(
            hs_int,
            hs_half,
            as_list=as_list and not is_symbolic_w,
            refined=bool(eff_refined),
        )
    else:
        res = _average_over_dg_elements(
            lambda cc_s, f_s, w_f: _run_wreathed_sector(
                False, cc_s, f_s, warn and w_f
            ),
            dg_elements,
            as_list=as_list and not is_symbolic_w,
        )

    return _postprocess_coulomb_result(
        quiver=quiver,
        res=res,
        order=order,
        as_list=as_list,
        eff_refined=(
            False
            if (
                has_ortho
                and not has_hl_cont_ref_w
                and not use_half_integer
                and not (use_cyclic and cyclic_scale_w == 2)
            )
            else eff_refined
        ),
        unrefine_nodes=unrefine_nodes,
        fugacities=fugacities,
        double_charge=double_charge,
        branch="wreathed_coulomb",
        has_ortho=has_ortho,
    )
