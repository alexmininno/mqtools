"""Core orchestration routines for Coulomb branch Hilbert series.

Provides entry points for computing unrefined and refined Coulomb branch
Hilbert series and wreathed discrete quotient averages for 3d N=4 quivers.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np
import sympy as sp

from ....physics import _get_quiver_hyperedges
from ....utils import _emit_user_warning
from ...result import SeriesResult
from ...utils.factorization import _make_branch_subgraph
from .evaluation import (
    _average_twisted_hs,
    _evaluate_hs_coulomb,
    _expand_z2_generators,
    _extract_refined_deg_buckets,
    _normalize_discrete_gauging,
    _normalize_lattice_constraints,
    _project_and_dress_lattice_constraints,
    _resolve_refined_set,
)
from .utils import (
    _resolve_half_integer_coset,
    _validate_exceptional_ad_dirac_quantization,
)


if TYPE_CHECKING:
    from mqtools.quiver import Quiver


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


def _postprocess_coulomb_result(
    quiver: Quiver,
    res: list[Any] | sp.Expr,
    order: int | float | None,
    as_list: bool,
    eff_refined: bool | Sequence[int] | set[int],
    unrefine_nodes: Sequence[int] | int | None,
    fugacities: dict[Any, Any] | Sequence[Any] | None,
    double_charge: bool,
    branch: str,
    has_ortho: bool,
) -> list[Any] | SeriesResult:
    """Wrap Coulomb branch output in SeriesResult and apply fugacities.

    Args:
        quiver (Quiver): Quiver object for which the Coulomb branch series was
            computed.
        res (list[Any] | sp.Expr): Raw coefficient list or symbolic rational
            expression returned by the Coulomb branch evaluator.
        order (int | float | None): Maximum monopole scaling dimension for
            series truncation, or `np.inf` / `None` for exact evaluation.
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

    Returns:
        list[Any] | SeriesResult: Raw coefficient list when `as_list` is
        `True`, or a wrapped `SeriesResult` instance otherwise.
    """
    if as_list and isinstance(res, list) and fugacities is None:
        return res

    node_fugacities: dict[int, tuple[sp.Symbol, ...]] = {}
    if not has_ortho:
        refined_set = _resolve_refined_set(quiver, eff_refined, unrefine_nodes)
        free_by_name = (
            {s.name: s for s in res.free_symbols}
            if isinstance(res, sp.Basic)
            else {}
        )
        for n in sorted(refined_set):
            if f"z{n}" in free_by_name:
                node_fugacities[n] = (free_by_name[f"z{n}"],)
            elif f"z_{n}" in free_by_name:
                node_fugacities[n] = (free_by_name[f"z_{n}"],)
            elif not free_by_name:
                node_fugacities[n] = (sp.Symbol(f"z{n}", positive=True),)

    sub_dict: dict[Any, Any] = {}
    if fugacities is not None:
        if isinstance(fugacities, dict):
            for k, v in fugacities.items():
                if isinstance(v, str):
                    v_sym = sp.Symbol(v, positive=True)
                elif isinstance(v, (list, tuple)) and len(v) == 1:
                    v_sym = (
                        sp.Symbol(v[0], positive=True)
                        if isinstance(v[0], str)
                        else sp.sympify(v[0])
                    )
                else:
                    v_sym = sp.sympify(v)

                if isinstance(k, (int, np.integer)):
                    k_int = int(k)
                    for nm in (f"z{k_int}", f"z_{k_int}"):
                        sub_dict[sp.Symbol(nm, positive=True)] = v_sym
                        sub_dict[sp.Symbol(nm)] = v_sym
                    if isinstance(v_sym, sp.Symbol):
                        node_fugacities[k_int] = (v_sym,)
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
                elif isinstance(k, sp.Basic):
                    sub_dict[k] = v_sym
        elif isinstance(fugacities, (list, tuple, str)):
            if isinstance(fugacities, str):
                import re

                fugacities = [
                    tok.strip()
                    for tok in re.split(r"[,\s]+", fugacities.strip())
                    if tok.strip()
                ]
            if has_ortho and len(fugacities) >= 1:
                v0 = fugacities[0]
                v_sym = (
                    sp.Symbol(v0, positive=True)
                    if isinstance(v0, str)
                    else sp.sympify(v0)
                )
                sub_dict[sp.Symbol("w", positive=True)] = v_sym
                sub_dict[sp.Symbol("w")] = v_sym
            else:
                active_nodes = sorted(node_fugacities.keys())
                for n_idx, v in zip(active_nodes, fugacities, strict=False):
                    v_sym = (
                        sp.Symbol(v, positive=True)
                        if isinstance(v, str)
                        else sp.sympify(v)
                    )
                    for nm in (f"z{n_idx}", f"z_{n_idx}"):
                        sub_dict[sp.Symbol(nm, positive=True)] = v_sym
                        sub_dict[sp.Symbol(nm)] = v_sym
                    if isinstance(v_sym, sp.Symbol):
                        node_fugacities[n_idx] = (v_sym,)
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
        if as_list:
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

    sr = SeriesResult(
        res,
        grading_var=sp.Symbol("t", positive=True),
        order=order,
        branch=branch,
        node_fugacities=node_fugacities,
        double_charge=double_charge,
    )
    if as_list:
        return sr.to_list(order=order)
    return sr


def _eval_coulomb_sector_with_constraints(
    quiver: Quiver,
    constraints: Sequence[dict[int, int]],
    order: int | float,
    max_flux: int | dict[int, int] | None,
    decoupling_node: int | bool | None,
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
    group_elements: Sequence[Sequence[Sequence[int]]] | None = None,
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
        decoupling_node (int | bool | None): Decoupling node specification.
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
        group_elements (Sequence | None): Wreathed permutation group elements,
            or `None` for standard evaluation. Defaults to `None`.
        warn (bool): Whether to emit quality warnings. Defaults to `True`.

    Returns:
        list[int] | sp.Expr: Constrained Coulomb branch sector series.
    """
    user_refined_set = _resolve_refined_set(
        quiver, eff_refined, unrefine_nodes, fugacities
    )
    is_user_refined = len(user_refined_set) > 0
    constrained_nodes = {u for w_map in constraints for u in w_map}
    full_refined_set = user_refined_set | constrained_nodes

    t_sym = sp.Symbol("t", positive=True)
    all_nodes = sorted(quiver.graph.nodes())
    z_sym_map = {u: sp.Symbol(f"z{u}", positive=True) for u in all_nodes}
    z_sym_to_node = {sym: u for u, sym in z_sym_map.items()}

    if group_elements is not None:
        comp_dec = False if decoupling_node is None else decoupling_node
        expr = _average_twisted_hs(
            quiver,
            group_elements,
            max_flux,
            order,
            comp_dec,
            False,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            refined=full_refined_set,
            half_integer=half_integer,
            double_charge=double_charge,
            warn=warn,
            ungauge_mode=ungauge_mode,
            _charge_conj_nodes=cc_set,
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
            comp_dec: int | bool | None = (
                decoupling_node if decoupling_node in comp_set else False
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
        comp_cc = (cc_set & comp_set) if cc_set else None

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
            warn=(warn and comp_idx == 0),
            ungauge_mode=ungauge_mode,
            _charge_conj_nodes=comp_cc,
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


def _average_over_cc_subsets(
    eval_fn: Any,
    cc_subsets: list[set[int]],
    as_list: bool,
) -> list[Any] | sp.Expr:
    """Average a sector evaluation callable over `Z_2^k` conjugation sets.

    Args:
        eval_fn (Callable[[set[int] | None, bool], list | sp.Expr]): Sector
            evaluator accepting `(cc_set, warn_flag)`.
        cc_subsets (list[set[int]]): Charge-conjugation node subsets.
        as_list (bool): Whether output is a coefficient list.

    Returns:
        list[Any] | sp.Expr: Averaged Hilbert series.
    """
    if len(cc_subsets) <= 1:
        cc0 = cc_subsets[0] if cc_subsets else None
        return eval_fn(cc0 if cc0 else None, True)

    results = [
        eval_fn(cc_s if cc_s else None, idx == 0)
        for idx, cc_s in enumerate(cc_subsets)
    ]
    n_cc = len(cc_subsets)
    if as_list and all(isinstance(r, list) for r in results):
        max_len = max(len(r) for r in results)
        padded = [list(r) + [0] * (max_len - len(r)) for r in results]
        out = []
        for vals in zip(*padded, strict=False):
            if all(isinstance(v, (int, np.integer)) for v in vals):
                out.append(sum(int(v) for v in vals) // n_cc)
            else:
                out.append(
                    sp.expand(sp.Add(*(sp.sympify(v) for v in vals)) / n_cc)
                )
        return out
    return sp.expand(sp.Add(*(sp.sympify(r) for r in results)) / n_cc)


def hilbert_series_coulomb_branch(
    quiver: Quiver,
    order: int | float | None = 10,
    refined: bool | Sequence[int] | set[int] | None = None,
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
    group: str | list | bool | None = None,
    subgroup: str | list | bool | None = None,
    generators: list | None = None,
    wreathed: bool | str | list | None = False,
    ungauge_mode: str = "standard",
    lattice_constraints: Sequence[dict[str, Any]] | None = None,
    discrete_gauging: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
    *,
    warn: bool = True,
) -> list | SeriesResult:
    """Computes the Coulomb Branch Hilbert Series of the given quiver theory.

    This function implements the monopole formula. It automatically determines
    whether to use a Dynamic Programming (DP) algorithm or Depth-First Search
    (DFS) algorithm based on the estimated computational complexity (width of
    the gauge node dependency graph). For orthosymplectic quivers, it evaluates
    both integer and half-integer flux sectors. When `wreathed`, `group`, or
    `generators` is supplied, delegates to
    `hilbert_series_coulomb_branch_wreathed`.

    Args:
        quiver (Quiver): The quiver diagram object.
        order (int | float | None): The maximum order of the t expansion.
            Defaults to 10.
        refined (bool | Sequence[int] | set[int]): If True, retains global
            symmetry fugacities (topological fugacities) for all unitary gauge
            nodes. If a sequence or set of node indices is given, refines only
            those nodes. Defaults to False.
        as_list (bool): If True, returns a list of coefficients. If False,
            returns a `SeriesResult` object. Defaults to False.
        max_flux (int | dict[int, int] | None, optional): Uniform magnetic
            flux cutoff, per-node `{node_idx: bound}` mapping, or `None` for
            automatic lacing-scaled per-node bounds. Defaults to `None`.
        decoupling_node (int | bool | None, optional): Gauge node index or
            boolean selector for decoupling an overall `U(1)` gauge factor.
            When `None` or `True`, selects a long `U(N)` node preferring the
            optimal cut-vertex. Defaults to `None`.
        double_charge (bool, optional): Whether magnetic monopole charges are
            doubled in orthosymplectic quivers. Defaults to False.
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
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`s
            (`UserWarning`) for `'Ugly'` or `'Bad'` quiver balance or mixed
            orthosymplectic-unitary refinement. Defaults to `True`.

    Returns:
        list | SeriesResult: The evaluated Coulomb branch Hilbert series.
    """
    q_hs_kwargs = getattr(quiver, "hs_kwargs", None) or (
        quiver.graph.graph.get("hs_kwargs")
        if hasattr(quiver, "graph") and hasattr(quiver.graph, "graph")
        else None
    )
    if q_hs_kwargs:
        if refined is None and q_hs_kwargs.get("refined") is not None:
            refined = q_hs_kwargs["refined"]
        if unrefine_nodes is None and "unrefine_nodes" in q_hs_kwargs:
            unrefine_nodes = q_hs_kwargs["unrefine_nodes"]
        if fugacities is None and "fugacities" in q_hs_kwargs:
            fugacities = q_hs_kwargs["fugacities"]
        if max_flux is None and "max_flux" in q_hs_kwargs:
            max_flux = q_hs_kwargs["max_flux"]
        if decoupling_node is None and "decoupling_node" in q_hs_kwargs:
            decoupling_node = q_hs_kwargs["decoupling_node"]
        if not double_charge and q_hs_kwargs.get("double_charge"):
            double_charge = bool(q_hs_kwargs["double_charge"])
        if half_integer is None and "half_integer" in q_hs_kwargs:
            half_integer = q_hs_kwargs["half_integer"]
        if group is None and "group" in q_hs_kwargs:
            group = q_hs_kwargs["group"]
        if subgroup is None and "subgroup" in q_hs_kwargs:
            subgroup = q_hs_kwargs["subgroup"]
        if generators is None and "generators" in q_hs_kwargs:
            generators = q_hs_kwargs["generators"]
        if wreathed is False and q_hs_kwargs.get("wreathed") is not None:
            wreathed = q_hs_kwargs["wreathed"]
        if ungauge_mode == "standard" and "ungauge_mode" in q_hs_kwargs:
            ungauge_mode = q_hs_kwargs["ungauge_mode"]
        if lattice_constraints is None and "lattice_constraints" in q_hs_kwargs:
            lattice_constraints = q_hs_kwargs["lattice_constraints"]
        if discrete_gauging is None and "discrete_gauging" in q_hs_kwargs:
            discrete_gauging = q_hs_kwargs["discrete_gauging"]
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
            ungauge_mode=ungauge_mode,
            lattice_constraints=lattice_constraints,
            discrete_gauging=discrete_gauging,
            warn=warn,
        )

    quiver, cc_gens, _flavor_refs, has_dg = _normalize_discrete_gauging(
        quiver, discrete_gauging
    )
    _validate_exceptional_ad_dirac_quantization(quiver)
    cc_subsets = _expand_z2_generators(cc_gens)
    norm_constraints = _normalize_lattice_constraints(
        quiver, lattice_constraints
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
    for n in quiver.graph.nodes():
        node_data = quiver.graph.nodes[n]["data"]
        if not getattr(node_data, "is_flavor", False):
            alg = getattr(node_data, "algebra", "U")
            if alg in ("SO", "USp"):
                has_ortho = True
            elif alg == "U":
                has_unitary = True

    eff_half_int = False if (half_integer is None and has_dg) else half_integer
    shift_mask = _resolve_half_integer_coset(quiver, eff_half_int)
    use_half_integer = len(shift_mask) > 0

    if not norm_constraints and not has_dg:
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
            )
        if (
            len(gauge_comps) > 1
            and not bool(eff_refined)
            and fugacities is None
        ):
            import copy

            from ....quiver import Quiver as _QuiverCls

            order_2x = (
                2 * order if isinstance(order, int) else int(round(2 * order))
            )
            acc_ints: list[int] | None = None
            for comp_idx, comp_nodes in enumerate(gauge_comps):
                orig_to_local = {
                    u: idx_l for idx_l, u in enumerate(comp_nodes)
                }
                comp_node_objs = [
                    copy.copy(quiver.graph.nodes[u]["data"])
                    for u in comp_nodes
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

                if isinstance(eff_half_int, bool) or eff_half_int is None:
                    comp_hi: Any = eff_half_int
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
                    ungauge_mode=ungauge_mode,
                    warn=(warn and comp_idx == 0),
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

            assert acc_ints is not None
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
            )
        if isinstance(decoupling_node, (list, tuple, set, frozenset)):
            dec_list = [int(u) for u in decoupling_node]
            decoupling_node = dec_list[0] if len(dec_list) == 1 else False

    if has_ortho and has_unitary and bool(eff_refined):
        _emit_user_warning(
            "Continuous topological fugacities for unitary nodes are currently "
            "not implemented in mixed orthosymplectic-unitary quivers; "
            "refinement is evaluated purely via the discrete Z2 fugacity 'w'.",
            warn=warn,
            stacklevel=2,
        )

    def _run_single_sector(
        hi_arg: Any, cc_set: set[int] | None, warn_flag: bool
    ) -> list[Any] | sp.Expr:
        """Evaluate a single flux and charge-conjugation sector.

        Args:
            hi_arg (Any): Half-integer sector specification.
            cc_set (set[int] | None): Active charge-conjugation node set.
            warn_flag (bool): Whether to emit quality warnings.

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
                as_list,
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
                group_elements=None,
                warn=warn_flag,
            )
        return _evaluate_hs_coulomb(
            quiver,
            max_flux,
            order,
            decoupling_node,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            False if (has_ortho or use_half_integer) else eff_refined,
            half_integer=hi_arg,
            double_charge=double_charge,
            unrefine_nodes=unrefine_nodes,
            warn=warn_flag,
            ungauge_mode=ungauge_mode,
            _charge_conj_nodes=cc_set,
        )

    if use_half_integer:
        if decoupling_node is None:
            decoupling_node = False
        hs_int = _average_over_cc_subsets(
            lambda cc_s, w_f: _run_single_sector(False, cc_s, warn and w_f),
            cc_subsets,
            as_list=as_list,
        )
        hs_half = _average_over_cc_subsets(
            lambda cc_s, _w_f: _run_single_sector(
                frozenset(shift_mask), cc_s, False
            ),
            cc_subsets,
            as_list=as_list,
        )
        res = _combine_flux_series(
            hs_int, hs_half, as_list=as_list, refined=bool(eff_refined)
        )
    else:
        res = _average_over_cc_subsets(
            lambda cc_s, w_f: _run_single_sector(False, cc_s, warn and w_f),
            cc_subsets,
            as_list=as_list,
        )

    return _postprocess_coulomb_result(
        quiver=quiver,
        res=res,
        order=order,
        as_list=as_list,
        eff_refined=(
            False if (has_ortho and not use_half_integer) else eff_refined
        ),
        unrefine_nodes=unrefine_nodes,
        fugacities=fugacities,
        double_charge=double_charge,
        branch="coulomb",
        has_ortho=has_ortho,
    )


def hilbert_series_coulomb_branch_wreathed(
    quiver: Quiver,
    order: int | float | None = 10,
    refined: bool | Sequence[int] | set[int] | None = None,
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
    ungauge_mode: str = "standard",
    lattice_constraints: Sequence[dict[str, Any]] | None = None,
    discrete_gauging: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
    *,
    warn: bool = True,
) -> list | SeriesResult:
    """Computes Wreathed Coulomb Branch Hilbert Series of quiver theory.

    This function computes the twisted Hilbert series by averaging over
    elements of a given symmetry group (typically a subgroup of the quiver
    automorphism group).

    Args:
        quiver (Quiver): The quiver diagram object.
        order (int | float | None): The maximum order of the t expansion.
            Defaults to 10.
        refined (bool | Sequence[int] | set[int]): If True, retains global
            symmetry fugacities. If a sequence or set of node indices is
            provided, refines only those nodes. Defaults to False.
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
        double_charge (bool, optional): Whether magnetic monopole charges are
            doubled in orthosymplectic quivers. Defaults to False.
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
        ungauge_mode (str, optional): Overall `U(1)` gauge-fixing convention,
            either `'standard'` or `'fixed-charge'`. Defaults to `'standard'`.
        lattice_constraints (Sequence[dict[str, Any]] | None, optional):
            Linear determinant/trace constraints on `U(N)` gauge nodes.
            Defaults to `None`.
        discrete_gauging (dict | Sequence | None, optional): Discrete
            outer-automorphism gauging specification. Defaults to `None`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`s
            (`UserWarning`) for `'Ugly'` or `'Bad'` quiver balance or mixed
            orthosymplectic-unitary refinement. Defaults to `True`.

    Returns:
        list | SeriesResult: Averaged twisted Coulomb branch Hilbert series.
    """
    from mqtools.analysis import _resolve_wreathing_group

    q_hs_kwargs = getattr(quiver, "hs_kwargs", None) or (
        quiver.graph.graph.get("hs_kwargs")
        if hasattr(quiver, "graph") and hasattr(quiver.graph, "graph")
        else None
    )
    if q_hs_kwargs:
        if refined is None and q_hs_kwargs.get("refined") is not None:
            refined = q_hs_kwargs["refined"]
        if unrefine_nodes is None and "unrefine_nodes" in q_hs_kwargs:
            unrefine_nodes = q_hs_kwargs["unrefine_nodes"]
        if fugacities is None and "fugacities" in q_hs_kwargs:
            fugacities = q_hs_kwargs["fugacities"]
        if group is None and "group" in q_hs_kwargs:
            group = q_hs_kwargs["group"]
        if subgroup is None and "subgroup" in q_hs_kwargs:
            subgroup = q_hs_kwargs["subgroup"]
        if generators is None and "generators" in q_hs_kwargs:
            generators = q_hs_kwargs["generators"]
        if max_flux is None and "max_flux" in q_hs_kwargs:
            max_flux = q_hs_kwargs["max_flux"]
        if decoupling_node is None and "decoupling_node" in q_hs_kwargs:
            decoupling_node = q_hs_kwargs["decoupling_node"]
        if not double_charge and q_hs_kwargs.get("double_charge"):
            double_charge = bool(q_hs_kwargs["double_charge"])
        if half_integer is None and "half_integer" in q_hs_kwargs:
            half_integer = q_hs_kwargs["half_integer"]
        if ungauge_mode == "standard" and "ungauge_mode" in q_hs_kwargs:
            ungauge_mode = q_hs_kwargs["ungauge_mode"]
        if lattice_constraints is None and "lattice_constraints" in q_hs_kwargs:
            lattice_constraints = q_hs_kwargs["lattice_constraints"]
        if discrete_gauging is None and "discrete_gauging" in q_hs_kwargs:
            discrete_gauging = q_hs_kwargs["discrete_gauging"]
    if refined is None:
        refined = False

    if subgroup is not None and group is None:
        group = subgroup

    quiver, cc_gens, _flavor_refs, has_dg = _normalize_discrete_gauging(
        quiver, discrete_gauging
    )
    _validate_exceptional_ad_dirac_quantization(quiver)
    cc_subsets = _expand_z2_generators(cc_gens)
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
    for n in quiver.graph.nodes():
        node_data = quiver.graph.nodes[n]["data"]
        if not getattr(node_data, "is_flavor", False):
            alg = getattr(node_data, "algebra", "U")
            if alg in ("SO", "USp"):
                has_ortho = True
            elif alg == "U":
                has_unitary = True

    eff_half_int = False if (half_integer is None and has_dg) else half_integer
    shift_mask = _resolve_half_integer_coset(quiver, eff_half_int)
    use_half_integer = len(shift_mask) > 0

    if has_ortho and has_unitary and bool(eff_refined):
        _emit_user_warning(
            "Continuous topological fugacities for unitary nodes are currently "
            "not implemented in mixed orthosymplectic-unitary quivers; "
            "refinement is evaluated purely via the discrete Z2 fugacity 'w'.",
            warn=warn,
            stacklevel=2,
        )

    def _run_wreathed_sector(
        hi_arg: Any, cc_set: set[int] | None, warn_flag: bool
    ) -> list[Any] | sp.Expr:
        """Evaluate a single wreathed flux and charge-conjugation sector.

        Args:
            hi_arg (Any): Half-integer sector specification.
            cc_set (set[int] | None): Active charge-conjugation node set.
            warn_flag (bool): Whether to emit quality warnings.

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
                as_list,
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
                group_elements=group_elements,
                warn=warn_flag,
            )
        return _average_twisted_hs(
            quiver,
            group_elements,
            max_flux,
            order,
            decoupling_node,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            False if (has_ortho or use_half_integer) else eff_refined,
            hi_arg,
            double_charge,
            unrefine_nodes=unrefine_nodes,
            warn=warn_flag,
            ungauge_mode=ungauge_mode,
            _charge_conj_nodes=cc_set,
        )

    if use_half_integer:
        if decoupling_node is None:
            decoupling_node = False
        hs_int = _average_over_cc_subsets(
            lambda cc_s, w_f: _run_wreathed_sector(False, cc_s, warn and w_f),
            cc_subsets,
            as_list=as_list,
        )
        hs_half = _average_over_cc_subsets(
            lambda cc_s, _w_f: _run_wreathed_sector(
                frozenset(shift_mask), cc_s, False
            ),
            cc_subsets,
            as_list=as_list,
        )
        res = _combine_flux_series(
            hs_int, hs_half, as_list=as_list, refined=bool(eff_refined)
        )
    else:
        res = _average_over_cc_subsets(
            lambda cc_s, w_f: _run_wreathed_sector(False, cc_s, warn and w_f),
            cc_subsets,
            as_list=as_list,
        )

    return _postprocess_coulomb_result(
        quiver=quiver,
        res=res,
        order=order,
        as_list=as_list,
        eff_refined=(
            False if (has_ortho and not use_half_integer) else eff_refined
        ),
        unrefine_nodes=unrefine_nodes,
        fugacities=fugacities,
        double_charge=double_charge,
        branch="wreathed_coulomb",
        has_ortho=has_ortho,
    )
