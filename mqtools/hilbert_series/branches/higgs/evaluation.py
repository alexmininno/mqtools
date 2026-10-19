r"""Contour residue evaluation and character integration for Higgs branches.

Evaluates the Molien--Weyl formula by computing matrix integrals over the
compact gauge group using Haar measures and plethystic exponentials.
"""

from typing import Any

import sympy as sp

from mqtools.hilbert_series.result import SeriesResult
from mqtools.hilbert_series.utils.plethystics import PolySeries
from mqtools.liealgebras.characters import (
    adjoint_character,
    haar_measure,
    irrep_character,
)

from .utils import ResPoly, get_dynkin


def _resolve_custom_flavor_syms(spec, count: int) -> list[sp.Expr]:
    """Coerce a custom flavor fugacity specification into symbols or 1."""
    if spec == 1 or spec is False:
        return [sp.Integer(1)] * count
    if isinstance(spec, sp.Basic):
        return [spec] * count if count > 1 and spec == 1 else [spec]
    if isinstance(spec, str):
        if spec.strip() == "1":
            return [sp.Integer(1)] * count
        if "," in spec or " " in spec:
            parts = [
                p.strip() for p in spec.replace(",", " ").split() if p.strip()
            ]
            return [
                sp.Integer(1) if p == "1" else sp.Symbol(p)
                for p in parts
            ]
        if count == 1:
            return [sp.Symbol(spec)]
        return [sp.Symbol(f"{spec}_{i + 1}") for i in range(count)]
    if isinstance(spec, (list, tuple)):
        out = []
        for s in spec:
            if s == 1 or s == "1" or s is False:
                out.append(sp.Integer(1))
            elif isinstance(s, sp.Basic):
                out.append(s)
            else:
                out.append(sp.Symbol(str(s)))
        return out
    return [sp.Symbol(str(spec))]


def _evaluate_hs_higgs(
    quiver,
    order=10,
    max_mem_gb: float = 0.0,
    max_terms=10_000_000,
    refined=True,
    unrefine_nodes=None,
    fugacities=None,
    as_list=False,
    verbose=False,
    slansky=False,
):
    """Evaluates the Higgs branch Hilbert series via Molien--Weyl integration.

    Edges correspond to matter transforming in bifundamental or fundamental
    representations, while nodes dictate gauge vector multiplet contributions
    and Haar measures. The series is expanded up to a specified order in the
    highest weight fugacities.

    Args:
        quiver (Quiver): The quiver gauge theory.
        order (int): The polynomial expansion order. Defaults to 10.
        max_mem_gb (float): Memory limit for Plethystic expansion. Defaults
            to 0.0.
        max_terms (int): Maximum terms to keep in the polynomial series.
            Defaults to 10_000_000.
        refined (bool | Sequence[int]): Whether to keep flavor fugacities
            refined, or a collection of flavor node indices to refine. Defaults
            to True.
        unrefine_nodes (Sequence[int] | int | None, optional): Flavor node
            indices to exclude from refinement when ``refined=True``. Defaults
            to None.
        fugacities (dict | Sequence | str | None, optional): Custom flavor
            fugacity mapping ``{node_idx: symbols}`` or symbol list. Defaults to
            None.
        as_list (bool): Whether to return the series as a list of
            coefficients. Defaults to False.
        verbose (bool): Whether to print progress. Defaults to False.
        slansky (bool, optional): Whether to express flavor representation
            highest weights using Slansky Dynkin labels rather than Bourbaki.
            Defaults to False.

    Returns:
        SeriesResult or list: The Hilbert series evaluated as a formal expansion
            in the fugacity t.
    """
    if verbose:
        print(
            f"Evaluating Higgs branch Hilbert series (order={order}, "
            f"refined={refined})..."
        )

    sorted_indices = sorted(quiver.graph.nodes())

    # Identify variables
    gauge_node_indices = [
        i for i in sorted_indices if not quiver.graph.nodes[i]["data"].is_flavor
    ]
    flavor_node_indices = [
        i for i in sorted_indices if quiver.graph.nodes[i]["data"].is_flavor
    ]

    if isinstance(refined, (list, tuple, set)):
        refined_flavor_set = {int(i) for i in refined} & set(
            flavor_node_indices
        )
    elif refined or fugacities is not None:
        refined_flavor_set = set(flavor_node_indices)
    else:
        refined_flavor_set = set()

    if unrefine_nodes is not None:
        if isinstance(unrefine_nodes, int):
            refined_flavor_set.discard(unrefine_nodes)
        else:
            refined_flavor_set -= {int(i) for i in unrefine_nodes}

    if isinstance(fugacities, dict):
        for k, v in fugacities.items():
            if v == 1 or v is False:
                refined_flavor_set.discard(int(k))

    any_refined = len(refined_flavor_set) > 0

    is_enhanced_flavor = {}
    for idx in flavor_node_indices:
        neighbors = list(quiver.graph.neighbors(idx))
        gauge_neighbors = [
            n for n in neighbors if not quiver.graph.nodes[n]["data"].is_flavor
        ]
        if gauge_neighbors and all(
            quiver.graph.nodes[n]["data"].N == 2
            and quiver.graph.nodes[n]["data"].algebra == "SU"
            for n in gauge_neighbors
        ):
            is_enhanced_flavor[idx] = True
        else:
            is_enhanced_flavor[idx] = False

    # 1. Setup Variables
    gauge_vars = []
    flavor_vars = []
    unrefined_flavor_vars = []
    node_to_vars = {}
    node_fugacities: dict[int, tuple[sp.Symbol, ...]] = {}

    # Normalize sequence fugacities if not a dict
    seq_fugacities_map: dict[int, Any] = {}
    if fugacities is not None and not isinstance(fugacities, dict):
        if isinstance(fugacities, (list, tuple)) and len(fugacities) == len(
            flavor_node_indices
        ):
            for f_idx, spec in zip(
                flavor_node_indices, fugacities, strict=False
            ):
                seq_fugacities_map[f_idx] = spec
                if spec == 1 or spec is False:
                    refined_flavor_set.discard(f_idx)
        elif len(flavor_node_indices) == 1:
            seq_fugacities_map[flavor_node_indices[0]] = fugacities

    for idx in sorted_indices:
        data = quiver.graph.nodes[idx]["data"]
        rank = data.rank
        dim_n = data.N
        algebra = data.algebra
        is_enhanced = is_enhanced_flavor.get(idx, False)

        alg_rank = dim_n - 1 if algebra in ("U", "SU") else rank

        if alg_rank > 0 or (is_enhanced and dim_n > 0):
            if is_enhanced:
                na_vars = [
                    sp.Symbol(f"yf{idx}_{i + 1}")
                    for i in range(dim_n)
                ]
            else:
                prefix = "yf" if data.is_flavor else "y"
                na_vars = [
                    sp.Symbol(f"{prefix}{idx}_{i + 1}")
                    for i in range(alg_rank)
                ]
        else:
            na_vars = []

        if not is_enhanced:
            if not data.is_flavor and algebra != "U":
                u1_var = sp.Integer(1)
            elif algebra == "U":
                u1_var = (
                    sp.Symbol(f"xf{idx}")
                    if data.is_flavor
                    else sp.Symbol(f"x{idx}")
                )
            else:
                u1_var = sp.Integer(1)
        else:
            u1_var = sp.Integer(1)

        if data.is_flavor:
            node_syms = list(na_vars) + (
                [u1_var] if isinstance(u1_var, sp.Symbol) else []
            )
            custom_spec = None
            if isinstance(fugacities, dict) and idx in fugacities:
                custom_spec = fugacities[idx]
            elif idx in seq_fugacities_map:
                custom_spec = seq_fugacities_map[idx]

            if custom_spec is not None and node_syms:
                custom_syms = _resolve_custom_flavor_syms(
                    custom_spec, len(node_syms)
                )
                if len(custom_syms) == len(node_syms):
                    na_vars = custom_syms[: len(na_vars)]
                    if isinstance(u1_var, sp.Symbol):
                        u1_var = custom_syms[-1]
                    node_syms = [
                        s for s in custom_syms if isinstance(s, sp.Symbol)
                    ]
                elif len(custom_syms) == len(na_vars) and len(na_vars) > 0:
                    na_vars = custom_syms
                    node_syms = [
                        s for s in custom_syms if isinstance(s, sp.Symbol)
                    ] + ([u1_var] if isinstance(u1_var, sp.Symbol) else [])
            if idx in refined_flavor_set and node_syms:
                flavor_vars.extend(node_syms)
                node_fugacities[idx] = tuple(node_syms)
            else:
                unrefined_flavor_vars.extend(node_syms)
        else:
            gauge_vars.extend(na_vars)
            if isinstance(u1_var, sp.Symbol):
                gauge_vars.append(u1_var)

        node_to_vars[idx] = (na_vars, u1_var)

    any_refined = len(flavor_vars) > 0

    # U(1) decoupling early (only for unframed pure unitary quivers with unit
    # charges)
    from mqtools.physics import _has_non_unit_charges, _unpack_edge_weight

    x_decouple = None
    decouple_node_idx = None
    has_flavor = len(flavor_node_indices) > 0
    all_unitary = (
        all(
            quiver.graph.nodes[idx]["data"].algebra == "U"
            for idx in gauge_node_indices
        )
        and len(gauge_node_indices) > 0
    )
    non_unit_charges = _has_non_unit_charges(quiver)
    if (
        not has_flavor
        and all_unitary
        and not non_unit_charges
        and gauge_vars
    ):
        for idx in gauge_node_indices:
            _na_v, u1_v = node_to_vars[idx]
            if isinstance(u1_v, sp.Symbol) and u1_v in gauge_vars:
                x_decouple = u1_v
                decouple_node_idx = idx
                break
        if x_decouple:
            gauge_vars.remove(x_decouple)

    actual_vars = list(gauge_vars)
    if any_refined:
        actual_vars.extend(flavor_vars)

    var_to_idx = {v: i for i, v in enumerate(actual_vars)}
    actual_by_name = {v.name: v for v in actual_vars}
    num_vars = len(actual_vars)

    def prepare_expr(expr):
        raw = expr.expr if isinstance(expr, SeriesResult) else expr
        if x_decouple:
            raw = raw.subs(x_decouple, 1)
        if unrefined_flavor_vars:
            raw = raw.subs(dict.fromkeys(unrefined_flavor_vars, 1))
        if not any_refined and flavor_vars:
            raw = raw.subs(dict.fromkeys(flavor_vars, 1))
        if hasattr(raw, "free_symbols") and raw.free_symbols:
            rep = {
                s: actual_by_name[s.name]
                for s in raw.free_symbols
                if s.name in actual_by_name and s != actual_by_name[s.name]
            }
            if rep:
                raw = raw.xreplace(rep)
        return raw

    poly_min_free_gb = float(max_mem_gb)

    # 2. Local Factors
    factors = []

    edges = list(quiver.graph.edges(data=True))
    for u, v, data_edge in edges:
        na_u, x_u = node_to_vars[u]
        na_v, x_v = node_to_vars[v]
        data_u = quiver.graph.nodes[u]["data"]
        data_v = quiver.graph.nodes[v]["data"]
        rank_u = data_u.rank
        rank_v = data_v.rank
        dim_u = data_u.N
        dim_v = data_v.N
        alg_u = data_u.algebra
        alg_v = data_v.algebra
        epsilon_u = data_u.epsilon
        epsilon_v = data_v.epsilon

        enh_u = is_enhanced_flavor.get(u, False)
        enh_v = is_enhanced_flavor.get(v, False)

        edge_expr = sp.Integer(0)

        def get_fam(algebra, epsilon):
            if algebra in ("U", "SU"):
                return "A"
            if algebra == "USp":
                return "C"
            if algebra == "SO":
                return "B" if epsilon == 1 else "D"
            return "A"

        fam_u = get_fam(alg_u, epsilon_u)
        fam_v = get_fam(alg_v, epsilon_v)

        rk_u = dim_u - 1 if alg_u in ("U", "SU") else rank_u
        rk_v = dim_v - 1 if alg_v in ("U", "SU") else rank_v

        raw_weight = data_edge.get("weight", 1)
        mult_weight, q_u, q_v = _unpack_edge_weight(
            raw_weight, u, v, data_u.is_flavor, data_v.is_flavor
        )

        if u == v:
            if isinstance(raw_weight, tuple) and q_u > 1:
                term1 = x_u ** (-q_u)
                term2 = x_u**q_u
                if rk_u > 0:
                    term1 *= irrep_character(
                        f"{fam_u}{rk_u}",
                        get_dynkin(fam_u, rk_u, "fundamental", slansky=slansky),
                        na_u,
                        slansky=slansky,
                    )
                    term2 *= irrep_character(
                        f"{fam_u}{rk_u}",
                        get_dynkin(
                            fam_u, rk_u, "antifundamental", slansky=slansky
                        ),
                        na_u,
                        slansky=slansky,
                    )
                edge_expr += term1 + term2
            else:
                adj_u = sp.Integer(0)
                if alg_u in ("U", "SU"):
                    if rk_u > 0:
                        adj_u += adjoint_character(
                            f"A{rk_u}", na_u, slansky=slansky
                        )
                    if alg_u == "U":
                        adj_u += 1
                elif alg_u == "USp":
                    if rk_u > 0:
                        adj_u += adjoint_character(
                            f"C{rk_u}", na_u, slansky=slansky
                        )
                elif alg_u == "SO" and rk_u > 0:
                    adj_u += adjoint_character(
                        f"{fam_u}{rk_u}", na_u, slansky=slansky
                    )
                edge_expr += 2 * adj_u
        elif enh_u and dim_v == 2 and alg_v == "SU":
            char_f = irrep_character(
                f"D{dim_u}",
                get_dynkin("D", dim_u, "fundamental", slansky=slansky),
                na_u,
                slansky=slansky,
            )
            char_g = irrep_character(
                "A1",
                get_dynkin("A", 1, "fundamental", slansky=slansky),
                na_v,
                slansky=slansky,
            )
            edge_expr += char_f * char_g
        elif enh_v and dim_u == 2 and alg_u == "SU":
            char_f = irrep_character(
                f"D{dim_v}",
                get_dynkin("D", dim_v, "fundamental", slansky=slansky),
                na_v,
                slansky=slansky,
            )
            char_g = irrep_character(
                "A1",
                get_dynkin("A", 1, "fundamental", slansky=slansky),
                na_u,
                slansky=slansky,
            )
            edge_expr += char_f * char_g
        else:
            is_both_orthosymp = alg_u in ("SO", "USp") and alg_v in (
                "SO",
                "USp",
            )

            if is_both_orthosymp:
                term = (x_u**q_u) * (x_v**q_v)
                if rk_u > 0:
                    term *= irrep_character(
                        f"{fam_u}{rk_u}",
                        get_dynkin(fam_u, rk_u, "fundamental", slansky=slansky),
                        na_u,
                        slansky=slansky,
                    )
                if rk_v > 0:
                    term *= irrep_character(
                        f"{fam_v}{rk_v}",
                        get_dynkin(fam_v, rk_v, "fundamental", slansky=slansky),
                        na_v,
                        slansky=slansky,
                    )
                edge_expr += term
            else:
                term1 = (x_v**q_v) / (x_u**q_u)
                if rk_u > 0:
                    term1 *= irrep_character(
                        f"{fam_u}{rk_u}",
                        get_dynkin(fam_u, rk_u, "fundamental", slansky=slansky),
                        na_u,
                        slansky=slansky,
                    )
                if rk_v > 0:
                    term1 *= irrep_character(
                        f"{fam_v}{rk_v}",
                        get_dynkin(
                            fam_v, rk_v, "antifundamental", slansky=slansky
                        ),
                        na_v,
                        slansky=slansky,
                    )

                term2 = (x_u**q_u) / (x_v**q_v)
                if rk_u > 0:
                    term2 *= irrep_character(
                        f"{fam_u}{rk_u}",
                        get_dynkin(
                            fam_u, rk_u, "antifundamental", slansky=slansky
                        ),
                        na_u,
                        slansky=slansky,
                    )
                if rk_v > 0:
                    term2 *= irrep_character(
                        f"{fam_v}{rk_v}",
                        get_dynkin(fam_v, rk_v, "fundamental", slansky=slansky),
                        na_v,
                        slansky=slansky,
                    )

                edge_expr += term1 + term2

        edge_expr = edge_expr * mult_weight

        edge_expr = prepare_expr(edge_expr)
        if edge_expr != 0:
            f_hyper = PolySeries.from_sympy(
                edge_expr,
                actual_vars,
                t_power=1,
                num_vars=num_vars,
                order=2 * order,
                max_terms=max_terms,
            )
            f_hyper.min_free_gb = poly_min_free_gb
            pe_hyper = PolySeries._plethystic_exp(f_hyper, 2 * order, num_vars)
            pe_hyper.min_free_gb = poly_min_free_gb
            factors.append(pe_hyper)

    # Nodes (Vector multiplets & Haar)
    for idx in gauge_node_indices:
        na_vars, _x_var = node_to_vars[idx]
        data = quiver.graph.nodes[idx]["data"]
        rank = data.rank
        dim_n = data.N
        alg = data.algebra
        eps = data.epsilon

        vectors_expr = sp.Integer(0)

        if alg in ("U", "SU"):
            su_rk = dim_n - 1
            if su_rk > 0:
                vectors_expr += adjoint_character(
                    f"A{su_rk}", na_vars, slansky=slansky
                )
            if alg == "U" and idx != decouple_node_idx:
                vectors_expr += 1
        elif alg == "USp":
            if rank > 0:
                vectors_expr += adjoint_character(
                    f"C{rank}", na_vars, slansky=slansky
                )
        elif alg == "SO":
            if rank > 0:
                fam = "B" if eps == 1 else "D"
                vectors_expr += adjoint_character(
                    f"{fam}{rank}", na_vars, slansky=slansky
                )

        vectors_expr = prepare_expr(vectors_expr)
        pe_node = PolySeries.from_scalar(
            1.0, num_vars, order=2 * order, max_terms=max_terms
        )
        pe_node.min_free_gb = poly_min_free_gb
        if vectors_expr != 0:
            f_vector = PolySeries.from_sympy(
                -vectors_expr,
                actual_vars,
                t_power=2,
                num_vars=num_vars,
                order=2 * order,
                max_terms=max_terms,
            )
            f_vector.min_free_gb = poly_min_free_gb
            pe_vector = PolySeries._plethystic_exp(
                f_vector, 2 * order, num_vars
            )
            pe_vector.min_free_gb = poly_min_free_gb
            pe_node = pe_node * pe_vector

        haar_expr = sp.Integer(1)
        if alg in ("U", "SU"):
            if dim_n > 1:
                h, _ = haar_measure(
                    "SU", dim_n, eps, fugacity_prefix=f"y{idx}", slansky=slansky
                )
                haar_expr *= h
        elif alg in ("USp", "SO") and rank > 0:
            h, _ = haar_measure(
                alg, rank, eps, fugacity_prefix=f"y{idx}", slansky=slansky
            )
            haar_expr *= h

        haar_expr = prepare_expr(haar_expr)
        if haar_expr != 1:
            p_haar = PolySeries.from_sympy(
                haar_expr,
                actual_vars,
                t_power=0,
                num_vars=num_vars,
                order=2 * order,
                max_terms=max_terms,
            )
            pe_node = pe_node * p_haar

        factors.append(pe_node)

    # 3. Variable Elimination (DP)
    for v in gauge_vars:
        if v not in var_to_idx:
            continue
        v_idx = var_to_idx[v]

        active_factors = []
        keep_factors = []
        for f in factors:
            has_var = False
            for c in f.coeffs:
                if any(k[v_idx] != 0 for k in c):
                    has_var = True
                    break
            if has_var:
                active_factors.append(f)
            else:
                keep_factors.append(f)

        if active_factors:
            merged = active_factors[0]
            for f in active_factors[1:]:
                merged = merged * f
            merged = merged.integrate_vars([v_idx])
            keep_factors.append(merged)

        factors = keep_factors

    if factors:
        res = factors[0]
        for f in factors[1:]:
            res = res * f
    else:
        res = PolySeries.from_scalar(
            1.0, num_vars, 2 * order, max_terms=max_terms
        )
        res.min_free_gb = poly_min_free_gb

    res_orders = []
    for n in range(2 * order + 1):
        if n <= res.order and res.coeffs[n]:
            res_orders.append(ResPoly(res.coeffs[n], actual_vars))
        else:
            res_orders.append(None)

    if as_list:
        out_list = []
        for p in res_orders:
            if not p:
                out_list.append(0)
            elif not any_refined:
                val = p.get_constant_term()
                out_list.append(
                    round(val.real) if isinstance(val, complex) else round(val)
                )
            else:
                out_list.append(sp.expand(p.to_sympy()))
        return out_list

    t_sym = sp.Symbol("t")
    res_expr = sp.Integer(0)
    for i, p in enumerate(res_orders):
        if not p:
            continue
        t_pow = sp.Rational(i, 2)
        if not any_refined:
            val = p.get_constant_term()
            coeff = round(val.real) if isinstance(val, complex) else round(val)
            res_expr += coeff * (t_sym**t_pow)
        else:
            coeff = sp.expand(p.to_sympy())
            res_expr += coeff * (t_sym**t_pow)

    return SeriesResult(
        res_expr,
        grading_var=t_sym,
        fugacities=flavor_vars if any_refined else [],
        order=order,
        branch="higgs",
        node_fugacities=node_fugacities,
        double_charge=False,
    )

