"""Fugacity substitution and character decomposition helpers for graded series.

Provides utilities for rewriting polynomial series in terms of root fugacities,
decomposing graded expansions into irreducible Lie algebra representations,
formatting expansions in ascending powers of the grading variable `t`, and
resumming truncated Hilbert series into palindromic rational functions.
"""

from __future__ import annotations

import functools
import inspect
import math
import re
from collections.abc import Generator
from typing import Any

import sympy as sp
from sympy.printing.mathematica import mathematica_code

from mqtools.core import (
    _normalize_free_sector_quotient,
    _require_int_not_bool,
)
from mqtools.hilbert_series.result import (
    SeriesResult,
    _decompose_rational_ascending,
    _extract_ascending_terms,
    _resolve_grading_var,
    _resolve_symbol_list,
    _taylor_expand_rational,
)


_WREATHING_KW_KEYS: frozenset[str] = frozenset(
    {"wreathed", "group", "subgroup", "generators", "wreathing", "wreath_group"}
)


def _validate_hs_order(order: int | float | sp.Basic | None) -> int | float:
    """Validate and normalize a Hilbert series truncation `order` parameter.

    Args:
        order (int | float | sp.Basic | None): Requested truncation order, or
            `None` to use the default order `10`.

    Returns:
        int | float: Validated non-negative finite truncation order.

    Raises:
        TypeError: If `order` is a `bool` or non-real value.
        ValueError: If `order` is `NaN`, infinite, or negative.
    """
    if order is None:
        return 10
    if isinstance(order, bool):
        raise TypeError("order must be a non-negative real number, got bool.")
    if isinstance(order, sp.Basic):
        if order.is_real is not True:
            raise TypeError(
                f"order must be a non-negative real number, got {order!r}."
            )
        if order.is_finite is not True:
            raise ValueError(f"order must be finite, got {order!r}.")
        f_val = float(order)
    elif isinstance(order, (int, float)) or (
        hasattr(order, "__float__")
        and not isinstance(order, (str, bytes, complex))
    ):
        try:
            f_val = float(order)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "order must be a non-negative real number, "
                f"got {type(order).__name__}."
            ) from exc
    else:
        raise TypeError(
            "order must be a non-negative real number, "
            f"got {type(order).__name__}."
        )
    if math.isnan(f_val) or math.isinf(f_val):
        raise ValueError(f"order must be finite, got {order!r}.")
    if f_val < 0:
        raise ValueError(f"order must be non-negative, got {order!r}.")
    if isinstance(order, int):
        return order
    if f_val.is_integer():
        return int(f_val)
    return f_val


def _extract_quiver_hs_kwargs(quiver: Any) -> dict[str, Any]:
    """Extract default `hs_kwargs` dictionary from `quiver` if present.

    Args:
        quiver (Any): Quiver instance or graph namespace.

    Returns:
        dict[str, Any]: Shallow copy of `quiver.hs_kwargs` or empty dict.
    """
    q_kw = getattr(quiver, "hs_kwargs", None) or (
        quiver.graph.graph.get("hs_kwargs")
        if hasattr(quiver, "graph") and hasattr(quiver.graph, "graph")
        else None
    )
    return dict(q_kw) if isinstance(q_kw, dict) and q_kw else {}


def _with_quiver_hs_kwargs(
    excluded_keys: frozenset[str] = frozenset(),
    coerce_int_order: bool = False,
) -> Any:
    """Populate `quiver.hs_kwargs` only for arguments omitted by the caller.

    Preserves the wrapped function's exact `inspect.signature` via
    `functools.wraps` while binding `quiver.hs_kwargs` prior to signature
    default application.

    Args:
        excluded_keys (frozenset[str], optional): Keys from `quiver.hs_kwargs`
            excluded from injection into the wrapped function. Defaults to
            `frozenset()`.
        coerce_int_order (bool, optional): Whether injected float `order`
            values should be cast to `int`. Defaults to `False`.

    Returns:
        Any: Function decorator preserving `inspect.signature`.
    """

    def _decorator(fn: Any) -> Any:
        """Wrap `fn` to merge omitted `quiver.hs_kwargs` entries.

        Args:
            fn (Any): Target Hilbert series callable.

        Returns:
            Any: Wrapped callable with `inspect.signature` preserved.
        """
        sig = inspect.signature(fn)
        var_kw_name: str | None = None
        for p_name, param in sig.parameters.items():
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                var_kw_name = p_name
                break

        @functools.wraps(fn)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            """Bind explicit arguments and populate missing `quiver.hs_kwargs`.

            Args:
                *args (Any): Positional arguments forwarded to `fn`.
                **kwargs (Any): Keyword arguments forwarded to `fn`.

            Returns:
                Any: Result of invoking `fn` with merged defaults.
            """
            bound = sig.bind_partial(*args, **kwargs)
            quiver = bound.arguments.get("quiver")
            q_kw = _extract_quiver_hs_kwargs(quiver)
            if q_kw:
                explicit_disable_wreath = (
                    bound.arguments.get("wreathed") is False
                    or bound.arguments.get("group") is False
                    or bound.arguments.get("subgroup") is False
                )
                for k, v in q_kw.items():
                    if k in excluded_keys:
                        continue
                    if explicit_disable_wreath and k in _WREATHING_KW_KEYS:
                        continue
                    val = (
                        int(v)
                        if (
                            coerce_int_order
                            and k == "order"
                            and isinstance(v, (int, float))
                            and not isinstance(v, bool)
                        )
                        else v
                    )
                    if (
                        k in sig.parameters
                        and sig.parameters[k].kind
                        != inspect.Parameter.VAR_KEYWORD
                    ):
                        if k not in bound.arguments:
                            bound.arguments[k] = val
                    elif var_kw_name is not None:
                        kw_map = bound.arguments.setdefault(var_kw_name, {})
                        if k not in kw_map:
                            kw_map[k] = val
            return fn(*bound.args, **bound.kwargs)

        return _wrapped

    return _decorator


def _algebra_total_rank(algebra: Any) -> int | None:
    """Compute the total Cartan rank of a simple or direct-sum Lie algebra.

    Args:
        algebra (Any): Lie algebra string, direct-sum string, or `RootSpace`
            instance.

    Returns:
        int | None: Total Cartan rank of the algebra, or `None` if
            unspecified.
    """
    from mqtools.liealgebras.root_space import RootSpace

    if algebra is None:
        return None
    if hasattr(algebra, "rank"):
        return int(algebra.rank)
    if isinstance(algebra, str):
        parts = [p.strip() for p in algebra.split("+") if p.strip()]
        total = 0
        for p in parts:
            if p.upper() in ("U1", "U(1)", "SO(2)", "D1"):
                total += 1
            elif p.upper() == "A0":
                total += 0
            else:
                total += RootSpace(p).rank
        return total
    return None


def _is_valid_free_hyper_char(
    poly_expr: Any, grading_var: sp.Symbol | None = None
) -> bool:
    """Check whether `poly_expr` is an admissible spin-1/2 free-hyper character.

    Each decoupled free hypermultiplet contributes two complex scalar
    half-hypers, so a physical spin-1/2 character must expand to a Laurent
    polynomial with strictly positive integer coefficients summing to an even
    integer `>= 2`.

    Args:
        poly_expr (Any): Candidate coefficient at `t^{1/2}` (or `t^1` when
            `double_charge=True`).
        grading_var (sp.Symbol | None, optional): Grading variable excluded from
            fugacity evaluation. Defaults to None.

    Returns:
        bool: True if `poly_expr` has positive integer coefficients with even
        total dimension `>= 2`.
    """
    raw = poly_expr.expr if isinstance(poly_expr, SeriesResult) else poly_expr
    poly = sp.expand(sp.sympify(raw))
    if poly == 0:
        return False
    if any(
        s.name in ("w", "omega") for s in getattr(poly, "free_symbols", set())
    ):
        poly = sp.expand(omega_z2_replace(poly).expr)
    total_dim = 0
    for term in sp.Add.make_args(poly):
        coeff, rest = term.as_coeff_Mul()
        if not coeff.is_Integer or int(coeff) <= 0:
            return False
        if grading_var is not None and rest.has(grading_var):
            return False
        total_dim += int(coeff)
    return total_dim >= 2 and total_dim % 2 == 0


def _strip_and_count_free_hypers(
    sr: SeriesResult,
    half_deg: int | sp.Rational | None = None,
) -> tuple[
    SeriesResult, int | sp.Expr, int | sp.Rational | None, sp.Expr, bool
]:
    """Factor out free hypermultiplets at `half_deg` and count half-hypers.

    For a Hilbert series `sr` (`sr[0] == 1`) with non-zero free-hypermultiplet
    character `chi_free = sr[half_deg]`, factors out `PE[chi_free * t^half_deg]`
    to isolate the interacting Hilbert series `sr_int` and evaluates the
    unrefined half-hypermultiplet count `n_free = chi_free(1, ..., 1)`. For a
    Plethystic Logarithm (`sr[0] == 0`), subtracts `chi_free * t^half_deg`.

    Args:
        sr (SeriesResult): Input graded Hilbert series or Plethystic Logarithm.
        half_deg (int | sp.Rational | None, optional): Free-hypermultiplet
            t-degree (`1` when `double_charge=True`, `1/2` otherwise).
            Defaults to `None` (inferred from `sr.double_charge`).

    Returns:
        tuple[SeriesResult, int | sp.Expr, int | sp.Rational | None, sp.Expr,
            bool]: Tuple `(sr_int, n_free, half_deg, free_char, is_pl)`.
    """
    g_var = sr.grading_var
    if not sr.expr.has(g_var):
        return sr, 0, None, sp.Integer(0), False

    if half_deg is None:
        half_deg = sp.Integer(1) if sr.double_charge else sp.Rational(1, 2)

    c0 = sr[0]
    free_char = sr[half_deg]
    if free_char == 0 or c0 not in (0, 1):
        return sr, 0, None, sp.Integer(0), False

    has_z2 = any(
        s.name in ("w", "omega")
        for s in getattr(sr.expr, "free_symbols", set())
    )
    if has_z2 and hasattr(free_char, "free_symbols"):
        free_char = omega_z2_replace(free_char).expr

    f_syms = {
        s: sp.Integer(1)
        for s in getattr(free_char, "free_symbols", set())
        if s != g_var
    }
    n_free_val = sp.nsimplify(
        free_char.subs(f_syms) if f_syms else free_char, rational=True
    )
    n_free: int | sp.Expr = (
        int(n_free_val)
        if getattr(n_free_val, "is_Integer", False)
        else n_free_val
    )

    asc = _extract_ascending_terms(sr, g_var)
    max_deg = int(max((d for d, _ in asc), default=0)) if asc else 0
    ord_meta = int(sr.order) if sr.order is not None else 0
    eff_ord: int | float = max(max_deg, ord_meta) or 6

    if c0 == 1:
        pl_sr = sr.pl(order=eff_ord)
        if has_z2:
            pl_sr = omega_z2_replace(pl_sr)
        pl_int_expr = sp.expand(pl_sr.expr - free_char * (g_var**half_deg))
        if pl_int_expr == 0:
            sr_int = sr._clone(sp.Integer(1), order=eff_ord)
            return sr_int, n_free, half_deg, free_char, False
        pl_int = pl_sr._clone(pl_int_expr, order=eff_ord)
        sr_int = pl_int.pe(order=eff_ord)
        if has_z2 or any(
            s.name in ("w", "omega")
            for s in getattr(sr_int.expr, "free_symbols", set())
        ):
            sr_int = omega_z2_replace(sr_int)
        return sr_int, n_free, half_deg, free_char, False

    if has_z2:
        sr = omega_z2_replace(sr)
    sr_int_pl = sr._clone(
        sp.expand(sr.expr - free_char * (g_var**half_deg)),
        order=eff_ord,
    )
    return sr_int_pl, n_free, half_deg, free_char, True


def _restore_unrefined_free_hypers(
    rew_int: SeriesResult,
    n_free: int | sp.Expr,
    half_deg: int | sp.Rational | None,
    is_pl: bool = False,
) -> SeriesResult:
    """Restore unrefined free hypermultiplets at `half_deg` to `rew_int`.

    Multiplies an interacting Hilbert series `rew_int` by
    `PE[n_free * t^half_deg]` truncated to `rew_int.order` (or adds
    `n_free * t^half_deg` when `is_pl=True`).

    Args:
        rew_int (SeriesResult): Interacting series in target simple-root
            fugacities.
        n_free (int | sp.Expr): Unrefined half-hypermultiplet count.
        half_deg (int | sp.Rational | None): Free-hypermultiplet t-degree.
        is_pl (bool, optional): Whether `rew_int` is a Plethystic Logarithm.
            Defaults to `False`.

    Returns:
        SeriesResult: Series with unrefined free hypermultiplets restored at
            `t^half_deg`.
    """
    if n_free == 0 or half_deg is None:
        return rew_int

    g_var = rew_int.grading_var
    asc_int = _extract_ascending_terms(rew_int, g_var) or [
        (sp.Integer(0), rew_int.expr)
    ]
    max_deg = int(max((d for d, _ in asc_int), default=0))
    ord_meta = int(rew_int.order) if rew_int.order is not None else 0
    eff_ord: int | float = max(max_deg, ord_meta) or 6

    if is_pl:
        return rew_int._clone(
            sp.expand(rew_int.expr + n_free * (g_var**half_deg)),
            order=eff_ord,
        )

    free_pe = SeriesResult(
        n_free * (g_var**half_deg),
        grading_var=g_var,
        order=eff_ord,
        double_charge=rew_int.double_charge,
    ).pe(order=eff_ord)
    asc_free = _extract_ascending_terms(free_pe, g_var) or [
        (sp.Integer(0), free_pe.expr)
    ]
    lim_sym = sp.nsimplify(eff_ord, rational=True)
    by_deg: dict[Any, list[sp.Expr]] = {}
    for d1, c1 in asc_int:
        if c1 == 0:
            continue
        for d2, c2 in asc_free:
            if c2 == 0:
                continue
            d_tot = sp.nsimplify(d1 + d2, rational=True)
            if d_tot <= lim_sym:
                by_deg.setdefault(d_tot, []).append(c1 * c2)
    terms = [
        sp.expand(sp.Add(*clist)) * (g_var**d_k if d_k != 0 else sp.Integer(1))
        for d_k, clist in sorted(by_deg.items())
    ]
    prod_expr = sp.Add(*terms) if terms else sp.Integer(0)
    return rew_int._clone(
        prod_expr,
        fugacities=rew_int.fugacities,
        algebra=rew_int.algebra,
        order=eff_ord,
    )


def rewrite_in_fugacities(
    series: Any,
    fugacity_map: Any,
    fugacities: Any = None,
    target_fugacities: Any = None,
    slansky: bool = False,
) -> Any:
    """Rewrite a series in new fugacities using a substitution map or algebra.

    Handles lists of coefficients (such as the output of `hilbert_series` or
    `pl` with `as_list=True`), `SeriesResult` instances, or `sympy.Expr`
    objects. When `fugacity_map` is a Lie algebra identifier string (e.g.
    `"A2"` or `"E6"`), the isomorphism mapping from the source fugacities to
    canonical simple-root fugacities is automatically determined from the
    adjoint coefficient of `series`.

    Args:
        series (SeriesResult | sp.Expr | list): A single series expression or a
            list of graded coefficient expressions.
        fugacity_map (dict | str): Dictionary mapping old variables to new
            expressions, a match dictionary returned by `identify_algebra`, or
            a target Lie algebra string.
        fugacities (Sequence[sp.Symbol | str] | None, optional): Source
            fugacity variables when `fugacity_map` is an algebra string.
            Defaults to `None` (auto-detected).
        target_fugacities (Sequence[sp.Symbol | str] | None, optional): Target
            simple-root fugacity variables when `fugacity_map` is an algebra
            string. Defaults to `None`.
        slansky (bool, optional): If `True`, matches against the Slansky
            simple-root ordering when `fugacity_map` is an algebra string.
            Defaults to `False`.

    Returns:
        SeriesResult | list: The rewritten series in the same container format
        (`SeriesResult` for single expressions, `list` for coefficient
        lists).

    Raises:
        ValueError: If no fugacity mapping is found for a target algebra
            string.
        TypeError: If `fugacity_map` is neither a dictionary nor an algebra
            string.
    """
    from mqtools.liealgebras.characters import (
        _cartan_constant_term,
        _orthogonalize_u1_mapping,
        adjoint_character,
        canonicalize_algebra,
        find_fugacity_mapping,
    )

    is_sr = isinstance(series, SeriesResult)
    raw_series = series.expr if is_sr else series
    resolved_algebra: str | None = None
    n_free_hypers: int | sp.Expr = 0
    free_half_deg: int | sp.Rational | None = None
    is_pl_free = False

    # Resolve fugacity_map if an identify_algebra dict or algebra name string
    actual_map: dict[Any, Any] = {}
    if isinstance(fugacity_map, dict):
        if hasattr(fugacity_map, "_require_invertible_torus_map"):
            fugacity_map._require_invertible_torus_map()
        if (
            "manifest_algebra" in fugacity_map
            or "config" in fugacity_map
            or "algebra" in fugacity_map
        ):
            resolved_algebra = (
                fugacity_map.get("manifest_algebra")
                or fugacity_map.get("config")
                or fugacity_map.get("algebra")
            )
            if not isinstance(raw_series, list):
                g_var = _resolve_grading_var(series)
                sr_in = (
                    series
                    if is_sr
                    else SeriesResult(raw_series, grading_var=g_var)
                )
                if sr_in.expr.has(g_var):
                    h_deg = fugacity_map.get(
                        "free_hyper_degree",
                        sp.Integer(1)
                        if sr_in.double_charge
                        else sp.Rational(1, 2),
                    )
                    if (
                        fugacity_map.get("has_free_hypers")
                        and getattr(fugacity_map, "_interacting_series", None)
                        is not None
                        and getattr(fugacity_map, "_series", None) is series
                    ):
                        sr_int = fugacity_map._interacting_series
                        n_free_hypers = fugacity_map.get("free_hyper_count", 0)
                        free_half_deg = h_deg
                        is_pl_free = False
                        raw_series = sr_int.expr
                    elif (
                        sr_in[0] in (0, 1)
                        and sr_in[h_deg] != 0
                        and _is_valid_free_hyper_char(sr_in[h_deg], g_var)
                    ):
                        (
                            sr_int,
                            n_free_hypers,
                            free_half_deg,
                            _,
                            is_pl_free,
                        ) = _strip_and_count_free_hypers(sr_in, half_deg=h_deg)
                        raw_series = sr_int.expr
        if "mapping" in fugacity_map and isinstance(
            fugacity_map["mapping"], dict
        ):
            raw_map = fugacity_map["mapping"]
        elif "forward_map" in fugacity_map and isinstance(
            fugacity_map["forward_map"], dict
        ):
            raw_map = fugacity_map["forward_map"]
        else:
            raw_map = fugacity_map
    elif isinstance(fugacity_map, str):
        resolved_algebra = canonicalize_algebra(fugacity_map)
        alg_rank = _algebra_total_rank(resolved_algebra)
        g_var = _resolve_grading_var(series)
        if isinstance(raw_series, list):
            adj_coeff = raw_series[1] if len(raw_series) > 1 else raw_series[0]
            src_fugs = (
                _resolve_symbol_list(series, None, grading_var=g_var)
                if fugacities is None
                else _resolve_symbol_list(
                    series,
                    fugacities,
                    grading_var=g_var,
                    expected_rank=alg_rank,
                )
            )
        else:
            sr_temp = (
                series if is_sr else SeriesResult(raw_series, grading_var=g_var)
            )
            deg = 2 if sr_temp.double_charge else 1
            if sr_temp.expr.has(g_var):
                if (
                    sr_temp[deg] == 0
                    or _cartan_constant_term(sr_temp[deg]) <= 0
                ):
                    alt_deg = 2 if deg == 1 else 1
                    if (
                        sr_temp[alt_deg] != 0
                        and _cartan_constant_term(sr_temp[alt_deg]) > 0
                    ):
                        deg = alt_deg
                h_deg = (
                    sp.Integer(1)
                    if deg == 2
                    else (sp.Rational(1, 2) if deg == 1 else None)
                )
                if (
                    h_deg is not None
                    and sr_temp[0] in (0, 1)
                    and sr_temp[h_deg] != 0
                ):
                    (
                        sr_temp,
                        n_free_hypers,
                        free_half_deg,
                        _,
                        is_pl_free,
                    ) = _strip_and_count_free_hypers(sr_temp, half_deg=h_deg)
                    raw_series = sr_temp.expr
            adj_coeff = sr_temp[deg] if sr_temp.expr.has(g_var) else raw_series
            if adj_coeff == 0 and sr_temp.expr.has(g_var):
                adj_coeff = sr_temp[2 if deg == 1 else 1]
            src_fugs = (
                _resolve_symbol_list(
                    adj_coeff if n_free_hypers != 0 else sr_temp,
                    None,
                    grading_var=g_var,
                )
                if fugacities is None
                else _resolve_symbol_list(
                    sr_temp,
                    fugacities,
                    grading_var=g_var,
                    expected_rank=alg_rank,
                )
            )
        tgt_fugs = (
            _resolve_symbol_list(
                series,
                target_fugacities,
                grading_var=g_var,
                expected_rank=alg_rank,
                default_prefix="y",
            )
            if target_fugacities is not None
            else [
                sp.Symbol(f"y{i + 1}", positive=True)
                for i in range(alg_rank or len(src_fugs))
            ]
        )

        target_adj = adjoint_character(
            resolved_algebra, tgt_fugs, slansky=slansky
        )
        found_map = find_fugacity_mapping(
            sp.sympify(adj_coeff),
            src_fugs,
            sp.sympify(target_adj),
            tgt_fugs,
        )
        if found_map is None:
            raise ValueError(
                f"Could not find a fugacity mapping from {src_fugs} to "
                f"algebra '{fugacity_map}'."
            )
        if (
            "U1" in resolved_algebra
            and not isinstance(raw_series, list)
            and sr_temp.expr.has(g_var)
        ):
            found_map = _orthogonalize_u1_mapping(
                sr_temp.expr,
                g_var,
                deg,
                resolved_algebra,
                found_map,
                tgt_fugs,
            )
        raw_map = found_map
    else:
        raise TypeError(
            f"fugacity_map must be a dict or algebra string, got "
            f"{type(fugacity_map)}."
        )

    # Match string or Symbol keys against free symbols in series
    free_by_name: dict[str, sp.Symbol] = {}
    if isinstance(raw_series, list):
        for c in raw_series:
            if hasattr(c, "free_symbols"):
                for s in c.free_symbols:
                    free_by_name[s.name] = s
    elif hasattr(raw_series, "free_symbols"):
        for s in raw_series.free_symbols:
            free_by_name[s.name] = s

    for k, v in raw_map.items():
        key_sym = (
            free_by_name.get(k, sp.Symbol(k, positive=True))
            if isinstance(k, str)
            else free_by_name.get(k.name, k)
            if isinstance(k, sp.Symbol)
            else k
        )
        val_sym = (
            free_by_name.get(v, sp.Symbol(v, positive=True))
            if isinstance(v, str)
            else v.expr
            if isinstance(v, SeriesResult)
            else v
        )
        actual_map[key_sym] = val_sym

    map_powers: dict[sp.Symbol, dict[sp.Basic, sp.Expr]] | None = {}
    for k_s, v_s in actual_map.items():
        v_symp = sp.sympify(v_s)
        c_v, rest_v = v_symp.as_coeff_Mul()
        p_dict = rest_v.as_powers_dict()
        if c_v == 1 and all(isinstance(b, sp.Symbol) for b in p_dict):
            map_powers[k_s] = p_dict
        else:
            map_powers = None
            break

    def _sub_and_powsimp(expr_item: Any) -> Any:
        """Substitute fugacities and simplify exponents under `posify`.

        Args:
            expr_item (Any): Symbolic expression or scalar constant.

        Returns:
            Any: Substituted and exponent-simplified expression.
        """
        if not hasattr(expr_item, "subs"):
            return expr_item
        if map_powers is not None:
            new_terms: list[sp.Expr] = []
            fast_ok = True
            for term in sp.Add.make_args(expr_item):
                coeff, rest = term.as_coeff_Mul()
                out_powers: dict[sp.Basic, sp.Expr] = {}
                other_factors: list[sp.Expr] = [coeff] if coeff != 1 else []
                for f in sp.Mul.make_args(rest):
                    if f == 1:
                        continue
                    if f.is_Symbol and f in map_powers:
                        for tgt_s, tgt_e in map_powers[f].items():
                            out_powers[tgt_s] = out_powers.get(tgt_s, 0) + tgt_e
                    elif isinstance(f, sp.Pow) and f.base in map_powers:
                        exp = f.exp
                        for tgt_s, tgt_e in map_powers[f.base].items():
                            out_powers[tgt_s] = (
                                out_powers.get(tgt_s, 0) + exp * tgt_e
                            )
                    elif any(f.has(k_s) for k_s in map_powers):
                        fast_ok = False
                        break
                    else:
                        other_factors.append(f)
                if not fast_ok:
                    break
                for tgt_s, tot_e in out_powers.items():
                    if tot_e != 0:
                        other_factors.append(tgt_s**tot_e)
                new_terms.append(
                    sp.Mul(*other_factors) if other_factors else sp.Integer(1)
                )
            if fast_ok:
                return sp.Add(*new_terms) if new_terms else sp.Integer(0)

        subbed = expr_item.subs(actual_map)
        pos_e, reps = sp.posify(subbed)
        return sp.powsimp(pos_e).subs(reps)

    if isinstance(raw_series, list):
        return [_sub_and_powsimp(c) for c in raw_series]

    rewritten = _sub_and_powsimp(raw_series)
    eff_slansky = bool(slansky or (series.slansky if is_sr else False))
    if is_sr:
        out_sr = series._clone(
            rewritten,
            algebra=resolved_algebra or series.algebra,
            slansky=eff_slansky,
        )
    else:
        out_sr = SeriesResult(
            rewritten, algebra=resolved_algebra, slansky=eff_slansky
        )
    if n_free_hypers != 0 and free_half_deg is not None:
        out_sr = _restore_unrefined_free_hypers(
            out_sr, n_free_hypers, free_half_deg, is_pl=is_pl_free
        )
    return out_sr


def decompose_series_characters(
    series: Any,
    fugacities: Any = None,
    algebra: Any = None,
    grading_var: str | sp.Symbol | None = None,
    slansky: bool = False,
    order: int | float | None = None,
    max_t: int | float | None = None,
    max_order: int | float | None = None,
    _return_deg_pairs: bool = False,
) -> Any:
    """Decompose a graded series order-by-order into Lie algebra irreps.

    Supports both the three-argument signature
    `decompose_series_characters(series, fugacities, algebra)` and the
    two-argument shorthand `decompose_series_characters(series, algebra)`
    where `fugacities` are automatically detected from the non-grading free
    symbols of `series`.

    Args:
        series (SeriesResult | sp.Expr | list): A single series expression or a
            list of graded polynomials.
        fugacities (Sequence[sp.Symbol | str] | str | None, optional): Character
            fugacities, or the target `algebra` when `algebra is None`.
        algebra (str | RootSpace | dict | None, optional): Target Lie algebra
            (e.g. `"E6"`, `"A2"`) or `AlgebraMatch` dictionary. Defaults to
            `None`.
        grading_var (str | sp.Symbol | None, optional): Grading variable `t` to
            expand over. Defaults to `None` (auto-detected as `t`).
        slansky (bool, optional): If `True`, uses the Slansky convention for
            Dynkin labels. Defaults to `False`.
        order (int | float | None, optional): Optional maximum `t`-degree to
            decompose up to. Defaults to `None`.
        max_t (int | float | None, optional): Alias for `order`. Defaults to
            `None`.
        max_order (int | float | None, optional): Alias for `order`. Defaults
            to `None`.
        _return_deg_pairs (bool, optional): Internal flag to return
            `(degree, decomp_dict)` pairs (preserving half-integer powers).
            Defaults to `False`.

    Returns:
        list | dict: Decomposed series where polynomial coefficients are
        replaced by dictionaries mapping Dynkin label tuples to multiplicities.

    Raises:
        ValueError: If the target `algebra` is not specified.
    """
    from mqtools.liealgebras.characters import (
        canonicalize_algebra,
        character_decomposition,
    )
    from mqtools.liealgebras.root_space import RootSpace

    eff_limit = (
        order
        if order is not None
        else max_t
        if max_t is not None
        else max_order
    )

    # Support 2-argument call decompose_series_characters(series, "A2")
    if algebra is None and (
        isinstance(fugacities, (str, RootSpace))
        or (
            isinstance(fugacities, dict)
            and (
                "manifest_algebra" in fugacities
                or "config" in fugacities
                or "algebra" in fugacities
            )
        )
    ):
        algebra = fugacities
        fugacities = None

    if isinstance(algebra, dict) and (
        "manifest_algebra" in algebra
        or "config" in algebra
        or "algebra" in algebra
    ):
        if hasattr(algebra, "_require_invertible_torus_map"):
            algebra._require_invertible_torus_map()
        alg_match = algebra
        algebra = (
            alg_match.get("manifest_algebra")
            or alg_match.get("config")
            or alg_match.get("algebra")
        )
        f_map = alg_match.get("forward_map") or alg_match.get("mapping")
        if isinstance(f_map, dict) and f_map:
            src_syms = alg_match.get("source_fugacities") or list(f_map.keys())
            tgt_syms = alg_match.get("target_fugacities") or []
            src_names = {str(s) for s in src_syms}
            tgt_names = {str(s) for s in tgt_syms}
            if isinstance(series, list):
                free_names = {
                    s.name
                    for item in series
                    for s in getattr(
                        item.expr
                        if isinstance(item, SeriesResult)
                        else sp.sympify(item),
                        "free_symbols",
                        set(),
                    )
                }
            else:
                raw_s = (
                    series.expr if isinstance(series, SeriesResult) else series
                )
                free_names = {
                    s.name for s in getattr(raw_s, "free_symbols", set())
                }
            if (free_names & (src_names - tgt_names)) and not (
                isinstance(series, SeriesResult) and series.algebra is not None
            ):
                series = rewrite_in_fugacities(series, alg_match)
                if fugacities is None and tgt_syms:
                    fugacities = list(tgt_syms)

    if algebra is None and isinstance(series, SeriesResult):
        algebra = series.algebra

    if algebra is None:
        raise ValueError(
            "Target 'algebra' must be specified for character decomposition."
        )

    if isinstance(algebra, str):
        algebra = canonicalize_algebra(algebra)

    g_var = _resolve_grading_var(series, grading_var)
    alg_rank = _algebra_total_rank(algebra)

    # Resolve fugacities against series (or list of expressions)
    if isinstance(series, list):
        dummy_expr = sp.Add(
            *[
                c.expr if isinstance(c, SeriesResult) else sp.sympify(c)
                for c in series
                if c != 0
            ]
        )
        resolved_fugs = _resolve_symbol_list(
            dummy_expr, fugacities, grading_var=g_var, expected_rank=alg_rank
        )
    else:
        resolved_fugs = _resolve_symbol_list(
            series, fugacities, grading_var=g_var, expected_rank=alg_rank
        )

    def _decompose(c: Any) -> Any:
        """Decompose a single graded coefficient into irreducible characters.

        Args:
            c (Any): Polynomial coefficient expression or scalar constant.

        Returns:
            Any: Dictionary of highest-weight multiplicities or scalar
                constant.
        """
        c_raw = c.expr if isinstance(c, SeriesResult) else c
        if c_raw == 0 or c_raw == 1 or isinstance(c_raw, (int, float)):
            return int(c_raw) if c_raw in (0, 1) else c_raw
        if (
            isinstance(c_raw, (sp.Integer, sp.Rational))
            and not c_raw.free_symbols
            and c_raw in (0, 1)
        ):
            return int(c_raw) if c_raw in (0, 1) else c_raw
        eff_fugs = (
            None
            if (
                isinstance(c_raw, (sp.Integer, sp.Rational))
                and not c_raw.free_symbols
                and alg_rank is not None
                and len(resolved_fugs) < alg_rank
            )
            else resolved_fugs
        )
        return character_decomposition(
            c_raw, eff_fugs, algebra, slansky=slansky
        )

    if isinstance(series, list):
        sliced = (
            series[: int(eff_limit) + 1] if eff_limit is not None else series
        )
        if _return_deg_pairs:
            return [
                (sp.Integer(k), _decompose(c)) for k, c in enumerate(sliced)
            ]
        return [_decompose(c) for c in sliced]

    raw_expr = series.expr if isinstance(series, SeriesResult) else series
    if (
        g_var is not None
        and hasattr(raw_expr, "free_symbols")
        and g_var in raw_expr.free_symbols
    ):
        asc = _extract_ascending_terms(series, g_var)
        if asc is None:
            eff_ord = (
                int(eff_limit)
                if eff_limit is not None
                else series.order
                if isinstance(series, SeriesResult) and series.order is not None
                else 6
            )
            expanded = _taylor_expand_rational(raw_expr, g_var, order=eff_ord)
            asc = _extract_ascending_terms(expanded, g_var)

        if asc is not None:
            if any(d < 0 for d, c in asc if c != 0):
                raise ValueError(
                    "decompose_series_characters does not support negative "
                    "grading exponents."
                )
            if eff_limit is not None:
                lim_sym = sp.nsimplify(eff_limit, rational=True)
                asc = [(d, c) for d, c in asc if d <= lim_sym]
            if _return_deg_pairs:
                return [(d, _decompose(c)) for d, c in asc]
            def _is_int_deg(val: Any) -> bool:
                """Check whether a degree value is an exact integer.

                Args:
                    val (Any): Python `int`/`float` or SymPy numeric degree.

                Returns:
                    bool: `True` when `val` represents an integer degree.
                """
                if isinstance(val, bool):
                    return False
                if isinstance(val, int):
                    return True
                if isinstance(val, float):
                    return val.is_integer()
                attr = getattr(val, "is_integer", False)
                return bool(attr() if callable(attr) else attr)

            if all(_is_int_deg(d) for d, _ in asc):
                max_deg = (
                    int(eff_limit)
                    if eff_limit is not None
                    else max((int(d) for d, _ in asc if d >= 0), default=0)
                )
                coeff_map = {int(d): c for d, c in asc}
                return [
                    _decompose(coeff_map.get(k, sp.Integer(0)))
                    for k in range(max_deg + 1)
                ]
            if all(_is_int_deg(2 * d) for d, _ in asc):
                max_2x = (
                    int(round(2 * float(eff_limit)))
                    if eff_limit is not None
                    else max(
                        (int(2 * d) for d, _ in asc if d >= 0), default=0
                    )
                )
                coeff_map_2x = {int(2 * d): c for d, c in asc}
                return [
                    _decompose(coeff_map_2x.get(k, sp.Integer(0)))
                    for k in range(max_2x + 1)
                ]
            return [_decompose(c) for _, c in asc]

    if _return_deg_pairs:
        return [(sp.Integer(0), _decompose(raw_expr))]
    return _decompose(raw_expr)


def collect_expansion(
    expr: Any, grading_var: str | sp.Symbol | None = None
) -> SeriesResult:
    """Collect terms in an expanded series with respect to `grading_var`.

    Simplifies fractional and negative exponents over topological fugacities,
    expands each coefficient, and collects terms in powers of `grading_var`
    (analogous to Mathematica's `Collect[expr, grading_var]`).

    Args:
        expr (SeriesResult | sp.Expr): Expanded Hilbert series expression.
        grading_var (str | sp.Symbol | None, optional): Grading variable symbol
            or string name. Defaults to `t`.

    Returns:
        SeriesResult: Series expression collected in powers of `grading_var`.
    """
    if isinstance(expr, (list, tuple)):
        expr = SeriesResult(expr, grading_var=grading_var)
    is_sr = isinstance(expr, SeriesResult)
    g_var = _resolve_grading_var(expr, grading_var)
    raw_expr = expr.expr if is_sr else sp.sympify(expr)

    asc = _extract_ascending_terms(expr if is_sr else raw_expr, g_var)
    if asc is not None:
        terms = [
            coeff * (g_var**deg if deg != 0 else sp.Integer(1))
            for deg, coeff in asc
            if coeff != 0
        ]
        res = sp.Add(*terms) if terms else sp.Integer(0)
    else:
        pos_expr, reps = sp.posify(raw_expr)
        clean_expr = sp.powsimp(pos_expr).subs(reps)
        collected = sp.collect(clean_expr, g_var, evaluate=False)
        if isinstance(collected, dict):
            terms = [sp.expand(coeff) * p for p, coeff in collected.items()]
            res = sp.Add(*terms) if terms else sp.Integer(0)
        else:
            res = sp.expand(collected)

    if is_sr:
        return expr._clone(res, grading_var=g_var)
    return SeriesResult(res, grading_var=g_var)


def omega_z2_replace(
    expr: Any, omega_var: str | sp.Symbol = "w"
) -> SeriesResult:
    """Reduce integer powers of a Z_2 fugacity modulo omega^2 = 1.

    Replaces omega^n -> omega for odd n and omega^n -> 1 for even n.

    Args:
        expr (SeriesResult | sp.Expr): Input series or polynomial expression.
        omega_var (str | sp.Symbol, optional): Discrete Z_2 fugacity
            variable or name. Defaults to `"w"`.

    Returns:
        SeriesResult: Reduced series expression.
    """
    is_sr = isinstance(expr, SeriesResult)
    raw_expr = expr.expr if is_sr else sp.sympify(expr)

    if isinstance(omega_var, str):
        target_name = omega_var
        omega_sym = None
        if hasattr(raw_expr, "free_symbols"):
            for s in raw_expr.free_symbols:
                if s.name == target_name:
                    omega_sym = s
                    break
        if omega_sym is None:
            omega_sym = sp.Symbol(target_name, positive=True)
    else:
        omega_sym = omega_var
        if hasattr(raw_expr, "free_symbols"):
            for s in raw_expr.free_symbols:
                if s.name == omega_var.name:
                    omega_sym = s
                    break

    res = raw_expr.replace(
        lambda e: e.is_Pow and e.base == omega_sym and e.exp.is_Integer,
        lambda e: omega_sym if e.exp % 2 != 0 else sp.Integer(1),
    )
    if is_sr:
        return expr._clone(res)
    return SeriesResult(res)


def _apply_subscript_replacements(expr: sp.Expr) -> sp.Expr:
    """Replace numbered symbol names `z0` with subscripted `z_0`.

    Args:
        expr (sp.Expr): Symbolic expression containing numbered variables.

    Returns:
        sp.Expr: Expression with numbered variables formatted as LaTeX
            subscripts.
    """
    if not hasattr(expr, "free_symbols"):
        return expr
    replacements = {}
    for sym in expr.free_symbols:
        m_chi_alg = re.fullmatch(
            r"chi\(([A-Za-z0-9]+),\[([-\d,\s]+)\]\)", sym.name
        )
        if m_chi_alg:
            alg_raw = m_chi_alg.group(1)
            m_alg = re.fullmatch(r"([A-Za-z]+)(\d+)", alg_raw)
            alg_tex = (
                f"{m_alg.group(1)}_{{{m_alg.group(2)}}}" if m_alg else alg_raw
            )
            labels = ",".join(
                x.strip() for x in m_chi_alg.group(2).split(",") if x.strip()
            )
            replacements[sym] = sp.Symbol(rf"\chi^{{{alg_tex}}}_{{[{labels}]}}")
            continue
        m_chi = re.fullmatch(r"chi\[([-\d,\s]+)\]", sym.name)
        if m_chi:
            labels = ",".join(
                x.strip() for x in m_chi.group(1).split(",") if x.strip()
            )
            replacements[sym] = sp.Symbol(rf"\chi_{{[{labels}]}}")
            continue
        m_two = re.fullmatch(r"([a-zA-Z]+)(\d+)_(\d+)", sym.name)
        if m_two:
            new_name = f"{m_two.group(1)}_{{{m_two.group(2)},{m_two.group(3)}}}"
            replacements[sym] = sp.Symbol(new_name)
            continue
        match = re.fullmatch(r"([a-zA-Z]+)_?(\d+)", sym.name)
        if match:
            new_name = f"{match.group(1)}_{{{match.group(2)}}}"
            if new_name != sym.name:
                replacements[sym] = sp.Symbol(new_name)
    return expr.subs(replacements) if replacements else expr


def _apply_mathematica_replacements(expr: sp.Expr) -> sp.Expr:
    """Replace numbered symbol names `z0` with `z(0)` for Mathematica.

    Args:
        expr (sp.Expr): Symbolic expression containing numbered variables.

    Returns:
        sp.Expr: Expression with numbered variables formatted as indexed
            functions.
    """
    if not hasattr(expr, "free_symbols"):
        return expr
    replacements = {}
    for sym in expr.free_symbols:
        m_chi_alg = re.fullmatch(
            r"chi\(([A-Za-z0-9]+),\[([-\d,\s]+)\]\)", sym.name
        )
        if m_chi_alg:
            alg_sym = sp.Symbol(m_chi_alg.group(1))
            args = [
                sp.Integer(int(x.strip()))
                for x in m_chi_alg.group(2).split(",")
                if x.strip()
            ]
            func = sp.Function("chi")
            replacements[sym] = func(alg_sym, sp.Tuple(*args))
            continue
        m_chi = re.fullmatch(r"chi\[([-\d,\s]+)\]", sym.name)
        if m_chi:
            args = [
                sp.Integer(int(x.strip()))
                for x in m_chi.group(1).split(",")
                if x.strip()
            ]
            func = sp.Function("chi")
            replacements[sym] = func(*args)
            continue
        m_two = re.fullmatch(r"([a-zA-Z]+)(\d+)_(\d+)", sym.name)
        if m_two:
            func = sp.Function(m_two.group(1))
            replacements[sym] = func(int(m_two.group(2)), int(m_two.group(3)))
            continue
        match = re.fullmatch(r"([a-zA-Z]+)_?(\d+)", sym.name)
        if match:
            func = sp.Function(match.group(1))
            replacements[sym] = func(int(match.group(2)))
    return expr.subs(replacements) if replacements else expr


def to_latex(expr: Any, grading_var: str | sp.Symbol | None = None) -> str:
    """Convert a series or polynomial to LaTeX in ascending powers of `t`.

    Numbered variables (such as `z0`, `z1`, `x_1`) are formatted with
    LaTeX subscripts (`z_{0}`, `z_{1}`, `x_{1}`), and series terms are ordered
    from `t^0` upward.

    Args:
        expr (SeriesResult | sp.Expr): Symbolic series or polynomial expression.
        grading_var (str | sp.Symbol | None, optional): Grading variable `t`.
            Defaults to `None` (auto-detected as `t`).

    Returns:
        str: LaTeX representation of `expr`.
    """
    if (
        not isinstance(expr, SeriesResult)
        and hasattr(expr, "to_latex")
        and callable(expr.to_latex)
    ):
        return expr.to_latex()
    if isinstance(expr, (list, tuple)):
        expr = SeriesResult(expr, grading_var=grading_var)
    g_var = _resolve_grading_var(expr, grading_var)
    raw_expr = expr.expr if isinstance(expr, SeriesResult) else sp.sympify(expr)

    terms = _extract_ascending_terms(raw_expr, g_var)
    if terms is None:
        rat_parts = _decompose_rational_ascending(raw_expr, g_var)
        if rat_parts is None:
            sub_expr = _apply_subscript_replacements(sp.powsimp(raw_expr))
            return sp.latex(sub_expr)
        num, den_factors = rat_parts
        num_ltx = to_latex(num, grading_var=g_var)
        fac_ltxs: list[str] = []
        for fac in den_factors:
            if isinstance(fac, sp.Pow):
                b_ltx = to_latex(fac.base, grading_var=g_var)
                b_terms = _extract_ascending_terms(fac.base, g_var)
                if (
                    (b_terms is not None and len(b_terms) > 1)
                    or isinstance(fac.base, (sp.Add, sp.Mul, sp.Pow))
                    or " + " in b_ltx
                    or " - " in b_ltx
                ):
                    b_ltx = f"\\left({b_ltx}\\right)"
                fac_ltxs.append(f"{b_ltx}^{{{sp.latex(fac.exp)}}}")
            else:
                f_ltx = to_latex(fac, grading_var=g_var)
                f_terms = _extract_ascending_terms(fac, g_var)
                if len(den_factors) > 1 and (
                    (f_terms is not None and len(f_terms) > 1)
                    or isinstance(fac, sp.Add)
                    or " + " in f_ltx
                    or " - " in f_ltx
                ):
                    f_ltx = f"\\left({f_ltx}\\right)"
                fac_ltxs.append(f_ltx)
        den_ltx = " ".join(fac_ltxs)
        return f"\\frac{{{num_ltx}}}{{{den_ltx}}}"

    t_latex = sp.latex(_apply_subscript_replacements(g_var))
    parts: list[str] = []
    for deg, coeff in terms:
        if coeff == 0:
            continue
        c_sub = _apply_subscript_replacements(coeff)
        c_ltx = sp.latex(c_sub)

        if deg == 0:
            parts.append(c_ltx)
            continue

        if deg == 1:
            t_part = t_latex
        else:
            t_part = f"{t_latex}^{{{sp.latex(sp.sympify(deg))}}}"

        if coeff == 1:
            parts.append(t_part)
        elif coeff == -1:
            parts.append(f"- {t_part}")
        elif isinstance(coeff, sp.Add):
            parts.append(f"\\left({c_ltx}\\right) {t_part}")
        else:
            parts.append(f"{c_ltx} {t_part}")

    if not parts:
        return "0"

    out = parts[0]
    for p in parts[1:]:
        p_strip = p.strip()
        if p_strip.startswith("-"):
            out += f" - {p_strip[1:].strip()}"
        else:
            out += f" + {p_strip}"
    return out


def to_mathematica(
    expr: Any, grading_var: str | sp.Symbol | None = None
) -> str:
    """Convert a series or polynomial to Mathematica in ascending powers.

    Numbered variables (such as `z0`, `z1`, `x_1`) are formatted as
    indexed expressions (`z[0]`, `z[1]`, `x[1]`), and series terms are
    ordered from `t^0` upward.

    Args:
        expr (SeriesResult | sp.Expr): Symbolic series or polynomial expression.
        grading_var (str | sp.Symbol | None, optional): Grading variable `t`.
            Defaults to `None` (auto-detected as `t`).

    Returns:
        str: Mathematica code representation of `expr`.
    """
    if (
        not isinstance(expr, SeriesResult)
        and hasattr(expr, "to_mathematica")
        and callable(expr.to_mathematica)
    ):
        return expr.to_mathematica()
    if isinstance(expr, (list, tuple)):
        expr = SeriesResult(expr, grading_var=grading_var)
    g_var = _resolve_grading_var(expr, grading_var)
    raw_expr = expr.expr if isinstance(expr, SeriesResult) else sp.sympify(expr)

    terms = _extract_ascending_terms(raw_expr, g_var)
    if terms is None:
        rat_parts = _decompose_rational_ascending(raw_expr, g_var)
        if rat_parts is None:
            sub_expr = _apply_mathematica_replacements(sp.powsimp(raw_expr))
            return mathematica_code(sub_expr)
        num, den_factors = rat_parts
        num_terms = _extract_ascending_terms(num, g_var)
        num_m = to_mathematica(num, grading_var=g_var)
        if (
            (num_terms is not None and len(num_terms) > 1)
            or " + " in num_m
            or " - " in num_m
        ):
            num_m = f"({num_m})"
        fac_ms: list[str] = []
        for fac in den_factors:
            if isinstance(fac, sp.Pow):
                b_m = to_mathematica(fac.base, grading_var=g_var)
                b_terms = _extract_ascending_terms(fac.base, g_var)
                if (
                    (b_terms is not None and len(b_terms) > 1)
                    or isinstance(fac.base, (sp.Add, sp.Mul, sp.Pow))
                    or " + " in b_m
                    or " - " in b_m
                ):
                    b_m = f"({b_m})"
                exp = fac.exp
                exp_m = (
                    f"({exp.p}/{exp.q})"
                    if isinstance(exp, sp.Rational) and exp.q != 1
                    else f"({mathematica_code(exp)})"
                    if exp.is_negative
                    else mathematica_code(exp)
                )
                fac_ms.append(f"{b_m}^{exp_m}")
            else:
                f_m = to_mathematica(fac, grading_var=g_var)
                f_terms = _extract_ascending_terms(fac, g_var)
                if (
                    (f_terms is not None and len(f_terms) > 1)
                    or isinstance(fac, sp.Add)
                    or " + " in f_m
                    or " - " in f_m
                ):
                    f_m = f"({f_m})"
                fac_ms.append(f_m)
        den_m = fac_ms[0] if len(fac_ms) == 1 else f"({'*'.join(fac_ms)})"
        return f"{num_m}/{den_m}"

    t_m = mathematica_code(_apply_mathematica_replacements(g_var))
    parts: list[str] = []
    for deg, coeff in terms:
        if coeff == 0:
            continue
        c_sub = _apply_mathematica_replacements(coeff)
        c_m = mathematica_code(c_sub)

        if deg == 0:
            parts.append(c_m)
            continue

        if deg == 1:
            t_part = t_m
        elif isinstance(deg, sp.Rational) and deg.q != 1:
            t_part = f"{t_m}^({deg.p}/{deg.q})"
        else:
            t_part = f"{t_m}^{deg}"

        if coeff == 1:
            parts.append(t_part)
        elif coeff == -1:
            parts.append(f"-{t_part}")
        elif isinstance(coeff, sp.Add):
            parts.append(f"({c_m})*{t_part}")
        else:
            parts.append(f"{c_m}*{t_part}")

    if not parts:
        return "0"

    out = parts[0]
    for p in parts[1:]:
        if p.startswith("-"):
            out += f" - {p[1:]}"
        else:
            out += f" + {p}"
    return out


def _detect_palindromic_prefix(
    coeffs: list[int],
    order: int,
    allow_unterminated: bool = False,
) -> tuple[bool, int, int, list[int] | None]:
    """Check if a truncated coefficient array is a palindromic prefix.

    Checks if `coeffs` (up to `order`) is the prefix of a palindromic
    (or anti-palindromic) array of some degree D.
    If it is, returns `(True, D, sign, full_reconstructed_coeffs)`.

    Args:
        coeffs (list[int]): Truncated polynomial coefficients up to `order`.
        order (int): Maximum truncation degree.
        allow_unterminated (bool, optional): If `False`, requires `deg < order`
            so that at least one trailing zero confirms polynomial termination.
            Defaults to `False`.

    Returns:
        tuple[bool, int, int, list[int] | None]: Tuple
            `(is_palindromic, degree, sign, full_coeffs)`.
    """
    deg_stop = 2 * order if allow_unterminated else max(1, order)
    for deg in range(deg_stop):
        if any(coeffs[i] != 0 for i in range(deg + 1, order + 1)):
            continue

        pal_ok = True
        pal_checked = 0
        for i in range(order + 1):
            j = deg - i
            if i < j <= order:
                pal_checked += 1
                if coeffs[i] != coeffs[j]:
                    pal_ok = False
                    break

        if pal_ok and (pal_checked > 0 or deg == 0):
            full_coeffs = [0] * (deg + 1)
            for i in range(deg + 1):
                if i <= order:
                    full_coeffs[i] = coeffs[i]
                else:
                    full_coeffs[i] = coeffs[deg - i]

            return True, deg, 1, full_coeffs

        anti_ok = True
        anti_checked = 0
        for i in range(order + 1):
            j = deg - i
            if i < j <= order:
                anti_checked += 1
                if coeffs[i] != -coeffs[j]:
                    anti_ok = False
                    break
        if anti_ok and anti_checked > 0:
            full_coeffs = [0] * (deg + 1)
            for i in range(deg + 1):
                if i <= order:
                    full_coeffs[i] = coeffs[i]
                else:
                    full_coeffs[i] = -coeffs[deg - i]
            return True, deg, -1, full_coeffs

    return False, 0, 0, None


def _yield_a_vals(
    generators: list[tuple[int, int]], max_sum: int
) -> Generator[tuple[int, ...]]:
    """Yield candidate denominator exponent tuples ordered by total weight.

    Args:
        generators (list[tuple[int, int]]): Pairs `(degree, max_mult)` from
            the positive generators of the plethystic logarithm.
        max_sum (int): Maximum sum of denominator exponents.

    Yields:
        tuple[int, ...]: Candidate exponent tuple `(a_1, ..., a_k)`.
    """
    if not generators:
        yield ()
        return

    k = len(generators)

    def recurse(idx: int, remaining_sum: int) -> Generator[tuple[int, ...]]:
        """Recursively partition `remaining_sum` across generator bounds.

        Args:
            idx (int): Current generator index.
            remaining_sum (int): Remaining exponent sum to allocate.

        Yields:
            tuple[int, ...]: Partial exponent tuple for `generators[idx:]`.
        """
        if idx == k - 1:
            if remaining_sum <= generators[idx][1]:
                yield (remaining_sum,)
            return
        for a in range(min(remaining_sum, generators[idx][1]), -1, -1):
            for tail in recurse(idx + 1, remaining_sum - a):
                yield (a,) + tail

    for s in list(range(1, max_sum + 1)) + [0]:
        yield from recurse(0, s)


def _poly_mul_trunc(c1: list[int], c2: list[int], order: int) -> list[int]:
    """Multiply two dense univariate polynomials truncated at degree `order`.

    Args:
        c1 (list[int]): First polynomial coefficient list.
        c2 (list[int]): Second polynomial coefficient list.
        order (int): Maximum degree to retain.

    Returns:
        list[int]: Truncated product coefficient list of length `order + 1`.
    """
    res = [0] * (order + 1)
    for i in range(len(c1)):
        if c1[i] == 0:
            continue
        for j in range(len(c2)):
            if i + j > order:
                break
            res[i + j] += c1[i] * c2[j]
    return res


def _binomial_expansion(a: int, d: int, order: int) -> list[int]:
    """Compute the truncated expansion of (1 - t^d)^a up to degree `order`.

    Args:
        a (int): Non-negative integer exponent.
        d (int): Generator degree step.
        order (int): Maximum degree to retain.

    Returns:
        list[int]: Coefficient list of (1 - t^d)^a truncated at `order`.
    """
    res = [0] * (order + 1)
    for k in range(a + 1):
        deg = d * k
        if deg > order:
            break
        coeff = math.comb(a, k)
        if k % 2 == 1:
            coeff = -coeff
        res[deg] = coeff
    return res


def resum_hilbert_series(
    expr: Any,
    grading_var: str | sp.Symbol | None = None,
    order: int | float | None = None,
    max_denom_power: int = 50,
    strict: bool = False,
    *,
    warn: bool = True,
) -> SeriesResult | None:
    """Reconstruct the closed rational form of a truncated Hilbert series.

    Searches for a denominator prod_i (1 - t^{d_i})^{a_i} from the positive
    generators of the plethystic logarithm such that the resulting numerator is
    a palindromic (or anti-palindromic) polynomial in `grading_var`.

    Args:
        expr (SeriesResult | sp.Expr): Truncated polynomial in `grading_var`.
        grading_var (str | sp.Symbol | None, optional): Grading variable symbol
            or name. Defaults to `t`.
        order (int | float | None, optional): Maximum truncation order of
            `expr`. If `None`, inferred from `expr.order` or polynomial
            degree.
        max_denom_power (int, optional): Upper bound on sum_i a_i in trial
            denominators. Defaults to `50`.
        strict (bool, optional): If `True`, require at least two trailing zero
            numerator coefficients above `deg(P)` (with `order_limit >= 2` on
            truncated inputs) to verify termination, returning `None` otherwise.
            Defaults to `False`.
        warn (bool, optional): If `True`, emit an `MqtoolsWarning` when
            returning or rejecting an unverified low-order reconstruction.
            Defaults to `True`.

    Returns:
        SeriesResult | None: Closed rational function wrapped in
        `SeriesResult`, or `None` if no verified palindromic rational
        reconstruction is found.
    """
    from ...utils import _emit_user_warning
    from .plethystics import pl

    was_truncated = (
        isinstance(expr, (list, tuple))
        or (order is not None)
        or (isinstance(expr, SeriesResult) and expr.order is not None)
    )
    if isinstance(expr, (list, tuple)):
        expr = SeriesResult(expr, grading_var=grading_var, order=order)
    is_sr = isinstance(expr, SeriesResult)
    g_var = _resolve_grading_var(expr, grading_var)
    if order is None and is_sr and expr.order is not None:
        order = expr.order

    base_expr = expr.expr if is_sr else sp.sympify(expr)
    if _extract_ascending_terms(base_expr, g_var) is None:
        eff_ord = order if order is not None else 10
        raw_expr = _taylor_expand_rational(base_expr, g_var, order=eff_ord)
    else:
        raw_expr = sp.expand(base_expr)
    terms = _extract_ascending_terms(raw_expr, g_var)
    has_half_int = terms is not None and any(
        isinstance(d, sp.Rational) and d.q == 2 for d, _ in terms
    )

    if has_half_int:
        u_var = sp.Symbol("_u_resum", positive=True)
        u_expr = sp.expand(raw_expr.subs(g_var, u_var**2))
        u_order = (
            int(2 * order)
            if order is not None
            else int(sp.degree(u_expr, gen=u_var))
        )
        u_res = resum_hilbert_series(
            u_expr,
            grading_var=u_var,
            order=u_order,
            max_denom_power=max_denom_power,
            strict=strict,
            warn=warn,
        )
        if u_res is None:
            return None
        restored = u_res.expr.subs(u_var, g_var ** sp.Rational(1, 2))
        if is_sr:
            return expr._clone(restored, grading_var=g_var)
        return SeriesResult(restored, grading_var=g_var, order=order)

    order = int(sp.degree(raw_expr, gen=g_var)) if order is None else int(order)

    coeffs = [
        raw_expr.subs(g_var, 0) if i == 0 else raw_expr.coeff(g_var, i)
        for i in range(order + 1)
    ]
    min_degree = 0
    while min_degree <= order and coeffs[min_degree] == 0:
        min_degree += 1

    if min_degree > order:
        return (
            expr._clone(sp.Integer(0), grading_var=g_var)
            if is_sr
            else SeriesResult(sp.Integer(0), grading_var=g_var)
        )

    leading_coeff = coeffs[min_degree]
    factor = leading_coeff * (g_var**min_degree)

    poly_norm = sp.expand(raw_expr / factor)

    order_limit = order - min_degree
    if any(s != g_var for s in poly_norm.free_symbols):
        return None

    pl_res = pl(poly_norm, [g_var], order=order_limit)
    pl_expr = sp.expand(
        pl_res.expr if isinstance(pl_res, SeriesResult) else pl_res
    )

    generators = []
    for i in range(1, order_limit + 1):
        c = pl_expr.coeff(g_var, i)
        if c.is_number and c > 0:
            generators.append((i, int(c)))

    poly_norm_coeffs = [
        int(poly_norm.subs(g_var, 0) if i == 0 else poly_norm.coeff(g_var, i))
        for i in range(order_limit + 1)
    ]

    for allow_unterminated in (False, True):
        for a_vals in _yield_a_vals(generators, max_denom_power):
            denom_coeffs = [1] + [0] * order_limit
            for (d, _c), a in zip(generators, a_vals, strict=False):
                if a > 0:
                    gen_coeffs = _binomial_expansion(a, d, order_limit)
                    denom_coeffs = _poly_mul_trunc(
                        denom_coeffs, gen_coeffs, order_limit
                    )

            num_coeffs = _poly_mul_trunc(
                poly_norm_coeffs, denom_coeffs, order_limit
            )

            pal, _deg, _sign, full_coeffs = _detect_palindromic_prefix(
                num_coeffs,
                order_limit,
                allow_unterminated=allow_unterminated,
            )

            if pal:
                trailing_zeros = order_limit - _deg
                unverified = allow_unterminated or (
                    trailing_zeros < 2
                    and (was_truncated or _deg > 0 or bool(generators))
                )
                if unverified:
                    _emit_user_warning(
                        "Rational Hilbert series reconstruction is unverified "
                        f"(order_limit={order_limit}, numerator degree={_deg}, "
                        "fewer than 2 trailing zero coefficients verify "
                        "termination); increase truncation order to confirm.",
                        warn=warn,
                        stacklevel=2,
                    )
                    if strict:
                        return None
                full_num = sum(
                    c * (g_var**i) for i, c in enumerate(full_coeffs)
                )
                denom = sp.Integer(1)
                for (d, _c), a in zip(generators, a_vals, strict=False):
                    if a > 0:
                        denom *= (1 - g_var**d) ** a
                rational_expr = factor * (full_num / denom)
                if is_sr:
                    return expr._clone(rational_expr, grading_var=g_var)
                return SeriesResult(
                    rational_expr, grading_var=g_var, order=order
                )

    return None


def _integer_smith_normal_form(
    mat_rows: list[list[int]],
) -> tuple[list[int], list[list[int]]]:
    """Compute diagonal `D` and unimodular `W in GL_m(Z)` with `U M W = D`.

    Args:
        mat_rows (list[list[int]]): Integer `k x m` constraint exponent matrix.

    Returns:
        tuple[list[int], list[list[int]]]: Pair `(diag_d, w_mat)` where
        `diag_d = [d_0, ..., d_{r-1}]` contains the positive diagonal invariant
        factors and `w_mat` (`m x m`, `det(w_mat) = +-1`) maps new torus
        coordinates `tilde_x` to original coordinates via
        `x_j = prod_a tilde_x_a^(w_mat[j][a])`.
    """
    if not mat_rows or not mat_rows[0]:
        return [], []
    k_rows = len(mat_rows)
    m_cols = len(mat_rows[0])
    a_mat = [[int(v) for v in row] for row in mat_rows]
    w_mat = [[1 if i == j else 0 for j in range(m_cols)] for i in range(m_cols)]

    def _swap_rows(r1: int, r2: int) -> None:
        """Swap rows `r1` and `r2` in `a_mat` in place.

        Args:
            r1 (int): First row index.
            r2 (int): Second row index.
        """
        if r1 != r2:
            a_mat[r1], a_mat[r2] = a_mat[r2], a_mat[r1]

    def _swap_cols(c1: int, c2: int) -> None:
        """Swap columns `c1` and `c2` in `a_mat` and `w_mat` in place.

        Args:
            c1 (int): First column index.
            c2 (int): Second column index.
        """
        if c1 != c2:
            for r_i in range(k_rows):
                a_mat[r_i][c1], a_mat[r_i][c2] = a_mat[r_i][c2], a_mat[r_i][c1]
            for r_i in range(m_cols):
                w_mat[r_i][c1], w_mat[r_i][c2] = w_mat[r_i][c2], w_mat[r_i][c1]

    def _add_row(dst: int, src: int, mul: int) -> None:
        """Add `mul` times row `src` onto row `dst` in `a_mat`.

        Args:
            dst (int): Destination row index.
            src (int): Source row index.
            mul (int): Integer multiple to add.
        """
        if mul != 0:
            for c_i in range(m_cols):
                a_mat[dst][c_i] += mul * a_mat[src][c_i]

    def _add_col(dst: int, src: int, mul: int) -> None:
        """Add `mul` times column `src` to column `dst` in `a_mat` and `w_mat`.

        Args:
            dst (int): Destination column index.
            src (int): Source column index.
            mul (int): Integer multiple to add.
        """
        if mul != 0:
            for r_i in range(k_rows):
                a_mat[r_i][dst] += mul * a_mat[r_i][src]
            for r_i in range(m_cols):
                w_mat[r_i][dst] += mul * w_mat[r_i][src]

    s = 0
    while s < k_rows and s < m_cols:
        best_pos: tuple[int, int] | None = None
        best_abs = 0
        for r_i in range(s, k_rows):
            for c_i in range(s, m_cols):
                v_abs = abs(a_mat[r_i][c_i])
                if v_abs > 0 and (best_pos is None or v_abs < best_abs):
                    best_abs = v_abs
                    best_pos = (r_i, c_i)
        if best_pos is None:
            break
        _swap_rows(s, best_pos[0])
        _swap_cols(s, best_pos[1])

        while True:
            changed = False
            for c_i in range(s + 1, m_cols):
                while a_mat[s][c_i] != 0:
                    q = a_mat[s][c_i] // a_mat[s][s]
                    _add_col(c_i, s, -q)
                    if a_mat[s][c_i] != 0:
                        _swap_cols(s, c_i)
                    changed = True
            for r_i in range(s + 1, k_rows):
                while a_mat[r_i][s] != 0:
                    q = a_mat[r_i][s] // a_mat[s][s]
                    _add_row(r_i, s, -q)
                    if a_mat[r_i][s] != 0:
                        _swap_rows(s, r_i)
                    changed = True
            if changed:
                continue
            bad_sub: tuple[int, int] | None = None
            piv = a_mat[s][s]
            for r_i in range(s + 1, k_rows):
                for c_i in range(s + 1, m_cols):
                    if a_mat[r_i][c_i] % piv != 0:
                        bad_sub = (r_i, c_i)
                        break
                if bad_sub is not None:
                    break
            if bad_sub is not None:
                _add_row(s, bad_sub[0], 1)
                continue
            break

        if a_mat[s][s] < 0:
            for c_i in range(m_cols):
                a_mat[s][c_i] = -a_mat[s][c_i]
        s += 1

    diag_d = [a_mat[i][i] for i in range(s) if a_mat[i][i] > 0]
    return diag_d, w_mat


def _unpack_effective_free_quotient(
    norm_q: Any,
    n_hypers: int,
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Expand a normalized quotient into reduced `(orders, charges)` arrays.

    Divides out any factor-wise non-faithfulness `gcd(k_j, q_{0,j}, ...)` and
    drops factors whose effective order becomes `1`.

    Args:
        norm_q (Any): Output of `_normalize_free_sector_quotient`.
        n_hypers (int): Positive hypermultiplet count `H >= 1`.

    Returns:
        tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]: Reduced factor
        orders `(k_1, ..., k_r)` and `H x r` charge matrix.
    """
    if norm_q is None:
        return (), ()
    if isinstance(norm_q, int):
        raw_orders = (norm_q,)
        raw_charges = tuple((1,) for _ in range(n_hypers))
    elif isinstance(norm_q, tuple):
        raw_orders = norm_q
        r_len = len(raw_orders)
        raw_charges = tuple((1,) * r_len for _ in range(n_hypers))
    else:
        raw_orders = norm_q["orders"]
        raw_charges = norm_q["charges"]

    eff_orders: list[int] = []
    eff_cols: list[tuple[int, ...]] = []
    for j_idx, k_j in enumerate(raw_orders):
        g_col = k_j
        for a_idx in range(n_hypers):
            g_col = math.gcd(g_col, raw_charges[a_idx][j_idx])
        k_red = k_j // g_col
        if k_red >= 2:
            eff_orders.append(k_red)
            eff_cols.append(
                tuple(
                    (raw_charges[a_idx][j_idx] // g_col) % k_red
                    for a_idx in range(n_hypers)
                )
            )
    if not eff_orders:
        return (), ()
    eff_charges = tuple(
        tuple(eff_cols[c_idx][a_idx] for c_idx in range(len(eff_orders)))
        for a_idx in range(n_hypers)
    )
    return tuple(eff_orders), eff_charges


def _build_group_shift_tables(
    orders: tuple[int, ...],
) -> tuple[int, list[list[int]], Any]:
    """Construct mixed-radix coordinate decode/encode helpers for `Z_{k_1}...`.

    Args:
        orders (tuple[int, ...]): Positive factor orders `(k_1, ..., k_r)`.

    Returns:
        tuple[int, list[list[int]], Callable]: Group order `K`, list of decoded
        element coordinate vectors `g_coords`, and `make_shift(charge_vec)`
        returning the flat permutation `tuple[int, ...]` for `+charge_vec`.
    """
    r_len = len(orders)
    k_tot = math.prod(orders)
    strides = [1] * r_len
    for j_idx in range(r_len - 2, -1, -1):
        strides[j_idx] = strides[j_idx + 1] * orders[j_idx + 1]

    g_coords: list[list[int]] = []
    for flat_g in range(k_tot):
        rem = flat_g
        coords = [0] * r_len
        for j_idx in range(r_len):
            coords[j_idx] = rem // strides[j_idx]
            rem %= strides[j_idx]
        g_coords.append(coords)

    cache: dict[tuple[int, ...], tuple[int, ...]] = {}

    def _make_shift(c_vec: tuple[int, ...]) -> tuple[int, ...]:
        """Return flat index shift map `g -> g + c_vec (mod orders)`.

        Args:
            c_vec (tuple[int, ...]): Charge vector of length `len(orders)`.

        Returns:
            tuple[int, ...]: Permutation table of length `k_tot`.
        """
        if c_vec in cache:
            return cache[c_vec]
        tbl = tuple(
            sum(
                ((gc[j_idx] + c_vec[j_idx]) % orders[j_idx]) * strides[j_idx]
                for j_idx in range(r_len)
            )
            for gc in g_coords
        )
        cache[c_vec] = tbl
        return tbl

    return k_tot, g_coords, _make_shift


def free_hypers_hilbert_series(
    n_hypers: int,
    *,
    order: int | float | None = 10,
    quotient: Any = None,
    double_charge: bool = False,
    refined: bool = False,
    grading_var: Any = "t",
    branch: str | None = None,
) -> SeriesResult:
    """Evaluate the Hilbert series of `H` free hypermultiplets or `C^{2H}/G`.

    Computes the graded Hilbert series of `H = n_hypers` decoupled 3d `N=4`
    hypermultiplets (or their invariant ring under an abelian symplectic action
    `G = Z_{k_1} x ... x Z_{k_r}` specified by `quotient`) using exact
    zero-float integer group-ring dynamic programming.

    Args:
        n_hypers (int): Non-negative number of hypermultiplets `H >= 0`.
        order (int | float | None, optional): Maximum conformal dimension
            truncation `Delta <= order` (`t`-degree `<= order` when
            `double_charge=False`, or `t`-degree `<= 2 * order` when
            `double_charge=True`), or `None` to return the exact rational
            closed form. Defaults to `10`.
        quotient (Any, optional): Optional finite abelian symplectic quotient
            (`None`, integer `k >= 1`, sequence `(k_1, ..., k_r)`, or mapping
            `{"orders": ..., "charges": ...}`). Defaults to `None`.
        double_charge (bool, optional): If `False`, each half-hypermultiplet
            has `t`-degree `1/2`; if `True`, each half-hypermultiplet has
            `t`-degree `1`. Defaults to `False`.
        refined (bool, optional): If `True`, retains `U(1)^H` flavor fugacities
            `yf0, ..., yf{H-1}` (`(+1, -1)` on each hypermultiplet pair).
            Defaults to `False`.
        grading_var (Any, optional): Grading variable symbol or name. Defaults
            to `"t"`.
        branch (str | None, optional): Optional moduli-branch metadata tag
            (`"higgs"`, `"coulomb"`, or `None`). Defaults to `None`.

    Returns:
        SeriesResult: Truncated polynomial or exact rational `SeriesResult`.

    Raises:
        TypeError: If `n_hypers`, `order`, or `quotient` has an invalid type.
        ValueError: If `n_hypers < 0`, `order < 0`, or `quotient` is invalid.
    """
    h_cnt = _require_int_not_bool(n_hypers, "n_hypers")
    if h_cnt < 0:
        raise ValueError(f"n_hypers must be non-negative, got {n_hypers}.")
    eff_order: int | float | None = (
        None if order is None else _validate_hs_order(order)
    )
    norm_q = _normalize_free_sector_quotient(quotient, n_hypers=h_cnt)
    dc_bool = bool(double_charge)
    ref_bool = bool(refined)

    if isinstance(grading_var, sp.Symbol):
        t_sym = grading_var
    elif grading_var is None:
        t_sym = sp.Symbol("t", positive=True)
    elif isinstance(grading_var, str) and grading_var.strip():
        t_sym = sp.Symbol(grading_var.strip(), positive=True)
    else:
        raise TypeError(
            "grading_var must be a SymPy Symbol or non-empty string, "
            f"got {grading_var!r}."
        )

    sr_order: int | float | None
    if eff_order is None:
        sr_order = None
    elif dc_bool:
        sr_order = (
            int(round(2 * eff_order))
            if abs(2 * eff_order - round(2 * eff_order)) < 1e-12
            else 2 * eff_order
        )
    else:
        sr_order = eff_order

    if h_cnt == 0:
        return SeriesResult(
            sp.Integer(1),
            grading_var=t_sym,
            order=sr_order,
            branch=branch,
            double_charge=dc_bool,
        )

    orders, charges = _unpack_effective_free_quotient(norm_q, h_cnt)
    yf_syms = (
        tuple(sp.Symbol(f"yf{a_i}", positive=True) for a_i in range(h_cnt))
        if ref_bool
        else ()
    )

    def _deg_from_step(step_s: int) -> int | sp.Rational:
        """Convert half-hyper step count `step_s` into `t`-degree.

        Args:
            step_s (int): Total degree in `tau`.

        Returns:
            int | sp.Rational: Exponent of `t_sym`.
        """
        if dc_bool:
            return step_s
        if step_s % 2 == 0:
            return step_s // 2
        return sp.Rational(step_s, 2)

    if eff_order is not None:
        order_2x = int(math.floor(2.0 * float(eff_order) + 1e-12))
        if not ref_bool:
            if not orders:
                coeffs_2x = [
                    math.comb(2 * h_cnt + s_i - 1, s_i)
                    for s_i in range(order_2x + 1)
                ]
            else:
                k_tot, _, make_shift = _build_group_shift_tables(orders)
                dp_int = [[0] * k_tot for _ in range(order_2x + 1)]
                dp_int[0][0] = 1
                for a_i in range(h_cnt):
                    q_pos = charges[a_i]
                    q_neg = tuple(
                        (-q_pos[j_i]) % orders[j_i]
                        for j_i in range(len(orders))
                    )
                    for q_half in (q_pos, q_neg):
                        sh_tbl = make_shift(q_half)
                        for s_i in range(1, order_2x + 1):
                            prev_row = dp_int[s_i - 1]
                            curr_row = dp_int[s_i]
                            for g_i in range(k_tot):
                                val = prev_row[g_i]
                                if val:
                                    curr_row[sh_tbl[g_i]] += val
                coeffs_2x = [dp_int[s_i][0] for s_i in range(order_2x + 1)]

            asc_terms: list[tuple[int | sp.Rational, sp.Expr]] = []
            expr_terms: list[sp.Expr] = []
            for s_i, c_int in enumerate(coeffs_2x):
                if c_int == 0:
                    continue
                deg_t = _deg_from_step(s_i)
                c_sp = sp.Integer(c_int)
                asc_terms.append((deg_t, c_sp))
                expr_terms.append(
                    c_sp if deg_t == 0 else c_sp * (t_sym**deg_t)
                )
            built = sp.Add(*expr_terms) if expr_terms else sp.Integer(0)
            out_sr = SeriesResult(
                built,
                grading_var=t_sym,
                fugacities=(),
                order=sr_order,
                branch=branch,
                double_charge=dc_bool,
            )
            out_sr._asc_terms_cache = asc_terms or [(0, sp.Integer(0))]
            return out_sr

        # Truncated refined group-ring DP over Laurent exponent tuples
        k_tot_r = math.prod(orders) if orders else 1
        make_shift_r = (
            _build_group_shift_tables(orders)[2]
            if orders
            else (lambda _c: (0,))
        )
        dp_ref: list[list[dict[tuple[int, ...], int]]] = [
            [{} for _ in range(k_tot_r)] for _ in range(order_2x + 1)
        ]
        dp_ref[0][0][(0,) * h_cnt] = 1
        for a_i in range(h_cnt):
            if orders:
                q_pos_r = charges[a_i]
                q_neg_r = tuple(
                    (-q_pos_r[j_i]) % orders[j_i]
                    for j_i in range(len(orders))
                )
            else:
                q_pos_r = ()
                q_neg_r = ()
            for sign_y, q_half_r in ((1, q_pos_r), (-1, q_neg_r)):
                sh_r = make_shift_r(q_half_r)
                for s_i in range(1, order_2x + 1):
                    prev_g = dp_ref[s_i - 1]
                    curr_g = dp_ref[s_i]
                    for g_i in range(k_tot_r):
                        src_map = prev_g[g_i]
                        if not src_map:
                            continue
                        dst_map = curr_g[sh_r[g_i]]
                        for exps, cnt in src_map.items():
                            nxt = (
                                *exps[:a_i],
                                exps[a_i] + sign_y,
                                *exps[a_i + 1 :],
                            )
                            dst_map[nxt] = dst_map.get(nxt, 0) + cnt

        asc_ref: list[tuple[int | sp.Rational, sp.Expr]] = []
        ref_terms: list[sp.Expr] = []
        for s_i in range(order_2x + 1):
            inv_map = dp_ref[s_i][0]
            if not inv_map:
                continue
            deg_t = _deg_from_step(s_i)
            char_terms: list[sp.Expr] = []
            for exps, cnt in sorted(inv_map.items()):
                mon_factors: list[sp.Expr] = (
                    [sp.Integer(cnt)] if cnt != 1 else []
                )
                for a_i, e_val in enumerate(exps):
                    if e_val != 0:
                        mon_factors.append(yf_syms[a_i] ** e_val)
                char_terms.append(
                    sp.Mul(*mon_factors) if mon_factors else sp.Integer(1)
                )
            c_poly = sp.Add(*char_terms)
            asc_ref.append((deg_t, c_poly))
            ref_terms.append(c_poly if deg_t == 0 else c_poly * (t_sym**deg_t))

        built_ref = sp.Add(*ref_terms) if ref_terms else sp.Integer(0)
        out_ref = SeriesResult(
            built_ref,
            grading_var=t_sym,
            fugacities=yf_syms,
            order=sr_order,
            branch=branch,
            double_charge=dc_bool,
        )
        out_ref._asc_terms_cache = asc_ref or [(0, sp.Integer(0))]
        return out_ref

    # Exact rational closed form (`order=None`)
    tau_expr: sp.Expr = t_sym if dc_bool else t_sym ** sp.Rational(1, 2)
    if not orders:
        if not ref_bool:
            closed_triv = (sp.Integer(1) - tau_expr) ** (-2 * h_cnt)
            return SeriesResult(
                closed_triv,
                grading_var=t_sym,
                fugacities=(),
                order=None,
                branch=branch,
                double_charge=dc_bool,
            )
        den_triv = sp.Mul(
            *(
                (sp.Integer(1) - y_s * tau_expr)
                * (sp.Integer(1) - tau_expr / y_s)
                for y_s in yf_syms
            )
        )
        return SeriesResult(
            sp.Integer(1) / den_triv,
            grading_var=t_sym,
            fugacities=yf_syms,
            order=None,
            branch=branch,
            double_charge=dc_bool,
        )

    # Exact root-of-unity-free bounded group-ring numerator over common
    # rational denominator prod_a (1 - (y_a tau)^{D_a})(1 - (tau/y_a)^{D_a}).
    lcm_ord = 1
    for k_j in orders:
        lcm_ord = math.lcm(lcm_ord, k_j)
    d_per_hyper: list[int] = []
    for a_i in range(h_cnt):
        g_div = lcm_ord
        for j_i, k_j in enumerate(orders):
            g_div = math.gcd(
                g_div, (charges[a_i][j_i] * (lcm_ord // k_j)) % lcm_ord
            )
        d_per_hyper.append(lcm_ord // g_div)

    k_tot_c, g_coords_c, _ = _build_group_shift_tables(orders)
    strides_c = [1] * len(orders)
    for j_i in range(len(orders) - 2, -1, -1):
        strides_c[j_i] = strides_c[j_i + 1] * orders[j_i + 1]

    if not ref_bool:
        poly_dp: list[dict[int, int]] = [{} for _ in range(k_tot_c)]
        poly_dp[0][0] = 1
        for a_i in range(h_cnt):
            d_a = d_per_hyper[a_i]
            if d_a == 1:
                continue
            q_pos_c = charges[a_i]
            q_neg_c = tuple(
                (-q_pos_c[j_i]) % orders[j_i] for j_i in range(len(orders))
            )
            for q_half_c in (q_pos_c, q_neg_c):
                c_shifts = [
                    tuple(
                        sum(
                            (
                                (gc[j_i] + c_step * q_half_c[j_i])
                                % orders[j_i]
                            )
                            * strides_c[j_i]
                            for j_i in range(len(orders))
                        )
                        for gc in g_coords_c
                    )
                    for c_step in range(d_a)
                ]
                nxt_dp: list[dict[int, int]] = [{} for _ in range(k_tot_c)]
                for g_i in range(k_tot_c):
                    if not poly_dp[g_i]:
                        continue
                    for c_step in range(d_a):
                        dst_bucket = nxt_dp[c_shifts[c_step][g_i]]
                        for deg_s, val in poly_dp[g_i].items():
                            d_new = deg_s + c_step
                            dst_bucket[d_new] = dst_bucket.get(d_new, 0) + val
                poly_dp = nxt_dp

        tau_dum = sp.Symbol("_tau_free", positive=True)
        num_poly = sp.Add(
            *(
                sp.Integer(val) * (tau_dum**deg_s)
                for deg_s, val in sorted(poly_dp[0].items())
                if val != 0
            )
        )
        # Cancel common polynomial factors factor-by-factor while keeping
        # surviving Euler factors `(1 - tau^{D_a})` unexpanded.
        euler_counts: dict[int, int] = {}
        for d_a in d_per_hyper:
            euler_counts[d_a] = euler_counts.get(d_a, 0) + 2
        rem_num = sp.Poly(num_poly, tau_dum, domain="ZZ")
        kept_euler: dict[int, int] = {}
        extra_den_polys: list[sp.Expr] = []
        for d_a, mult_e in sorted(euler_counts.items()):
            fac_poly = sp.Poly(1 - tau_dum**d_a, tau_dum, domain="ZZ")
            for _ in range(mult_e):
                g_poly = sp.gcd(rem_num, fac_poly)
                if g_poly.degree() <= 0:
                    kept_euler[d_a] = kept_euler.get(d_a, 0) + 1
                else:
                    rem_num = rem_num.quo(g_poly)
                    q_den = fac_poly.quo(g_poly)
                    if q_den.degree() > 0:
                        q_expr = q_den.as_expr()
                        if int(q_expr.subs(tau_dum, 0)) < 0:
                            q_expr = -q_expr
                            rem_num = -rem_num
                        extra_den_polys.append(q_expr)

        num_expr_tau = rem_num.as_expr()
        if int(num_expr_tau.subs(tau_dum, 0)) < 0:
            num_expr_tau = -num_expr_tau
            if extra_den_polys:
                extra_den_polys[0] = -extra_den_polys[0]
        den_factors_out: list[sp.Expr] = [
            (sp.Integer(1) - (tau_expr**d_a)) ** p_e
            for d_a, p_e in sorted(kept_euler.items())
        ]
        for q_ex in extra_den_polys:
            den_factors_out.append(q_ex.subs(tau_dum, tau_expr))
        den_closed = (
            sp.Mul(*den_factors_out) if den_factors_out else sp.Integer(1)
        )
        num_closed = num_expr_tau.subs(tau_dum, tau_expr)
        return SeriesResult(
            num_closed / den_closed,
            grading_var=t_sym,
            fugacities=(),
            order=None,
            branch=branch,
            double_charge=dc_bool,
        )

    # Exact rational closed form (`order=None, refined=True`)
    ref_dp_c: list[dict[tuple[int, tuple[int, ...]], int]] = [
        {} for _ in range(k_tot_c)
    ]
    ref_dp_c[0][(0, (0,) * h_cnt)] = 1
    for a_i in range(h_cnt):
        d_a = d_per_hyper[a_i]
        if d_a == 1:
            continue
        q_pos_c = charges[a_i]
        q_neg_c = tuple(
            (-q_pos_c[j_i]) % orders[j_i] for j_i in range(len(orders))
        )
        for sign_y, q_half_c in ((1, q_pos_c), (-1, q_neg_c)):
            c_shifts = [
                tuple(
                    sum(
                        ((gc[j_i] + c_step * q_half_c[j_i]) % orders[j_i])
                        * strides_c[j_i]
                        for j_i in range(len(orders))
                    )
                    for gc in g_coords_c
                )
                for c_step in range(d_a)
            ]
            nxt_ref_c: list[dict[tuple[int, tuple[int, ...]], int]] = [
                {} for _ in range(k_tot_c)
            ]
            for g_i in range(k_tot_c):
                if not ref_dp_c[g_i]:
                    continue
                for c_step in range(d_a):
                    dst_b = nxt_ref_c[c_shifts[c_step][g_i]]
                    for (deg_s, exps), val in ref_dp_c[g_i].items():
                        nxt_e = (
                            *exps[:a_i],
                            exps[a_i] + sign_y * c_step,
                            *exps[a_i + 1 :],
                        )
                        key_ce = (deg_s + c_step, nxt_e)
                        dst_b[key_ce] = dst_b.get(key_ce, 0) + val
            ref_dp_c = nxt_ref_c

    num_ref_terms: list[sp.Expr] = []
    for (deg_s, exps), val in sorted(ref_dp_c[0].items()):
        if val == 0:
            continue
        deg_t = _deg_from_step(deg_s)
        m_facs: list[sp.Expr] = [sp.Integer(val)] if val != 1 else []
        for a_i, e_val in enumerate(exps):
            if e_val != 0:
                m_facs.append(yf_syms[a_i] ** e_val)
        if deg_t != 0:
            m_facs.append(t_sym**deg_t)
        num_ref_terms.append(sp.Mul(*m_facs) if m_facs else sp.Integer(1))

    num_ref_closed = (
        sp.Add(*num_ref_terms) if num_ref_terms else sp.Integer(0)
    )
    den_ref_facs: list[sp.Expr] = []
    for a_i, y_s in enumerate(yf_syms):
        d_a = d_per_hyper[a_i]
        t_da = t_sym**d_a if dc_bool else t_sym ** _deg_from_step(d_a)
        den_ref_facs.append(sp.Integer(1) - (y_s**d_a) * t_da)
        den_ref_facs.append(sp.Integer(1) - t_da / (y_s**d_a))
    den_ref_closed = sp.Mul(*den_ref_facs) if den_ref_facs else sp.Integer(1)
    return SeriesResult(
        num_ref_closed / den_ref_closed,
        grading_var=t_sym,
        fugacities=yf_syms,
        order=None,
        branch=branch,
        double_charge=dc_bool,
    )
