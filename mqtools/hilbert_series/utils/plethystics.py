"""Plethystic operations for graded polynomial series and character rings.

Implements fermionic and bosonic plethystic exponentials (PE) and logarithms
(PL) order-by-order for multi-graded moduli space Hilbert series.
"""

import math
import operator
import re
from collections import defaultdict
from collections.abc import Sequence
from functools import singledispatch
from typing import Any, Literal, overload

import psutil
import sympy as sp
from sympy.functions.combinatorial.numbers import mobius

from mqtools.hilbert_series.result import (
    SeriesResult,
    _extract_ascending_terms,
    _resolve_grading_var,
    _resolve_symbol_list,
    _taylor_expand_rational,
)


def _prepare_list_fugacities(hs_list: list, fugacities: Any) -> list[sp.Symbol]:
    """Resolve string or Symbol fugacities against a coefficient list.

    Args:
        hs_list (list): Graded coefficients c_n(z) of the series.
        fugacities (Any): Fugacity symbol, string name, or sequence of symbols.

    Returns:
        list[sp.Symbol]: Resolved SymPy fugacity symbols.
    """
    if not fugacities:
        return []
    dummy = sp.Add(
        *[
            x.expr if isinstance(x, SeriesResult) else sp.sympify(x)
            for x in hs_list
            if x != 0
        ]
    )
    return _resolve_symbol_list(dummy, fugacities)


def _prepare_symbolic_plethystic_inputs(
    expr: sp.Expr | SeriesResult,
    variables: Any,
    order: int | float | None,
    fugacities: Any,
    degree: int | float | None = None,
    auto_degree_1: bool = False,
) -> tuple[sp.Expr, sp.Symbol, int | float, list[sp.Symbol]]:
    """Resolve expression, grading variable, order, and fugacity list.

    Args:
        expr (sp.Expr | SeriesResult): Symbolic series or wrapper object.
        variables (Any): Grading variable `t` or sequence starting with `t`.
        order (int | float | None): Truncation degree in `t`.
        fugacities (Any): Fugacity symbols `z` transformed under Adams
            operations `z_i |-> z_i^k`.
        degree (int | float | None, optional): Optional power of `t` to
            multiply `expr` by prior to evaluation. Defaults to `None`.
        auto_degree_1 (bool, optional): If `True` and `degree` is `None`,
            automatically multiplies a non-zero `t`-independent character
            carrying fugacities by `t^1`. Defaults to `False`.

    Returns:
        tuple[sp.Expr, sp.Symbol, int | float, list[sp.Symbol]]: Resolved tuple
            `(raw_expr, main_var, eff_order, fugacs)`.

    Raises:
        ValueError: If `expr` is a rational function with a pole at `t = 0`.
    """
    raw_expr = expr.expr if isinstance(expr, SeriesResult) else expr
    if order is None:
        eff_order: int | float = (
            expr.order
            if isinstance(expr, SeriesResult) and expr.order is not None
            else 10
        )
    else:
        eff_order = order

    if variables is None:
        main_var = _resolve_grading_var(expr, None)
    elif isinstance(variables, (list, tuple)):
        main_var = _resolve_grading_var(expr, variables[0])
    else:
        main_var = _resolve_grading_var(expr, variables)

    if fugacities is not None:
        if (
            isinstance(expr, SeriesResult)
            and isinstance(fugacities, (list, tuple))
            and tuple(fugacities) == expr.fugacities
        ):
            fugacs = list(expr.fugacities)
        else:
            fugacs = _resolve_symbol_list(expr, fugacities, main_var)
    elif isinstance(expr, SeriesResult) and expr.fugacities:
        fugacs = list(expr.fugacities)
    else:
        fugacs = list(raw_expr.free_symbols - {main_var})

    shifted = False
    if degree is not None:
        exp_rat = sp.nsimplify(degree, rational=True)
        raw_expr = sp.expand(raw_expr * (main_var**exp_rat))
        shifted = True
    elif (
        auto_degree_1
        and raw_expr != 0
        and not raw_expr.has(main_var)
        and bool(fugacs)
    ):
        raw_expr = sp.expand(raw_expr * main_var)
        shifted = True

    asc_target: sp.Expr | SeriesResult = (
        expr if (isinstance(expr, SeriesResult) and not shifted) else raw_expr
    )
    has_non_half_fractional = any(
        p.base == main_var and p.exp.is_Rational and (2 * p.exp).q != 1
        for p in raw_expr.atoms(sp.Pow)
    )
    out_expr: sp.Expr | SeriesResult = raw_expr
    if (
        not has_non_half_fractional
        and _extract_ascending_terms(asc_target, main_var) is None
    ):
        num_c, den_c = sp.fraction(sp.cancel(raw_expr))
        if num_c != 0 and den_c.subs(main_var, 0) == 0:
            raise ValueError(
                "Plethystic operations do not support negative grading "
                "exponents or poles at t = 0."
            )
        out_expr = _taylor_expand_rational(raw_expr, main_var, order=eff_order)
    elif not has_non_half_fractional and isinstance(asc_target, SeriesResult):
        out_expr = asc_target

    return out_expr, main_var, eff_order, fugacs


def _build_plethystic_series_result(
    coeff_list: list[Any],
    main_var: sp.Symbol,
    fugacs: list[sp.Symbol],
    eff_order: int | float,
    already_expanded: bool = False,
    parent_sr: SeriesResult | None = None,
    grid_lcm: int = 2,
) -> SeriesResult:
    """Assemble a `SeriesResult` from a `u`-graded coefficient list.

    Args:
        coeff_list (list[Any]): `u`-graded coefficient list
            (`u = t^(1 / grid_lcm)`).
        main_var (sp.Symbol): Grading variable `t`.
        fugacs (list[sp.Symbol]): Resolved non-grading fugacity symbols.
        eff_order (int | float): Truncation degree in `main_var`.
        already_expanded (bool, optional): Whether coefficients in `coeff_list`
            are already expanded `sp.Expr` instances. Defaults to `False`.
        parent_sr (SeriesResult | None, optional): Source `SeriesResult` whose
            metadata should be cloned. Defaults to `None`.
        grid_lcm (int, optional): Fractional exponent denominator grid.
            Defaults to `2`.

    Returns:
        SeriesResult: Assembled series with pre-populated `_asc_terms_cache`.
    """
    asc_terms: list[tuple[int | sp.Rational, sp.Expr]] = []
    res_terms: list[sp.Expr] = []
    for n, c in enumerate(coeff_list):
        if c == 0:
            continue
        c_exp = sp.sympify(c) if already_expanded else sp.expand(c)
        if c_exp == 0:
            continue
        deg_rat = sp.Rational(n, grid_lcm)
        deg: int | sp.Rational = (
            int(deg_rat) if deg_rat.q == 1 else deg_rat
        )
        asc_terms.append((deg, c_exp))
        res_terms.append(c_exp * (main_var**deg) if deg != 0 else c_exp)
    res_expr = sp.Add(*res_terms) if res_terms else sp.Integer(0)
    norm_order: int | float = (
        int(eff_order)
        if isinstance(eff_order, float) and eff_order.is_integer()
        else eff_order
    )
    if parent_sr is not None:
        out_sr = parent_sr._clone(
            res_expr,
            grading_var=main_var,
            fugacities=fugacs,
            order=norm_order,
        )
    else:
        out_sr = SeriesResult(
            res_expr,
            grading_var=main_var,
            fugacities=fugacs,
            order=norm_order,
        )
    if grid_lcm == 2:
        out_sr._asc_terms_cache = asc_terms or [(0, sp.Integer(0))]
    return out_sr


# =====================================================================
# Type Stubs & Dispatchers
# =====================================================================


@overload
def pe(
    expr: list,
    variables: Any = None,
    order: int | float | None = 10,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list: ...


@overload
def pe(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | float | None = 10,
    as_list: Literal[True] = True,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list: ...


@overload
def pe(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | float | None = 10,
    as_list: Literal[False] = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> SeriesResult: ...


@overload
def pe(
    expr: "PolySeries",
    variables: Any = None,
    order: int | float | None = 10,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> "PolySeries": ...


@singledispatch
def pe(
    expr: Any,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> Any:
    """Evaluate the bosonic Plethystic Exponential of a graded series.

    For a multi-graded series f(t; z) with f(0; z) = 0, computes the
    symmetric algebra generating function:

        PE[f(t; z)] = exp(sum_{k=1}^{infinity} f(t^k; z^k) / k)

    Args:
        expr (Any): Input series as a coefficient `list`, `sp.Expr`,
            `SeriesResult`, `str`, or `PolySeries`.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | float | None, optional): Truncation degree in `t`.
            Defaults to `None`.
        as_list (bool, optional): If `True`, returns the expanded coefficient
            list instead of a symbolic series. Defaults to `False`.
        fugacities (Any, optional): Fugacity variables `z` mapped via
            `z_i |-> z_i^k`. Defaults to `None`.
        degree (int | float | None, optional): Optional power of `t` to
            multiply `expr` by prior to evaluating `PE`. When `expr` is a
            static character independent of `t`, `degree` defaults to `1`
            automatically. Defaults to `None`.

    Returns:
        list | SeriesResult | PolySeries: Truncated Plethystic Exponential.

    Raises:
        TypeError: If `expr` is not a supported series type.
        ValueError: If `expr` has a non-zero constant term `f(0; z) != 0` or
            negative grading exponents.
    """
    _unused = (variables, order, as_list, fugacities, degree)
    raise TypeError(
        f"pe not supported for type {type(expr)} (options={_unused!r})"
    )


def _normalize_list_plethystic_grid(
    hs_list: list[Any],
    order: int | float | None,
    degree: int | float | None = None,
    *,
    pad_zeros: bool = True,
) -> list[Any]:
    """Apply optional `degree` shift and `order` padding/slicing on a `list`.

    Args:
        hs_list (list[Any]): Graded coefficient list `[c_0, c_1, ...]`.
        order (int | float | None): Optional truncation index `N`.
        degree (int | float | None, optional): Optional non-negative integer
            shift prepending `degree` zero entries. Defaults to `None`.
        pad_zeros (bool, optional): Pad with trailing zeros when `len(hs_list)`
            is shorter than `order + 1` (valid for finite polynomial inputs to
            `pe`/`pef`, disabled for truncated series inputs to `pl`/`plf`).
            Defaults to `True`.

    Returns:
        list[Any]: Adjusted graded coefficient list.

    Raises:
        ValueError: If `degree` or `order` is negative, or `degree` is
            non-integer on a coefficient list.
    """
    out = list(hs_list)
    if degree is not None:
        deg_rat = sp.nsimplify(degree, rational=True)
        if not deg_rat.is_Integer or int(deg_rat) < 0:
            raise ValueError(
                "List plethystic `degree` must be a non-negative integer, "
                f"got {degree!r}."
            )
        d_shift = int(deg_rat)
        if d_shift > 0 and out:
            out = [0] * d_shift + out
    if order is not None:
        ord_rat = sp.nsimplify(order, rational=True)
        if not ord_rat.is_Integer or int(ord_rat) < 0:
            raise ValueError(
                "List plethystic `order` must be a non-negative integer, "
                f"got {order!r}."
            )
        target_len = int(ord_rat) + 1
        if not out:
            return []
        if len(out) < target_len:
            if pad_zeros:
                out = out + [0] * (target_len - len(out))
        elif pad_zeros or len(out) != 2 * int(ord_rat) + 1:
            out = out[:target_len]
    return out


def _finalize_list_plethystic_output(
    coeff_list: list[Any],
    variables: Any,
    as_list: bool,
    resolved_fugs: list[sp.Symbol],
) -> list | SeriesResult:
    """Format a `list`-input plethystic output according to `variables`.

    Args:
        coeff_list (list[Any]): Computed graded coefficient list.
        variables (Any): Optional grading variable specification.
        as_list (bool): Whether list output was requested.
        resolved_fugs (list[sp.Symbol]): Resolved fugacity symbols.

    Returns:
        list | SeriesResult: `coeff_list` unless `variables` is explicitly
        provided with `as_list=False`.
    """
    if variables is not None and not as_list:
        v_spec = (
            variables[0]
            if isinstance(variables, (list, tuple)) and variables
            else variables
        )
        main_var = _resolve_grading_var(sp.Integer(1), v_spec)
        eff_ord = max(0, len(coeff_list) - 1)
        return _build_plethystic_series_result(
            coeff_list,
            main_var,
            resolved_fugs,
            eff_ord,
            already_expanded=True,
            grid_lcm=1,
        )
    return coeff_list


@pe.register(list)
def _(
    expr: list,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list | SeriesResult:
    """Evaluate the bosonic Plethystic Exponential on a coefficient list.

    Applies the Newton--Girard recurrence n a_n = sum_{k=1}^n k p_k a_{n-k}
    with power sums p_n = sum_{k | n} (1 / k) c_{n/k}(z^k).

    Args:
        expr (list): Graded coefficient list `[c_0, c_1, ..., c_N]`.
        variables (Any, optional): Optional grading variable `t`; when set
            with `as_list=False`, wraps the result in a `SeriesResult`.
            Defaults to `None`.
        order (int | float | None, optional): Optional non-negative integer
            truncation order (pads with zeros or slices `expr`). Defaults to
            `None`.
        as_list (bool, optional): Keep output as a `list` even if `variables`
            is provided. Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z` raised to power
            `k` in the `k`-th Adams operation. Defaults to `None`.
        degree (int | float | None, optional): Optional non-negative integer
            degree shift prepending `degree` leading zeros. Defaults to `None`.

    Returns:
        list | SeriesResult: Expanded coefficient list `[1, a_1, ..., a_N]`
        (or `SeriesResult` when `variables` is given and `as_list=False`).

    Raises:
        ValueError: If `c_0 != 0` or `order`/`degree` is invalid.
    """
    raw_list = [x.expr if isinstance(x, SeriesResult) else x for x in expr]
    hs_list = _normalize_list_plethystic_grid(raw_list, order, degree=degree)
    resolved_fugs = _prepare_list_fugacities(hs_list, fugacities)
    N = len(hs_list) - 1
    if N < 0:
        return []
    c0_pe = sp.simplify(sp.sympify(hs_list[0]))
    if c0_pe != 0 and not (c0_pe.is_Number and complex(c0_pe) == 0):
        raise ValueError(
            "Plethystic exponential requires zero constant term f(0; z) = 0."
        )
    p_list = [0] * (N + 1)
    for n in range(1, N + 1):
        p_n = 0
        for k in range(1, n + 1):
            if n % k == 0:
                term = hs_list[n // k]
                if resolved_fugs and isinstance(term, sp.Expr):
                    subs_map = {v: v**k for v in resolved_fugs}
                    term = term.subs(subs_map)
                p_n += sp.Rational(1, k) * term
        p_list[n] = sp.expand(p_n)

    a_list = [0] * (N + 1)
    a_list[0] = 1
    for n in range(1, N + 1):
        term = 0
        for k in range(1, n + 1):
            term += sp.expand(k * p_list[k] * a_list[n - k])
        a_list[n] = sp.expand(term / n)
    return _finalize_list_plethystic_output(
        a_list, variables, as_list, resolved_fugs
    )


def _extract_graded_grid(
    raw_expr: sp.Expr | SeriesResult,
    main_var: sp.Symbol,
    eff_order: int | float,
) -> tuple[list[Any], int]:
    """Extract a rational-graded coefficient grid up to `eff_order`.

    Args:
        raw_expr (sp.Expr | SeriesResult): Symbolic series in `main_var`.
        main_var (sp.Symbol): Grading variable `t`.
        eff_order (int | float): Maximum degree in `main_var`.

    Returns:
        tuple[list[Any], int]: Pair `(grid_list, grid_lcm)` where index `k`
        corresponds to `main_var**(k / grid_lcm)` (`grid_lcm = 2` for integer
        and half-integer series).

    Raises:
        ValueError: If `eff_order < 0` or `raw_expr` contains negative
            grading exponents.
    """
    ord_rat = sp.nsimplify(eff_order, rational=True)
    if ord_rat < 0:
        raise ValueError(f"Truncation order must be >= 0, got {eff_order}.")

    expr_only = (
        raw_expr.expr if isinstance(raw_expr, SeriesResult) else raw_expr
    )
    grid_lcm = 2
    if isinstance(expr_only, sp.Basic):
        for p_node in expr_only.atoms(sp.Pow):
            if p_node.base == main_var and p_node.exp.is_Rational:
                grid_lcm = math.lcm(grid_lcm, int(p_node.exp.q))

    u_max = int(math.floor(float(ord_rat * grid_lcm) + 1e-12))

    if grid_lcm == 2:
        asc = _extract_ascending_terms(raw_expr, main_var)
        if asc is not None:
            out: list[Any] = [0] * (u_max + 1)
            for deg, coeff in asc:
                if deg < 0 and coeff != 0:
                    raise ValueError(
                        "Plethystic operations do not support negative "
                        f"grading exponents (found {main_var}**({deg}))."
                    )
                two_d = 2 * deg
                if getattr(two_d, "is_Integer", isinstance(two_d, int)):
                    idx = int(two_d)
                    if 0 <= idx <= u_max:
                        out[idx] = coeff
            return out, 2

    u = sp.Symbol("_u_pleth_grid", positive=True)
    expr_u = expr_only.replace(
        lambda x: isinstance(x, sp.Pow)
        and x.base == main_var
        and x.exp.is_Rational,
        lambda x: u ** int(x.exp * grid_lcm),
    ).subs(main_var, u**grid_lcm)
    num_u, den_u = sp.fraction(sp.cancel(expr_u))
    if num_u != 0 and den_u.subs(u, 0) == 0:
        raise ValueError(
            "Plethystic operations do not support negative grading exponents."
        )
    if den_u.has(u):
        expr_u = _taylor_expand_rational(expr_u, u, order=u_max)
    else:
        expr_u = sp.expand(expr_u)
    asc_u = _extract_ascending_terms(expr_u, u)
    if asc_u is not None:
        out_u: list[Any] = [0] * (u_max + 1)
        for deg_u, coeff_u in asc_u:
            if deg_u < 0 and coeff_u != 0:
                raise ValueError(
                    "Plethystic operations do not support negative "
                    "grading exponents."
                )
            if getattr(deg_u, "is_Integer", isinstance(deg_u, int)):
                idx_u = int(deg_u)
                if 0 <= idx_u <= u_max:
                    out_u[idx_u] = coeff_u
        return out_u, grid_lcm

    f_u = sp.expand(expr_u)
    return [sp.expand(f_u.coeff(u, i)) for i in range(u_max + 1)], grid_lcm


def _extract_u_graded_list(
    raw_expr: sp.Expr, main_var: sp.Symbol, eff_order: int | float
) -> list[Any]:
    """Extract the `u`-graded coefficient list up to `2 * eff_order`.

    Args:
        raw_expr (sp.Expr): Symbolic series in `main_var`.
        main_var (sp.Symbol): Grading variable `t`.
        eff_order (int | float): Maximum degree in `main_var`.

    Returns:
        list[Any]: Coefficient list `[c_0, c_{1/2}, c_1, ..., c_{eff_order}]`.
    """
    grid_list, _ = _extract_graded_grid(raw_expr, main_var, eff_order)
    return grid_list


def _try_fast_polyseries_plethystic(
    u_list: list[Any],
    fugacs: Sequence[sp.Symbol] | None,
    op_name: str,
) -> list[Any] | None:
    """Evaluate a multivariate Laurent plethystic recurrence via `PolySeries`.

    When every coefficient in `u_list` is an integer-coefficient Laurent
    polynomial in `fugacs` (including rational exponents), delegates `pe`,
    `pl`, `pef`, or `plf` to the dictionary-backed `PolySeries` engine
    instead of expanding multivariate rational expressions in SymPy. Returns
    `None` when any coefficient contains non-integer scalars or extra symbolic
    parameters, falling back to the general SymPy recurrence.

    Args:
        u_list (list[Any]): `u`-graded coefficient list (`u = t^(1/2)`).
        fugacs (Sequence[sp.Symbol] | None): Fugacity symbols.
        op_name (str): Operation name (`"pe"`, `"pl"`, `"pef"`, or `"plf"`).

    Returns:
        list[Any] | None: Evaluated `u`-graded coefficient list, or `None` if
            the input is not a pure integer-coefficient Laurent series in
            `fugacs`.
    """
    if not fugacs or len(u_list) <= 1:
        return None

    fugs = list(fugacs)
    n_vars = len(fugs)
    var_to_idx = {v: i for i, v in enumerate(fugs)}
    name_to_idx = {v.name: i for i, v in enumerate(fugs)}

    even_only = all(c == 0 for c in u_list[1::2])
    work_list = u_list[::2] if even_only else u_list

    raw_coeffs_dicts: list[dict[tuple[Any, ...], int]] = []
    denom_lcm = 1
    for c_expr in work_list:
        if c_expr == 0:
            raw_coeffs_dicts.append({})
            continue
        expanded = sp.sympify(c_expr)
        if not isinstance(expanded, sp.Add) and any(
            isinstance(a, sp.Add) for a in sp.Mul.make_args(expanded)
        ):
            expanded = sp.expand(expanded)
        if expanded == 0:
            raw_coeffs_dicts.append({})
            continue
        d_k: dict[tuple[Any, ...], int] = {}
        for term in sp.Add.make_args(expanded):
            coeff, rest = term.as_coeff_Mul()
            if not coeff.is_Integer:
                return None
            exps: list[Any] = [0] * n_vars
            for factor in sp.Mul.make_args(rest):
                if factor == 1:
                    continue
                if factor.is_Symbol:
                    idx = var_to_idx.get(factor, name_to_idx.get(factor.name))
                    if idx is None:
                        return None
                    exps[idx] += 1
                elif factor.is_Pow:
                    base, exp = factor.args
                    if not (base.is_Symbol and exp.is_Rational):
                        return None
                    idx = var_to_idx.get(base, name_to_idx.get(base.name))
                    if idx is None:
                        return None
                    if exp.is_Integer:
                        exps[idx] += int(exp)
                    else:
                        exps[idx] += exp
                        denom_lcm = math.lcm(denom_lcm, int(exp.q))
                else:
                    return None
            key = tuple(exps)
            new_val = d_k.get(key, 0) + int(coeff)
            if new_val != 0:
                d_k[key] = new_val
            else:
                d_k.pop(key, None)
        raw_coeffs_dicts.append(d_k)

    if denom_lcm == 1:
        coeffs_dicts: list[dict[tuple[int, ...], int]] = [
            {tuple(int(e) for e in k): v for k, v in d.items()}
            for d in raw_coeffs_dicts
        ]
    else:
        coeffs_dicts = [
            {tuple(int(e * denom_lcm) for e in k): v for k, v in d.items()}
            for d in raw_coeffs_dicts
        ]

    zero_key = (0,) * n_vars
    if op_name in ("pe", "pef"):
        if coeffs_dicts[0]:
            return None
    elif op_name in ("pl", "plf") and coeffs_dicts[0] != {zero_key: 1}:
        return None

    ps = PolySeries(coeffs_dicts, order=len(work_list) - 1, fugacities=fugs)
    res_ps: PolySeries = getattr(ps, op_name)()

    out_work: list[Any] = []
    for d in res_ps.coeffs:
        if not d:
            out_work.append(0)
            continue
        poly_terms: list[sp.Expr] = []
        for powers, val in d.items():
            if isinstance(val, int):
                if val == 0:
                    continue
                coeff_sym: sp.Expr = sp.Integer(val)
            else:
                if abs(val) < 1e-12:
                    continue
                val_real = val.real if isinstance(val, complex) else float(val)
                if abs(val_real - round(val_real)) < 1e-9:
                    coeff_sym = sp.Integer(int(round(val_real)))
                else:
                    coeff_sym = sp.nsimplify(
                        val_real, rational=True, tolerance=1e-9
                    )
                if coeff_sym == 0:
                    continue
            monom_factors: list[sp.Expr] = [coeff_sym] if coeff_sym != 1 else []
            for v_sym, p_exp in zip(fugs, powers, strict=False):
                if p_exp != 0:
                    actual_exp = (
                        int(p_exp)
                        if denom_lcm == 1
                        else sp.Rational(int(p_exp), denom_lcm)
                    )
                    monom_factors.append(v_sym**actual_exp)
            poly_terms.append(
                sp.Mul(*monom_factors) if monom_factors else sp.Integer(1)
            )
        order_poly = sp.Add(*poly_terms) if poly_terms else sp.Integer(0)
        out_work.append(
            int(order_poly)
            if isinstance(order_poly, sp.Integer)
            else order_poly
        )

    if even_only:
        full_out: list[Any] = [0] * len(u_list)
        for idx, val in enumerate(out_work):
            full_out[2 * idx] = val
        return full_out
    return out_work


@pe.register(sp.Expr)
@pe.register(SeriesResult)
def _(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list | SeriesResult:
    """Evaluate the bosonic Plethystic Exponential of a symbolic series.

    Substitutes `t = u^2` to accommodate half-integer R-charge degrees up to
    `u^(2 * order)`.

    Args:
        expr (sp.Expr | SeriesResult): Symbolic input polynomial or series in
            `t`.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | float | None, optional): Maximum degree in `t`. Defaults
            to `None`.
        as_list (bool, optional): If `True`, returns the `u`-graded
            coefficient list. Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.
        degree (int | float | None, optional): Optional power of `t` to
            multiply `expr` by prior to evaluating `PE`. When `expr` is a
            static character independent of `t`, `degree` defaults to `1`
            automatically. Defaults to `None`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            `SeriesResult`.
    """
    raw_expr, main_var, eff_order, fugacs = _prepare_symbolic_plethystic_inputs(
        expr,
        variables,
        order,
        fugacities,
        degree=degree,
        auto_degree_1=True,
    )
    pl_list, grid_lcm = _extract_graded_grid(raw_expr, main_var, eff_order)

    fast_res = _try_fast_polyseries_plethystic(pl_list, fugacs, "pe")
    pe_list = (
        fast_res if fast_res is not None else pe(pl_list, fugacities=fugacs)
    )

    if as_list:
        return pe_list
    return _build_plethystic_series_result(
        pe_list,
        main_var,
        fugacs,
        eff_order,
        already_expanded=fast_res is not None,
        parent_sr=expr if isinstance(expr, SeriesResult) else None,
        grid_lcm=grid_lcm,
    )


# ---------------------------------------------------------------------


@overload
def pl(
    expr: list,
    variables: Any = None,
    order: int | float | None = 10,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> list: ...


@overload
def pl(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | float | None = 10,
    as_list: Literal[True] = True,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> list: ...


@overload
def pl(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | float | None = 10,
    as_list: Literal[False] = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> SeriesResult: ...


@overload
def pl(
    expr: "PolySeries",
    variables: Any = None,
    order: int | float | None = 10,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> "PolySeries": ...


@singledispatch
def pl(
    expr: Any,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> Any:
    """Evaluate the bosonic Plethystic Logarithm (inverse of `pe`).

    For a Hilbert series f(t; z) with constant term f(0; z) = 1, isolates
    the single-trace chiral ring generators and syzygy relations via
    Mobius inversion:

        PL[f(t; z)] = sum_{k=1}^{infinity} (mu(k) / k) log f(t^k; z^k)

    Args:
        expr (Any): Input Hilbert series as a coefficient `list`,
            `sp.Expr`, `SeriesResult`, `str`, or `PolySeries`.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | float | None, optional): Truncation degree in `t`.
            Defaults to `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity variables `z` mapped via
            `z_i |-> z_i^k`. Defaults to `None`.
        warn (bool, optional): If `True`, emit a diagnostic `MqtoolsWarning`
            (`UserWarning`) when normalizing a non-unit constant term
            `c_0 != 1`. Defaults to `True`.

    Returns:
        list | SeriesResult | PolySeries: Truncated Plethystic Logarithm.

    Raises:
        TypeError: If `expr` is not a supported series type.
    """
    _unused = (variables, order, as_list, fugacities, warn)
    raise TypeError(
        f"pl not supported for type {type(expr)} (options={_unused!r})"
    )


@pl.register(list)
def _(
    expr: list,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> list | SeriesResult:
    """Evaluate the bosonic Plethystic Logarithm on a coefficient list.

    Extracts logarithmic derivatives l_n = h_n - (1 / n) sum_{k=1}^{n-1}
    k l_k h_{n-k} and applies Mobius inversion
    sum_{k | n} (mu(k) / k) l_{n/k}(z^k).

    Args:
        expr (list): Hilbert series coefficient list `[1, h_1, ..., h_N]`.
        variables (Any, optional): Optional grading variable `t`; when set
            with `as_list=False`, wraps the result in a `SeriesResult`.
            Defaults to `None`.
        order (int | float | None, optional): Optional non-negative integer
            truncation order (pads with zeros or slices `expr`). Defaults to
            `None`.
        as_list (bool, optional): Keep output as a `list` even if `variables`
            is provided. Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z` mapped as
            `z_i |-> z_i^k`. Defaults to `None`.
        warn (bool, optional): If `True`, emit a diagnostic `MqtoolsWarning`
            (`UserWarning`) when `c_0 != 1`. Defaults to `True`.

    Returns:
        list | SeriesResult: Coefficient list `[0, p_1, ..., p_N]` of `PL[f]`
        (or `SeriesResult` when `variables` is given and `as_list=False`).

    Raises:
        ValueError: If `expr` is empty or starts with a zero constant term.
    """
    raw_list = [x.expr if isinstance(x, SeriesResult) else x for x in expr]
    if not raw_list:
        raise ValueError("HS list is empty.")
    hs_list = _normalize_list_plethystic_grid(raw_list, order, pad_zeros=False)
    resolved_fugs = _prepare_list_fugacities(hs_list, fugacities)

    c0 = hs_list[0]
    if c0 != 1 and c0 != 0:
        c0 = sp.cancel(c0)
    if c0 != 1 and c0 != 0:
        c0 = sp.simplify(c0)
    c0_sym = sp.sympify(c0)
    if c0_sym.is_Number and complex(c0_sym) == 0:
        c0 = 0
    elif c0_sym.is_Number and complex(c0_sym) == 1:
        c0 = 1

    if c0 == 0:
        raise ValueError(
            "HS list starts with 0. The Plethystic Logarithm is undefined "
            "(requires a non-zero constant term)."
        )

    if c0 != 1:
        from mqtools.utils import _emit_user_warning

        _emit_user_warning(
            f"HS list theoretically must start with 1 (the constant term) "
            f"for a valid PL, but got {c0}. The series will be normalized "
            f"by dividing all terms by this constant.",
            warn=warn,
            stacklevel=2,
        )
        hs_list = [sp.cancel(x / c0) for x in hs_list]
    else:
        hs_list = list(hs_list)  # copy
        hs_list[0] = c0

    N = len(hs_list) - 1
    if N == 0:
        return _finalize_list_plethystic_output(
            [0], variables, as_list, resolved_fugs
        )

    l_list = [0] * (N + 1)
    for n in range(1, N + 1):
        term = n * hs_list[n]
        for k in range(1, n):
            term -= k * l_list[k] * hs_list[n - k]
        l_list[n] = sp.Rational(term, n) if isinstance(term, int) else term / n

    pl_list = [0] * (N + 1)
    for n in range(1, N + 1):
        pl_n = 0
        for k in range(1, n + 1):
            if n % k == 0:
                term = l_list[n // k]
                if resolved_fugs and isinstance(term, sp.Expr):
                    subs_map = {v: v**k for v in resolved_fugs}
                    term = term.subs(subs_map)
                pl_n += sp.Rational(mobius(k), k) * term
        pl_list[n] = sp.expand(pl_n)

    return _finalize_list_plethystic_output(
        pl_list, variables, as_list, resolved_fugs
    )


@pl.register(sp.Expr)
@pl.register(SeriesResult)
def _(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> list | SeriesResult:
    """Evaluate the bosonic Plethystic Logarithm of a symbolic series.

    Args:
        expr (sp.Expr | SeriesResult): Symbolic Hilbert series in `t` with
            unit constant term.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | float | None, optional): Maximum degree in `t`. Defaults
            to `None`.
        as_list (bool, optional): If `True`, returns the `u`-graded
            coefficient list (`u = t^(1/2)`). Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.
        warn (bool, optional): If `True`, emit a diagnostic `MqtoolsWarning`
            (`UserWarning`) when `c_0 != 1`. Defaults to `True`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            `SeriesResult`.
    """
    raw_expr, main_var, eff_order, fugacs = _prepare_symbolic_plethystic_inputs(
        expr, variables, order, fugacities
    )
    hs_list, grid_lcm = _extract_graded_grid(raw_expr, main_var, eff_order)

    fast_res = _try_fast_polyseries_plethystic(hs_list, fugacs, "pl")
    pl_list = (
        fast_res
        if fast_res is not None
        else pl(hs_list, fugacities=fugacs, warn=warn)
    )

    if as_list:
        return pl_list
    return _build_plethystic_series_result(
        pl_list,
        main_var,
        fugacs,
        eff_order,
        already_expanded=fast_res is not None,
        parent_sr=expr if isinstance(expr, SeriesResult) else None,
        grid_lcm=grid_lcm,
    )


# ---------------------------------------------------------------------


@overload
def pef(
    expr: list,
    variables: Any = None,
    order: int | float | None = 10,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list: ...


@overload
def pef(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | float | None = 10,
    as_list: Literal[True] = True,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list: ...


@overload
def pef(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | float | None = 10,
    as_list: Literal[False] = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> SeriesResult: ...


@overload
def pef(
    expr: "PolySeries",
    variables: Any = None,
    order: int | float | None = 10,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> "PolySeries": ...


@singledispatch
def pef(
    expr: Any,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> Any:
    """Evaluate the fermionic Plethystic Exponential of a graded series.

    Generates the exterior algebra character with alternating Adams signs:

        PEF[f(t; z)] = exp(sum_{k=1}^{infinity} (-1)^(k+1) f(t^k; z^k) / k)

    Args:
        expr (Any): Input series as a coefficient `list`, `sp.Expr`,
            `SeriesResult`, `str`, or `PolySeries`.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | float | None, optional): Truncation degree in `t`.
            Defaults to `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity variables `z` mapped via
            `z_i |-> z_i^k`. Defaults to `None`.
        degree (int | float | None, optional): Optional power of `t` to
            multiply `expr` by prior to evaluating `PEF`. When `expr` is a
            static character independent of `t`, `degree` defaults to `1`
            automatically. Defaults to `None`.

    Returns:
        list | SeriesResult | PolySeries: Truncated fermionic Plethystic
            Exponential.

    Raises:
        TypeError: If `expr` is not a supported series type.
        ValueError: If `expr` has a non-zero constant term `f(0; z) != 0` or
            negative grading exponents.
    """
    _unused = (variables, order, as_list, fugacities, degree)
    raise TypeError(
        f"pef not supported for type {type(expr)} (options={_unused!r})"
    )


@pef.register(list)
def _(
    expr: list,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list | SeriesResult:
    """Evaluate the fermionic Plethystic Exponential on a coefficient list.

    Weights the `k`-th Adams operation by `(-1)^(k+1)` before applying the
    Newton--Girard recurrence.

    Args:
        expr (list): Graded coefficient list `[c_0, c_1, ..., c_N]`.
        variables (Any, optional): Optional grading variable `t`; when set
            with `as_list=False`, wraps the result in a `SeriesResult`.
            Defaults to `None`.
        order (int | float | None, optional): Optional non-negative integer
            truncation order (pads with zeros or slices `expr`). Defaults to
            `None`.
        as_list (bool, optional): Keep output as a `list` even if `variables`
            is provided. Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z` mapped as
            `z_i |-> z_i^k`. Defaults to `None`.
        degree (int | float | None, optional): Optional non-negative integer
            degree shift prepending `degree` leading zeros. Defaults to `None`.

    Returns:
        list | SeriesResult: Expanded coefficient list `[1, a_1, ..., a_N]` of
        `PEF[f]` (or `SeriesResult` when `variables` is given and
        `as_list=False`).

    Raises:
        ValueError: If `c_0 != 0` or `order`/`degree` is invalid.
    """
    raw_list = [x.expr if isinstance(x, SeriesResult) else x for x in expr]
    hs_list = _normalize_list_plethystic_grid(raw_list, order, degree=degree)
    resolved_fugs = _prepare_list_fugacities(hs_list, fugacities)
    N = len(hs_list) - 1
    if N < 0:
        return []
    c0_pe = sp.simplify(sp.sympify(hs_list[0]))
    if c0_pe != 0 and not (c0_pe.is_Number and complex(c0_pe) == 0):
        raise ValueError(
            "Plethystic exponential requires zero constant term f(0; z) = 0."
        )
    p_list = [0] * (N + 1)
    for n in range(1, N + 1):
        p_n = 0
        for k in range(1, n + 1):
            if n % k == 0:
                sign = -1 if k % 2 == 0 else 1
                term = hs_list[n // k]
                if resolved_fugs and isinstance(term, sp.Expr):
                    subs_map = {v: v**k for v in resolved_fugs}
                    term = term.subs(subs_map)
                p_n += sp.Rational(sign, k) * term
        p_list[n] = sp.expand(p_n)

    a_list = [0] * (N + 1)
    a_list[0] = 1
    for n in range(1, N + 1):
        term = 0
        for k in range(1, n + 1):
            term += sp.expand(k * p_list[k] * a_list[n - k])
        a_list[n] = sp.expand(term / n)
    return _finalize_list_plethystic_output(
        a_list, variables, as_list, resolved_fugs
    )


@pef.register(sp.Expr)
@pef.register(SeriesResult)
def _(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list | SeriesResult:
    """Evaluate the fermionic Plethystic Exponential of a symbolic series.

    Args:
        expr (sp.Expr | SeriesResult): Symbolic series in the grading variable
            `t`.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | float | None, optional): Maximum degree in `t`. Defaults
            to `None`.
        as_list (bool, optional): If `True`, returns the `u`-graded
            coefficient list (`u = t^(1/2)`). Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.
        degree (int | float | None, optional): Optional power of `t` to
            multiply `expr` by prior to evaluating `PEF`. When `expr` is a
            static character independent of `t`, `degree` defaults to `1`
            automatically. Defaults to `None`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            `SeriesResult`.
    """
    raw_expr, main_var, eff_order, fugacs = _prepare_symbolic_plethystic_inputs(
        expr,
        variables,
        order,
        fugacities,
        degree=degree,
        auto_degree_1=True,
    )
    pl_list, grid_lcm = _extract_graded_grid(raw_expr, main_var, eff_order)

    fast_res = _try_fast_polyseries_plethystic(pl_list, fugacs, "pef")
    pe_list = (
        fast_res if fast_res is not None else pef(pl_list, fugacities=fugacs)
    )

    if as_list:
        return pe_list
    return _build_plethystic_series_result(
        pe_list,
        main_var,
        fugacs,
        eff_order,
        already_expanded=fast_res is not None,
        parent_sr=expr if isinstance(expr, SeriesResult) else None,
        grid_lcm=grid_lcm,
    )


# ---------------------------------------------------------------------


@overload
def plf(
    expr: list,
    variables: Any = None,
    order: int | float | None = 10,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> list: ...


@overload
def plf(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | float | None = 10,
    as_list: Literal[True] = True,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> list: ...


@overload
def plf(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | float | None = 10,
    as_list: Literal[False] = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> SeriesResult: ...


@overload
def plf(
    expr: "PolySeries",
    variables: Any = None,
    order: int | float | None = 10,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> "PolySeries": ...


@singledispatch
def plf(
    expr: Any,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> Any:
    """Evaluate the fermionic Plethystic Logarithm (inverse of `pef`).

    Inverts the exterior algebra generating function via Dirichlet inversion
    with `h = g^(-1)` for `g(k) = (-1)^(k+1)`:

        PLF[f(t; z)] = sum_{k=1}^{infinity} (h(k) / k) log f(t^k; z^k)

    where for `k = 2^a m` (`m` odd), `h(m) = mu(m)` (`a = 0`) and
    `h(2^a m) = 2^(a - 1) mu(m)` (`a >= 1`).

    Args:
        expr (Any): Input series with unit constant term as a `list`,
            `sp.Expr`, `SeriesResult`, `str`, or `PolySeries`.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | float | None, optional): Truncation degree in `t`.
            Defaults to `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity variables `z` mapped via
            `z_i |-> z_i^k`. Defaults to `None`.
        warn (bool, optional): If `True`, emit a diagnostic `MqtoolsWarning`
            (`UserWarning`) when normalizing a non-unit constant term
            `c_0 != 1`. Defaults to `True`.

    Returns:
        list | SeriesResult | PolySeries: Truncated fermionic Plethystic
            Logarithm.

    Raises:
        TypeError: If `expr` is not a supported series type.
    """
    _unused = (variables, order, as_list, fugacities, warn)
    raise TypeError(
        f"plf not supported for type {type(expr)} (options={_unused!r})"
    )


def _fermionic_mobius(k: int) -> int:
    """Return the Dirichlet inverse `h(k)` of `g(k) = (-1)^(k+1)`.

    Writing `k = 2^a * m` with `m` odd:
    - `h(k) = mu(m)` when `a == 0` (`k` odd),
    - `h(k) = 2^(a - 1) * mu(m)` when `a >= 1` (`k` even).

    Args:
        k (int): Positive divisor index `k >= 1`.

    Returns:
        int: Exact integer Dirichlet inverse coefficient `h(k)`.
    """
    a = 0
    m = int(k)
    while m > 0 and m % 2 == 0:
        a += 1
        m //= 2
    mu_m = int(mobius(m))
    if a == 0:
        return mu_m
    return (1 << (a - 1)) * mu_m


@plf.register(list)
def _(
    expr: list,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> list | SeriesResult:
    """Evaluate the fermionic Plethystic Logarithm on a coefficient list.

    Args:
        expr (list): Series coefficient list `[1, h_1, ..., h_N]`.
        variables (Any, optional): Optional grading variable `t`; when set
            with `as_list=False`, wraps the result in a `SeriesResult`.
            Defaults to `None`.
        order (int | float | None, optional): Optional non-negative integer
            truncation order (pads with zeros or slices `expr`). Defaults to
            `None`.
        as_list (bool, optional): Keep output as a `list` even if `variables`
            is provided. Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z` mapped as
            `z_i |-> z_i^k`. Defaults to `None`.
        warn (bool, optional): If `True`, emit a diagnostic `MqtoolsWarning`
            (`UserWarning`) when `c_0 != 1`. Defaults to `True`.

    Returns:
        list | SeriesResult: Coefficient list `[0, p_1, ..., p_N]` of `PLF[f]`
        (or `SeriesResult` when `variables` is given and `as_list=False`).

    Raises:
        ValueError: If `expr` is empty or starts with a zero constant term
            `c_0 = 0`.
    """
    raw_list = [x.expr if isinstance(x, SeriesResult) else x for x in expr]
    if not raw_list:
        raise ValueError("HS list is empty.")
    hs_list = _normalize_list_plethystic_grid(raw_list, order, pad_zeros=False)
    resolved_fugs = _prepare_list_fugacities(hs_list, fugacities)

    c0 = hs_list[0]
    if c0 != 1 and c0 != 0:
        c0 = sp.cancel(c0)
    if c0 != 1 and c0 != 0:
        c0 = sp.simplify(c0)
    c0_sym = sp.sympify(c0)
    if c0_sym.is_Number and complex(c0_sym) == 0:
        c0 = 0
    elif c0_sym.is_Number and complex(c0_sym) == 1:
        c0 = 1

    if c0 == 0:
        raise ValueError(
            "HS list starts with 0. The Fermionic Plethystic Logarithm is "
            "undefined (requires a non-zero constant term)."
        )

    if c0 != 1:
        from mqtools.utils import _emit_user_warning

        _emit_user_warning(
            f"HS list theoretically must start with 1 (the constant term) "
            f"for a valid PLF, but got {c0}. The series will be normalized "
            f"by dividing all terms by this constant.",
            warn=warn,
            stacklevel=2,
        )
        hs_list = [sp.cancel(x / c0) for x in hs_list]
    else:
        hs_list = list(hs_list)  # copy
        hs_list[0] = c0

    N = len(hs_list) - 1
    l_list = [0] * (N + 1)
    l_list[0] = 0
    for n in range(1, N + 1):
        term = n * hs_list[n]
        for k in range(1, n):
            term -= k * l_list[k] * hs_list[n - k]
        l_list[n] = sp.expand(
            sp.Rational(term, n) if isinstance(term, int) else term / n
        )

    pl_list = [0] * (N + 1)
    for n in range(1, N + 1):
        pl_n = 0
        for k in range(1, n + 1):
            if n % k == 0:
                hk = _fermionic_mobius(k)
                if hk == 0:
                    continue
                term = l_list[n // k]
                if resolved_fugs and isinstance(term, sp.Expr):
                    subs_map = {v: v**k for v in resolved_fugs}
                    term = term.subs(subs_map)
                pl_n += sp.Rational(hk, k) * term
        pl_list[n] = sp.expand(pl_n)
    return _finalize_list_plethystic_output(
        pl_list, variables, as_list, resolved_fugs
    )


@plf.register(sp.Expr)
@plf.register(SeriesResult)
def _(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> list | SeriesResult:
    """Evaluate the fermionic Plethystic Logarithm of a symbolic series.

    Args:
        expr (sp.Expr | SeriesResult): Symbolic series in `t` with unit
            constant term.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | float | None, optional): Maximum degree in `t`. Defaults
            to `None`.
        as_list (bool, optional): If `True`, returns the `u`-graded
            coefficient list (`u = t^(1/2)`). Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.
        warn (bool, optional): If `True`, emit a diagnostic `MqtoolsWarning`
            (`UserWarning`) when `c_0 != 1`. Defaults to `True`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            `SeriesResult`.
    """
    raw_expr, main_var, eff_order, fugacs = _prepare_symbolic_plethystic_inputs(
        expr, variables, order, fugacities
    )
    hs_list, grid_lcm = _extract_graded_grid(raw_expr, main_var, eff_order)

    fast_res = _try_fast_polyseries_plethystic(hs_list, fugacs, "plf")
    pl_list = (
        fast_res
        if fast_res is not None
        else plf(hs_list, fugacities=fugacs, warn=warn)
    )

    if as_list:
        return pl_list
    return _build_plethystic_series_result(
        pl_list,
        main_var,
        fugacs,
        eff_order,
        already_expanded=fast_res is not None,
        parent_sr=expr if isinstance(expr, SeriesResult) else None,
        grid_lcm=grid_lcm,
    )


# ---------------------------------------------------------------------


def _infer_num_vars(ps: "PolySeries") -> int:
    """Infer the number of polynomial variables from a `PolySeries`.

    Args:
        ps (PolySeries): Sparse polynomial power series.

    Returns:
        int: Length of the first non-empty exponent tuple, or `0` if empty.
    """
    for c in ps.coeffs:
        if c:
            return len(next(iter(c)))
    return 0


class PolySeries:
    """Power series in `t` with sparse multivariate polynomial coefficients.

    Coefficients are stored as dicts `{(exp_1, ..., exp_N): float}`.

    Used internally by `hilbert_series_higgs` for the Variable
    Elimination (Dynamic Programming) Higgs Branch computation, but can
    be used standalone for any truncated PE/PL calculation on polynomials.

    Args:
        coeffs (list[dict]): `coeffs[n]` is the coefficient of `t^n`.
        order (int): Truncation order.
        max_terms (int, optional): Memory guard: raises `MemoryError` if total
            number of monomial entries in *all* `coeffs` dicts exceeds
            this threshold. Defaults to 10_000_000.
    """

    def __init__(
        self,
        coeffs: list[dict],
        order: int,
        min_free_gb: float = 0.0,
        max_terms: int = 10_000_000,
        fugacities: list[sp.Symbol] | None = None,
        max_mem_gb: float = 0.0,
    ) -> None:
        """Initialize the polynomial power series container.

        Args:
            coeffs (list[dict]): Monomial coefficient dictionaries indexed by
                the power of `t`.
            order (int): Truncation order of the series expansion in `t`.
            min_free_gb (float): Minimum free system RAM floor in gigabytes
                (`0.0` disables the floor). Defaults to 0.0.
            max_terms (int): Maximum total monomial count allowed across all
                orders. Defaults to 10_000_000.
            fugacities (list[sp.Symbol] | None, optional): Ordered fugacity
                symbols indexing the exponent tuples. Defaults to `None`.
            max_mem_gb (float, optional): Maximum delta/series memory allocation
                cap in gigabytes (`0.0` disables the cap). Defaults to 0.0.

        Raises:
            TypeError: If `order`, `min_free_gb`, or `max_mem_gb` has an invalid
                type.
            ValueError: If `order < 0` or a memory bound is negative or
                non-finite.
        """
        if isinstance(order, bool) or not isinstance(order, int):
            raise TypeError(
                f"order must be an int, got {type(order).__name__}."
            )
        if order < 0:
            raise ValueError(f"order must be non-negative, got {order}.")
        for lbl, raw_lim in (
            ("min_free_gb", min_free_gb),
            ("max_mem_gb", max_mem_gb),
        ):
            if isinstance(raw_lim, bool) or not isinstance(
                raw_lim, (int, float)
            ):
                raise TypeError(
                    f"{lbl} must be a non-negative real number, "
                    f"got {type(raw_lim).__name__}."
                )
            f_lim = float(raw_lim)
            if math.isnan(f_lim) or math.isinf(f_lim) or f_lim < 0.0:
                raise ValueError(
                    f"{lbl} must be a finite non-negative number, "
                    f"got {raw_lim!r}."
                )
        self.coeffs = coeffs
        self.order = order
        self.min_free_gb = float(min_free_gb)
        self.max_terms = max_terms
        self.fugacities = fugacities
        self.max_mem_gb = float(max_mem_gb)
        self._baseline_rss: int = (
            psutil.Process().memory_info().rss if self.max_mem_gb > 0.0 else 0
        )

    def _copy_limits_to(
        self, target: "PolySeries", other: "PolySeries | None" = None
    ) -> "PolySeries":
        """Propagate memory bounds and baseline RSS onto a derived `PolySeries`.

        Args:
            target (PolySeries): Derived series instance to configure.
            other (PolySeries | None, optional): Second operand when combining
                two `PolySeries` instances. Defaults to `None`.

        Returns:
            PolySeries: `target` with propagated limits and baseline RSS.
        """
        if other is not None:
            eff_max_mem = (
                min(self.max_mem_gb, other.max_mem_gb)
                if (self.max_mem_gb > 0.0 and other.max_mem_gb > 0.0)
                else max(self.max_mem_gb, other.max_mem_gb)
            )
            eff_min_free = max(self.min_free_gb, other.min_free_gb)
            eff_max_terms = (
                min(self.max_terms, other.max_terms)
                if (self.max_terms > 0 and other.max_terms > 0)
                else max(self.max_terms, other.max_terms)
            )
            b1 = getattr(self, "_baseline_rss", 0)
            b2 = getattr(other, "_baseline_rss", 0)
            eff_base = min(b1, b2) if (b1 > 0 and b2 > 0) else max(b1, b2)
        else:
            eff_max_mem = self.max_mem_gb
            eff_min_free = self.min_free_gb
            eff_max_terms = self.max_terms
            eff_base = getattr(self, "_baseline_rss", 0)
        target.max_mem_gb = eff_max_mem
        target.min_free_gb = eff_min_free
        target.max_terms = eff_max_terms
        if eff_max_mem > 0.0:
            target._baseline_rss = (
                eff_base
                if eff_base > 0
                else psutil.Process().memory_info().rss
            )
        return target

    @property
    def max_order(self) -> int:
        """Compatibility property for original `max_order` attribute.

        Returns:
            int: Truncation order `self.order`.
        """
        return self.order

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def zero(
        cls,
        order: int = 10,
        min_free_gb: float = 0.0,
        max_terms: int = 10_000_000,
        max_mem_gb: float = 0.0,
    ) -> "PolySeries":
        """Construct the zero power series up to `t^order`.

        Args:
            order (int, optional): Truncation order in `t`. Defaults to 10.
            min_free_gb (float, optional): Minimum free RAM threshold in GB.
                Defaults to 0.0.
            max_terms (int, optional): Maximum monomial count across all orders.
                Defaults to 10_000_000.
            max_mem_gb (float, optional): Maximum memory allocation cap in GB.
                Defaults to 0.0.

        Returns:
            PolySeries: Zero series with empty coefficient dictionaries.

        Raises:
            TypeError: If `order` is a `bool` or not an `int`.
            ValueError: If `order` is negative.
        """
        if isinstance(order, bool) or not isinstance(order, int):
            raise TypeError(
                f"order must be an int, got {type(order).__name__}."
            )
        if order < 0:
            raise ValueError(f"order must be non-negative, got {order}.")
        return cls(
            [{} for _ in range(order + 1)],
            order,
            min_free_gb,
            max_terms,
            max_mem_gb=max_mem_gb,
        )

    @classmethod
    def from_scalar(
        cls,
        scalar: int | float | complex,
        num_vars: int,
        order: int = 10,
        min_free_gb: float = 0.0,
        max_terms: int = 10_000_000,
        max_mem_gb: float = 0.0,
    ) -> "PolySeries":
        """Construct a constant series equal to `scalar` at `t^0`.

        Args:
            scalar (int | float | complex): Constant term value at `t^0`.
            num_vars (int): Length of the zero exponent tuple `(0, ..., 0)`.
            order (int, optional): Truncation order in `t`. Defaults to 10.
            min_free_gb (float, optional): Minimum free RAM threshold in GB.
                Defaults to 0.0.
            max_terms (int, optional): Maximum monomial count across all orders.
                Defaults to 10_000_000.
            max_mem_gb (float, optional): Maximum memory allocation cap in GB.
                Defaults to 0.0.

        Returns:
            PolySeries: Constant series concentrated at degree zero.
        """
        s = cls.zero(order, min_free_gb, max_terms, max_mem_gb=max_mem_gb)
        if scalar != 0:
            s.coeffs[0][tuple([0] * num_vars)] = scalar
        return s

    # ------------------------------------------------------------------
    # Memory safety
    # ------------------------------------------------------------------

    def check_memory(self) -> None:
        """Verify series/delta memory usage, free RAM floor, and term cap.

        Checks against `max_terms`, `max_mem_gb`, and `min_free_gb` bounds.

        Raises:
            MemoryError: If total monomial count exceeds `self.max_terms`,
                series/delta memory exceeds `self.max_mem_gb`, or available
                system RAM drops below `self.min_free_gb`.
        """
        total = sum(len(c) for c in self.coeffs)
        if self.max_terms > 0 and total > self.max_terms:
            raise MemoryError(
                f"PolySeries hard cap exceeded "
                f"({total} > {self.max_terms} terms). "
                "Raise max_terms or reduce order."
            )

        if self.max_mem_gb > 0:
            rss_now = psutil.Process().memory_info().rss
            base_rss = getattr(self, "_baseline_rss", 0) or rss_now
            delta_rss_bytes = max(0, rss_now - base_rss)
            num_v = _infer_num_vars(self)
            est_series_bytes = len(self.coeffs) * 72 + total * (96 + num_v * 8)
            used_gb = max(delta_rss_bytes, est_series_bytes) / (1024**3)
            if used_gb > self.max_mem_gb:
                raise MemoryError(
                    f"PolySeries exceeded max_mem_gb cap "
                    f"({used_gb:.4f} GB > {self.max_mem_gb} GB). "
                    "Increase max_mem_gb or reduce order (set max_mem_gb=0.0 "
                    "to disable)."
                )

        if self.min_free_gb > 0:
            free_gb = psutil.virtual_memory().available / (1024**3)
            if free_gb < self.min_free_gb:
                raise MemoryError(
                    f"PolySeries aborted: available system RAM "
                    f"({free_gb:.2f} GB) is below min_free_gb "
                    f"({self.min_free_gb} GB). Close other apps or lower "
                    "min_free_gb (set to 0.0 to disable)."
                )

    def prune_tol(self, tol: float = 1e-12) -> None:
        """Drop monomial entries with absolute coefficient below `tol`.

        Args:
            tol (float, optional): Numerical cutoff threshold. Defaults to
                `1e-12`.
        """
        for n in range(self.order + 1):
            c = self.coeffs[n]
            to_del = [
                k
                for k, v in c.items()
                if (v == 0 if isinstance(v, int) else abs(v) < tol)
            ]
            for k in to_del:
                del c[k]

    # ------------------------------------------------------------------
    # Arithmetic
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_binary_arity(s1: "PolySeries", s2: "PolySeries") -> None:
        """Verify that `s1` and `s2` use matching exponent-tuple lengths.

        Args:
            s1 (PolySeries): Left operand.
            s2 (PolySeries): Right operand.

        Raises:
            ValueError: If `s1` and `s2` have incompatible exponent arities.
        """
        a1: int | None = None
        for c in s1.coeffs:
            if c:
                a1 = len(next(iter(c)))
                break
        if a1 is None and s1.fugacities is not None:
            a1 = len(s1.fugacities)

        a2: int | None = None
        for c in s2.coeffs:
            if c:
                a2 = len(next(iter(c)))
                break
        if a2 is None and s2.fugacities is not None:
            a2 = len(s2.fugacities)

        if a1 is not None and a2 is not None and a1 != a2:
            raise ValueError(
                f"Incompatible PolySeries exponent tuple arities: "
                f"{a1} vs {a2}."
            )

    def __add__(self, other: "PolySeries") -> "PolySeries":
        """Add two polynomial series order-by-order up to `min` order.

        Args:
            other (PolySeries): Summand polynomial series.

        Returns:
            PolySeries: Sum series truncated to `min(self.order, other.order)`.

        Raises:
            ValueError: If `self` and `other` have mismatched exponent arities.
        """
        if not isinstance(other, PolySeries):
            return NotImplemented
        self._validate_binary_arity(self, other)
        out_order = min(self.order, other.order)
        max_n1 = min(out_order, len(self.coeffs) - 1)
        max_n2 = min(out_order, len(other.coeffs) - 1)
        res = [
            self.coeffs[n].copy() if n <= max_n1 else {}
            for n in range(out_order + 1)
        ]
        exp_len: int | None = None
        for d in res:
            if d:
                exp_len = len(next(iter(d)))
                break
        for n in range(max_n2 + 1):
            for k, v in other.coeffs[n].items():
                if exp_len is None:
                    exp_len = len(k)
                elif len(k) != exp_len:
                    raise ValueError(
                        f"Incompatible PolySeries exponent tuple arities: "
                        f"{exp_len} vs {len(k)}."
                    )
                res[n][k] = res[n].get(k, 0) + v
        fugs = self.fugacities or getattr(other, "fugacities", None)
        out = PolySeries(
            res,
            out_order,
            self.min_free_gb,
            self.max_terms,
            fugacities=fugs,
            max_mem_gb=self.max_mem_gb,
        )
        self._copy_limits_to(out, other)
        out.prune_tol()
        out.check_memory()
        return out

    def __neg__(self) -> "PolySeries":
        """Negate all series coefficients.

        Returns:
            PolySeries: Additive inverse `-self`.
        """
        res = [
            {k: -v for k, v in self.coeffs[n].items()}
            if n < len(self.coeffs)
            else {}
            for n in range(self.order + 1)
        ]
        out = PolySeries(
            res,
            self.order,
            self.min_free_gb,
            self.max_terms,
            fugacities=self.fugacities,
            max_mem_gb=self.max_mem_gb,
        )
        return self._copy_limits_to(out)

    def __sub__(self, other: "PolySeries") -> "PolySeries":
        """Subtract two polynomial series order-by-order.

        Args:
            other (PolySeries): Subtrahend polynomial series.

        Returns:
            PolySeries: Difference series `self - other`.
        """
        return self + (-other)

    def __rmul__(self, other: int | float | complex) -> "PolySeries":
        """Multiply polynomial series by a scalar from the left.

        Args:
            other (int | float | complex): Scalar multiplier.

        Returns:
            PolySeries: Scaled polynomial series, or `NotImplemented` if
                `other` is non-numeric.
        """
        if isinstance(other, (int, float, complex)) and not isinstance(
            other, bool
        ):
            if other == 0:
                s = PolySeries.zero(
                    self.order,
                    self.min_free_gb,
                    self.max_terms,
                    max_mem_gb=self.max_mem_gb,
                )
                s.fugacities = self.fugacities
                return self._copy_limits_to(s)
            res = [
                {k: other * v for k, v in self.coeffs[n].items()}
                if n < len(self.coeffs)
                else {}
                for n in range(self.order + 1)
            ]
            out = PolySeries(
                res,
                self.order,
                self.min_free_gb,
                self.max_terms,
                fugacities=self.fugacities,
                max_mem_gb=self.max_mem_gb,
            )
            self._copy_limits_to(out)
            out.prune_tol()
            return out
        return NotImplemented

    def __mul__(
        self, other: "PolySeries | int | float | complex"
    ) -> "PolySeries":
        """Compute Cauchy product of two polynomial series or scalar product.

        Args:
            other (PolySeries | int | float | complex): Right-hand series or
                numeric scalar factor.

        Returns:
            PolySeries: Truncated product series up to
            `min(self.order, other.order)`.

        Raises:
            ValueError: If `self` and `other` have mismatched exponent arities.
        """
        if isinstance(other, (int, float, complex)) and not isinstance(
            other, bool
        ):
            return self.__rmul__(other)
        if not isinstance(other, PolySeries):
            return NotImplemented
        self._validate_binary_arity(self, other)
        out_order = min(self.order, other.order)
        max_n1 = min(out_order, len(self.coeffs) - 1)
        max_len2 = len(other.coeffs) - 1
        _add = operator.add
        res = [defaultdict(int) for _ in range(out_order + 1)]
        for n1 in range(max_n1 + 1):
            c1 = self.coeffs[n1]
            if not c1:
                continue
            lim_n2 = min(out_order - n1, max_len2)
            for n2 in range(lim_n2 + 1):
                c2 = other.coeffs[n2]
                if not c2:
                    continue
                tgt = res[n1 + n2]
                for k1, v1 in c1.items():
                    len_k1 = len(k1)
                    for k2, v2 in c2.items():
                        if len(k2) != len_k1:
                            raise ValueError(
                                f"Incompatible PolySeries exponent tuple "
                                f"arities: {len_k1} vs {len(k2)}."
                            )
                        key = tuple(map(_add, k1, k2))
                        tgt[key] += v1 * v2
        res_dicts = [dict(c) for c in res]
        fugs = self.fugacities or getattr(other, "fugacities", None)
        out = PolySeries(
            res_dicts,
            out_order,
            self.min_free_gb,
            self.max_terms,
            fugacities=fugs,
            max_mem_gb=self.max_mem_gb,
        )
        self._copy_limits_to(out, other)
        out.prune_tol()
        out.check_memory()
        return out

    # ------------------------------------------------------------------
    # Integration (constant-term extraction)
    # ------------------------------------------------------------------

    def _resolve_var_indices(
        self,
        var_indices: Any,
    ) -> list[int]:
        """Resolve integer indices or symbol names to zero-based axis indices.

        Args:
            var_indices (Any): `None`, integer index, symbol/string, or
                sequence of indices/symbols/strings.

        Returns:
            list[int]: Zero-based variable axis positions.

        Raises:
            ValueError: If symbol names are provided when `self.fugacities` is
                unset or if a symbol is not in `self.fugacities`.
        """
        num_v = _infer_num_vars(self)
        if var_indices is None:
            return list(range(num_v))
        if isinstance(var_indices, bool):
            raise TypeError("var_indices must not be a bool.")
        if isinstance(var_indices, int):
            if var_indices < 0 or var_indices >= num_v:
                raise ValueError(
                    f"Variable index {var_indices} out of range for "
                    f"PolySeries with {num_v} variable(s)."
                )
            return [var_indices]
        if isinstance(var_indices, str):
            items: list[Any] = [
                tok.strip()
                for tok in re.split(r"[,\s]+", var_indices)
                if tok.strip()
            ]
        elif isinstance(var_indices, sp.Symbol):
            items = [var_indices]
        else:
            items = list(var_indices)

        resolved: list[int] = []
        name_map = (
            {
                (v.name if isinstance(v, sp.Symbol) else str(v)): idx
                for idx, v in enumerate(self.fugacities)
            }
            if self.fugacities
            else {}
        )
        for item in items:
            if isinstance(item, bool):
                raise TypeError("Variable index entry must not be a bool.")
            if isinstance(item, int):
                if item < 0 or item >= num_v:
                    raise ValueError(
                        f"Variable index {item} out of range for PolySeries "
                        f"with {num_v} variable(s)."
                    )
                resolved.append(item)
            else:
                name = item.name if isinstance(item, sp.Symbol) else str(item)
                if name in name_map:
                    idx_r = name_map[name]
                    if idx_r < 0 or idx_r >= num_v:
                        raise ValueError(
                            f"Resolved variable index {idx_r} out of range "
                            f"for PolySeries with {num_v} variable(s)."
                        )
                    resolved.append(idx_r)
                else:
                    raise ValueError(
                        f"Cannot resolve fugacity {item!r} against "
                        f"PolySeries.fugacities={self.fugacities}."
                    )
        return resolved

    def integrate_vars(
        self,
        var_indices: (
            list[int | sp.Symbol | str]
            | tuple[int | sp.Symbol | str, ...]
            | set[int | sp.Symbol | str]
            | int
            | sp.Symbol
            | str
            | None
        ) = None,
    ) -> "PolySeries":
        """Project onto the constant term `x_i^0` for given variable axes.

        Extracts the unit-circle contour residue
        oint prod_i dx_i / (2 pi i x_i) with respect to the specified
        variable axes.

        Args:
            var_indices (Any, optional): Zero-based positions in the exponent
                tuple, or fugacity symbols/names (when `self.fugacities` is
                set), to integrate out. If `None`, integrates out all fugacity
                variables. Defaults to `None`.

        Returns:
            PolySeries: Filtered series retaining only monomials with zero
                exponents on the integrated axes.
        """
        idx_list = self._resolve_var_indices(var_indices)
        if not idx_list:
            return self
        res = []
        for c in self.coeffs:
            res.append(
                {k: v for k, v in c.items() if all(k[i] == 0 for i in idx_list)}
            )
        out = PolySeries(
            res,
            self.order,
            self.min_free_gb,
            self.max_terms,
            fugacities=self.fugacities,
            max_mem_gb=self.max_mem_gb,
        )
        self._copy_limits_to(out)
        out.check_memory()
        return out

    def get_constant_term_series(self) -> list[int | float | complex]:
        """Extract the scalar constant term at `x^0` per `t^n`.

        Returns:
            list[int | float | complex]: Coefficient of `x^0` at each degree
                `n in {0, ..., order}`. Near-integer floats are cast to `int`.
        """
        zero_key = None
        for c in self.coeffs:
            if c:
                zero_key = tuple([0] * len(next(iter(c))))
                break
        if zero_key is None:
            return [0] * (self.order + 1)
        out: list[int | float | complex] = []
        for c in self.coeffs:
            val = c.get(zero_key, 0)
            if isinstance(val, complex) and abs(val.imag) < 1e-9:
                val = val.real
            if isinstance(val, float) and abs(val - round(val)) < 1e-9:
                val = int(round(val))
            out.append(val)
        return out

    # ------------------------------------------------------------------
    # Plethystic Exponential (fast, coefficient-level)
    # ------------------------------------------------------------------

    @classmethod
    def _plethystic_exp(
        cls, expr: "PolySeries", order: int, num_vars: int
    ) -> "PolySeries":
        """Compute `PE[expr]` via product expansion or Newton--Girard.

        When all coefficients in `expr` are exact or near-exact integers,
        preserves arbitrary-precision Python `int` arithmetic across both the
        product recurrence (`sum |m| <= 2000`) and the scaled Newton--Girard
        recurrence. Falls back to float/complex recurrence for fractional or
        complex weights.

        Args:
            expr (PolySeries): Input series with zero constant term.
            order (int): Truncation order in `t`.
            num_vars (int): Number of fugacity variables in exponent tuples.

        Returns:
            PolySeries: Bosonic Plethystic Exponential truncated to `order`.

        Raises:
            ValueError: If `expr` has a non-zero constant term at `t^0`.
        """
        if order < 0:
            raise ValueError(f"order must be non-negative, got {order}.")
        if expr.coeffs and any(
            (v != 0 if isinstance(v, int) else abs(v) > 1e-12)
            for v in expr.coeffs[0].values()
        ):
            raise ValueError(
                "Plethystic exponential requires zero constant term "
                "f(0; z) = 0."
            )
        _add = operator.add
        all_int = True
        int_terms: list[tuple[int, tuple[int, ...], int]] = []
        max_step_n = min(order, expr.order, len(expr.coeffs) - 1)
        for d in range(1, max_step_n + 1):
            c_f = expr.coeffs[d]
            if not c_f:
                continue
            for p, coeff in c_f.items():
                if isinstance(coeff, int):
                    m = coeff
                else:
                    c_re = (
                        coeff.real
                        if isinstance(coeff, complex)
                        else float(coeff)
                    )
                    c_im = coeff.imag if isinstance(coeff, complex) else 0.0
                    if abs(c_im) > 1e-9 or abs(c_re - round(c_re)) > 1e-9:
                        all_int = False
                        break
                    m = int(round(c_re))
                if m != 0:
                    int_terms.append((d, p, m))
            if not all_int:
                break

        zero_key = tuple([0] * num_vars)
        # Crossover heuristic: direct factor multiplication/division takes
        # O(order * sum|m|) dictionary updates, beating the O(order^2 * |S|)
        # scaled Newton--Girard divisor convolution below ~2000 linear factors.
        if all_int and sum(abs(m) for _, _, m in int_terms) <= 2000:
            a_coeffs: list[dict[tuple[int, ...], Any]] = [
                {} for _ in range(order + 1)
            ]
            a_coeffs[0][zero_key] = 1
            for d, p, m in int_terms:
                if m > 0:
                    for _ in range(m):
                        for n in range(d, order + 1):
                            src = a_coeffs[n - d]
                            if not src:
                                continue
                            tgt = a_coeffs[n]
                            for p_a, c_a in src.items():
                                key = tuple(map(_add, p_a, p))
                                nv = tgt.get(key, 0) + c_a
                                if nv == 0:
                                    tgt.pop(key, None)
                                else:
                                    tgt[key] = nv
                else:
                    for _ in range(-m):
                        for n in range(order, d - 1, -1):
                            src = a_coeffs[n - d]
                            if not src:
                                continue
                            tgt = a_coeffs[n]
                            for p_a, c_a in src.items():
                                key = tuple(map(_add, p_a, p))
                                nv = tgt.get(key, 0) - c_a
                                if nv == 0:
                                    tgt.pop(key, None)
                                else:
                                    tgt[key] = nv
            out = cls(
                a_coeffs,
                order,
                expr.min_free_gb,
                expr.max_terms,
                max_mem_gb=expr.max_mem_gb,
            )
            expr._copy_limits_to(out)
            out.prune_tol()
            out.check_memory()
            return out

        if all_int:
            kl_int: list[defaultdict[tuple[int, ...], int]] = [
                defaultdict(int) for _ in range(order + 1)
            ]
            for d, powers, m in int_terms:
                for k in range(1, order // d + 1):
                    kl_int[d * k][tuple(px * k for px in powers)] += d * m
            kl_dicts = [dict(d) for d in kl_int]
            a_int: list[defaultdict[tuple[int, ...], int]] = [
                defaultdict(int) for _ in range(order + 1)
            ]
            a_int[0][zero_key] = 1
            for n in range(1, order + 1):
                tgt_i = a_int[n]
                for k in range(1, n + 1):
                    kl_k, a_nk = kl_dicts[k], a_int[n - k]
                    if not kl_k or not a_nk:
                        continue
                    for p_l, c_kl in kl_k.items():
                        for p_a, c_a in a_nk.items():
                            key = tuple(map(_add, p_l, p_a))
                            tgt_i[key] += c_kl * c_a
                for p in list(tgt_i.keys()):
                    q_n = tgt_i[p] // n
                    if q_n == 0:
                        del tgt_i[p]
                    else:
                        tgt_i[p] = q_n
            out = cls(
                [dict(c) for c in a_int],
                order,
                expr.min_free_gb,
                expr.max_terms,
                max_mem_gb=expr.max_mem_gb,
            )
            expr._copy_limits_to(out)
            out.prune_tol()
            out.check_memory()
            return out

        l_coeffs = [defaultdict(int) for _ in range(order + 1)]
        for n in range(1, max_step_n + 1):
            c_f = expr.coeffs[n]
            if not c_f:
                continue
            for k in range(1, order // n + 1):
                tgt = l_coeffs[n * k]
                for powers, coeff in c_f.items():
                    tgt[tuple(p * k for p in powers)] += coeff / k
        l_coeffs = [dict(d) for d in l_coeffs]

        a_coeffs_f = [defaultdict(int) for _ in range(order + 1)]
        a_coeffs_f[0][zero_key] = 1.0
        for n in range(1, order + 1):
            tgt = a_coeffs_f[n]
            for k in range(1, n + 1):
                l_k, a_nk = l_coeffs[k], a_coeffs_f[n - k]
                if not l_k or not a_nk:
                    continue
                for p_l, c_l in l_k.items():
                    for p_a, c_a in a_nk.items():
                        key = tuple(map(_add, p_l, p_a))
                        tgt[key] += k * c_l * c_a
            for p in list(a_coeffs_f[n].keys()):
                a_coeffs_f[n][p] /= n

        out = cls(
            [dict(c) for c in a_coeffs_f],
            order,
            expr.min_free_gb,
            expr.max_terms,
            max_mem_gb=expr.max_mem_gb,
        )
        expr._copy_limits_to(out)
        out.prune_tol()
        out.check_memory()
        return out

    # ------------------------------------------------------------------
    # Conversion helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_log_constant_term(
        expr: "PolySeries", op_name: str, *, warn: bool = True
    ) -> list[dict[tuple[int, ...], Any]]:
        """Validate `A_0 != 0` and normalize `A_0 != 1` for `PL` / `PLF`.

        Args:
            expr (PolySeries): Input series for logarithmic inversion.
            op_name (str): Operation label (`"PL"` or `"PLF"`).
            warn (bool, optional): Whether to emit an `MqtoolsWarning` when
                normalizing a non-unit scalar constant term. Defaults to `True`.

        Returns:
            list[dict[tuple[int, ...], Any]]: Normalized coefficient dicts.

        Raises:
            ValueError: If the `t^0` term vanishes or depends on fugacities.
        """
        c0_dict = expr.coeffs[0] if expr.coeffs else {}
        non_zero = [
            (k, v)
            for k, v in c0_dict.items()
            if (v != 0 if isinstance(v, int) else abs(v) > 1e-12)
        ]
        if not non_zero:
            raise ValueError(
                f"PolySeries starts with 0. {op_name} is undefined "
                "(requires a non-zero constant term)."
            )
        if len(non_zero) > 1 or any(p != 0 for p in non_zero[0][0]):
            raise ValueError(
                f"{op_name} requires a fugacity-independent scalar constant "
                f"term at t^0, got {c0_dict!r}."
            )
        c0_val = non_zero[0][1]
        is_one = (
            c0_val == 1
            if isinstance(c0_val, int)
            else abs(c0_val - 1.0) <= 1e-12
        )
        if is_one:
            return expr.coeffs
        from mqtools.utils import _emit_user_warning

        _emit_user_warning(
            f"PolySeries theoretically must start with 1 for a valid "
            f"{op_name}, but got {c0_val}. Normalizing all terms by {c0_val}.",
            warn=warn,
            stacklevel=3,
        )
        norm_coeffs: list[dict[tuple[int, ...], Any]] = []
        for d in expr.coeffs:
            nd: dict[tuple[int, ...], Any] = {}
            for k, v in d.items():
                if (
                    isinstance(v, int)
                    and isinstance(c0_val, int)
                    and v % c0_val == 0
                ):
                    nd[k] = v // c0_val
                else:
                    nd[k] = v / c0_val
            norm_coeffs.append(nd)
        return norm_coeffs

    @classmethod
    def _plethystic_log(
        cls, expr: "PolySeries", order: int, *, warn: bool = True
    ) -> "PolySeries":
        """Invert `_plethystic_exp` via logarithmic recurrence and Mobius sum.

        From the recurrence n A_n = sum_{k=1}^n k L_k A_{n-k} with A_0 = 1,
        solves for (n L_n) = n A_n - sum_{k=1}^{n-1} (k L_k) A_{n-k} and
        applies Mobius inversion
        p_n(x) = (1 / n) sum_{k | n} mu(k) ((n / k) L_{n/k}(x^k)).

        Args:
            expr (PolySeries): Input series with unit constant term `A_0 = 1`.
            order (int): Truncation order in `t`.
            warn (bool, optional): Emit an `MqtoolsWarning` when normalizing a
                non-unit scalar constant term. Defaults to `True`.

        Returns:
            PolySeries: Bosonic Plethystic Logarithm series `PL[expr]`.

        Raises:
            ValueError: If `order` is negative or exceeds `expr.order`.
        """
        if order < 0:
            raise ValueError(f"order must be non-negative, got {order}.")
        if order > expr.order:
            raise ValueError(
                f"Cannot compute plethystic logarithm to order {order} "
                f"exceeding PolySeries truncation order {expr.order}."
            )
        _add = operator.add
        a_coeffs = cls._normalize_log_constant_term(expr, "PL", warn=warn)
        max_in = min(order, expr.order, len(a_coeffs) - 1)
        all_int = all(
            isinstance(v, int)
            for n_i in range(max_in + 1)
            for v in a_coeffs[n_i].values()
        )
        nl_coeffs: list[defaultdict[tuple[int, ...], Any]] = [
            defaultdict(int) for _ in range(order + 1)
        ]
        for n in range(1, order + 1):
            if n <= max_in:
                for p_a, c_a in a_coeffs[n].items():
                    nl_coeffs[n][p_a] += n * c_a
            for k in range(1, n):
                if n - k > max_in:
                    continue
                for p_l, c_nl in nl_coeffs[k].items():
                    for p_a, c_a in a_coeffs[n - k].items():
                        key = tuple(map(_add, p_l, p_a))
                        nl_coeffs[n][key] -= c_nl * c_a

        pl_coeffs: list[defaultdict[tuple[int, ...], Any]] = [
            defaultdict(int) for _ in range(order + 1)
        ]
        for n in range(1, order + 1):
            tgt = pl_coeffs[n]
            for k in range(1, n + 1):
                if n % k == 0:
                    mu_k = int(mobius(k))
                    if mu_k == 0:
                        continue
                    nl_m = nl_coeffs[n // k]
                    if not nl_m:
                        continue
                    for powers, coeff in nl_m.items():
                        tgt[tuple(p * k for p in powers)] += mu_k * coeff
            for p in list(tgt.keys()):
                val = tgt[p]
                if all_int and isinstance(val, int) and val % n == 0:
                    q_n = val // n
                    if q_n == 0:
                        del tgt[p]
                    else:
                        tgt[p] = q_n
                else:
                    tgt[p] = val / n

        out = cls(
            [dict(c) for c in pl_coeffs],
            order,
            expr.min_free_gb,
            expr.max_terms,
            max_mem_gb=expr.max_mem_gb,
        )
        expr._copy_limits_to(out)
        out.prune_tol()
        out.check_memory()
        return out

    @classmethod
    def _fermionic_exp(
        cls, expr: "PolySeries", order: int, num_vars: int
    ) -> "PolySeries":
        """Compute fermionic Plethystic Exponential `PEF[expr]`.

        Weights each `k`-th Adams image by `(-1)^(k+1)` prior to applying the
        Newton--Girard recurrence, preserving exact `int` coefficients when all
        input weights are integers.

        Args:
            expr (PolySeries): Input series with zero constant term.
            order (int): Truncation order in `t`.
            num_vars (int): Number of fugacity variables in exponent tuples.

        Returns:
            PolySeries: Fermionic Plethystic Exponential truncated to `order`.

        Raises:
            ValueError: If `expr` has a non-zero constant term at `t^0`.
        """
        if order < 0:
            raise ValueError(f"order must be non-negative, got {order}.")
        if expr.coeffs and any(
            (v != 0 if isinstance(v, int) else abs(v) > 1e-12)
            for v in expr.coeffs[0].values()
        ):
            raise ValueError(
                "Plethystic exponential requires zero constant term "
                "f(0; z) = 0."
            )
        _add = operator.add
        max_in = min(order, expr.order, len(expr.coeffs) - 1)
        all_int = all(
            isinstance(v, int)
            for n_i in range(1, max_in + 1)
            for v in expr.coeffs[n_i].values()
        )
        zero_key = tuple([0] * num_vars)
        if all_int:
            kl_int: list[defaultdict[tuple[int, ...], int]] = [
                defaultdict(int) for _ in range(order + 1)
            ]
            for n in range(1, max_in + 1):
                c_f = expr.coeffs[n]
                if not c_f:
                    continue
                for k in range(1, order // n + 1):
                    sgn = 1 if k % 2 == 1 else -1
                    tgt_kl = kl_int[n * k]
                    for powers, coeff in c_f.items():
                        tgt_kl[tuple(p * k for p in powers)] += sgn * n * coeff
            kl_dicts = [dict(d) for d in kl_int]
            a_int: list[defaultdict[tuple[int, ...], int]] = [
                defaultdict(int) for _ in range(order + 1)
            ]
            a_int[0][zero_key] = 1
            for n in range(1, order + 1):
                tgt_a = a_int[n]
                for k in range(1, n + 1):
                    kl_k, a_nk = kl_dicts[k], a_int[n - k]
                    if not kl_k or not a_nk:
                        continue
                    for p_l, c_kl in kl_k.items():
                        for p_a, c_a in a_nk.items():
                            key = tuple(map(_add, p_l, p_a))
                            tgt_a[key] += c_kl * c_a
                for p in list(tgt_a.keys()):
                    q_n = tgt_a[p] // n
                    if q_n == 0:
                        del tgt_a[p]
                    else:
                        tgt_a[p] = q_n
            out = cls(
                [dict(c) for c in a_int],
                order,
                expr.min_free_gb,
                expr.max_terms,
                max_mem_gb=expr.max_mem_gb,
            )
            expr._copy_limits_to(out)
            out.prune_tol()
            out.check_memory()
            return out

        l_coeffs = [defaultdict(int) for _ in range(order + 1)]
        for n in range(1, max_in + 1):
            c_f = expr.coeffs[n]
            if not c_f:
                continue
            for k in range(1, order // n + 1):
                sign = (-1) ** (k + 1)
                tgt = l_coeffs[n * k]
                for powers, coeff in c_f.items():
                    tgt[tuple(p * k for p in powers)] += sign * coeff / k
        l_coeffs = [dict(d) for d in l_coeffs]

        a_coeffs = [defaultdict(int) for _ in range(order + 1)]
        a_coeffs[0][zero_key] = 1.0
        for n in range(1, order + 1):
            tgt = a_coeffs[n]
            for k in range(1, n + 1):
                l_k, a_nk = l_coeffs[k], a_coeffs[n - k]
                if not l_k or not a_nk:
                    continue
                for p_l, c_l in l_k.items():
                    for p_a, c_a in a_nk.items():
                        key = tuple(map(_add, p_l, p_a))
                        tgt[key] += k * c_l * c_a
            for p in list(a_coeffs[n].keys()):
                a_coeffs[n][p] /= n
        out = cls(
            [dict(c) for c in a_coeffs],
            order,
            expr.min_free_gb,
            expr.max_terms,
            max_mem_gb=expr.max_mem_gb,
        )
        expr._copy_limits_to(out)
        out.prune_tol()
        out.check_memory()
        return out

    @classmethod
    def _fermionic_log(
        cls, expr: "PolySeries", order: int, *, warn: bool = True
    ) -> "PolySeries":
        """Invert `_fermionic_exp` via logarithmic recurrence and `h(k)` sum.

        Solves for (n L_n) = n A_n - sum_{k=1}^{n-1} (k L_k) A_{n-k} and
        applies Dirichlet inversion
        p_n(x) = (1 / n) sum_{k | n} h(k) ((n / k) L_{n/k}(x^k)), where
        `h(2^a m) = mu(m)` for `a = 0` and `2^(a - 1) mu(m)` for `a >= 1`
        (`m` odd).

        Args:
            expr (PolySeries): Input series with unit constant term `A_0 = 1`.
            order (int): Truncation order in `t`.
            warn (bool, optional): Emit an `MqtoolsWarning` when normalizing a
                non-unit scalar constant term. Defaults to `True`.

        Returns:
            PolySeries: Fermionic Plethystic Logarithm series `PLF[expr]`.

        Raises:
            ValueError: If `order` is negative or exceeds `expr.order`.
        """
        if order < 0:
            raise ValueError(f"order must be non-negative, got {order}.")
        if order > expr.order:
            raise ValueError(
                f"Cannot compute fermionic plethystic logarithm to order "
                f"{order} exceeding PolySeries truncation order {expr.order}."
            )
        _add = operator.add
        a_coeffs = cls._normalize_log_constant_term(expr, "PLF", warn=warn)
        max_in = min(order, expr.order, len(a_coeffs) - 1)
        all_int = all(
            isinstance(v, int)
            for n_i in range(max_in + 1)
            for v in a_coeffs[n_i].values()
        )
        nl_coeffs: list[defaultdict[tuple[int, ...], Any]] = [
            defaultdict(int) for _ in range(order + 1)
        ]
        for n in range(1, order + 1):
            if n <= max_in:
                for p_a, c_a in a_coeffs[n].items():
                    nl_coeffs[n][p_a] += n * c_a
            for k in range(1, n):
                if n - k > max_in:
                    continue
                for p_l, c_nl in nl_coeffs[k].items():
                    for p_a, c_a in a_coeffs[n - k].items():
                        key = tuple(map(_add, p_l, p_a))
                        nl_coeffs[n][key] -= c_nl * c_a

        plf_coeffs: list[defaultdict[tuple[int, ...], Any]] = [
            defaultdict(int) for _ in range(order + 1)
        ]
        for n in range(1, order + 1):
            tgt = plf_coeffs[n]
            for k in range(1, n + 1):
                if n % k == 0:
                    hk = _fermionic_mobius(k)
                    if hk == 0:
                        continue
                    nl_m = nl_coeffs[n // k]
                    if not nl_m:
                        continue
                    for powers, coeff in nl_m.items():
                        tgt[tuple(p * k for p in powers)] += hk * coeff
            for p in list(tgt.keys()):
                val = tgt[p]
                if all_int and isinstance(val, int) and val % n == 0:
                    q_n = val // n
                    if q_n == 0:
                        del tgt[p]
                    else:
                        tgt[p] = q_n
                else:
                    tgt[p] = val / n

        out = cls(
            [dict(c) for c in plf_coeffs],
            order,
            expr.min_free_gb,
            expr.max_terms,
            max_mem_gb=expr.max_mem_gb,
        )
        expr._copy_limits_to(out)
        out.prune_tol()
        out.check_memory()
        return out

    def pe(self, order: int | None = None) -> "PolySeries":
        """Evaluate the bosonic Plethystic Exponential `PE[self]`.

        Args:
            order (int | None, optional): Truncation order in `t`. Defaults
                to `self.order`.

        Returns:
            PolySeries: Truncated bosonic Plethystic Exponential.
        """
        eff_order = self.order if order is None else int(order)
        res = self._plethystic_exp(self, eff_order, _infer_num_vars(self))
        res.fugacities = self.fugacities
        return res

    def pl(
        self, order: int | None = None, *, warn: bool = True
    ) -> "PolySeries":
        """Evaluate the bosonic Plethystic Logarithm `PL[self]`.

        Args:
            order (int | None, optional): Truncation order in `t`. Defaults
                to `self.order`.
            warn (bool, optional): Emit an `MqtoolsWarning` when normalizing a
                non-unit scalar constant term. Defaults to `True`.

        Returns:
            PolySeries: Truncated bosonic Plethystic Logarithm.
        """
        eff_order = self.order if order is None else int(order)
        res = self._plethystic_log(self, eff_order, warn=warn)
        res.fugacities = self.fugacities
        return res

    def pef(self, order: int | None = None) -> "PolySeries":
        """Evaluate the fermionic Plethystic Exponential `PEF[self]`.

        Args:
            order (int | None, optional): Truncation order in `t`. Defaults
                to `self.order`.

        Returns:
            PolySeries: Truncated fermionic Plethystic Exponential.
        """
        eff_order = self.order if order is None else int(order)
        res = self._fermionic_exp(self, eff_order, _infer_num_vars(self))
        res.fugacities = self.fugacities
        return res

    def plf(
        self, order: int | None = None, *, warn: bool = True
    ) -> "PolySeries":
        """Evaluate the fermionic Plethystic Logarithm `PLF[self]`.

        Args:
            order (int | None, optional): Truncation order in `t`. Defaults
                to `self.order`.
            warn (bool, optional): Emit an `MqtoolsWarning` when normalizing a
                non-unit scalar constant term. Defaults to `True`.

        Returns:
            PolySeries: Truncated fermionic Plethystic Logarithm.
        """
        eff_order = self.order if order is None else int(order)
        res = self._fermionic_log(self, eff_order, warn=warn)
        res.fugacities = self.fugacities
        return res

    def __eq__(self, other: object) -> bool:
        """Check equality of two `PolySeries` up to numerical tolerance.

        Args:
            other (object): Another `PolySeries` instance.

        Returns:
            bool: True if orders and all non-zero monomial coefficients match.
        """
        if not isinstance(other, PolySeries):
            return False
        if self.order != other.order:
            return False
        for d1, d2 in zip(self.coeffs, other.coeffs, strict=False):
            keys = set(d1.keys()) | set(d2.keys())
            for k in keys:
                if abs(d1.get(k, 0.0) - d2.get(k, 0.0)) > 1e-9:
                    return False
        return True

    # ------------------------------------------------------------------
    # Conversion helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_sympy(
        cls,
        expr,
        fugacities,
        t_power: int = 1,
        num_vars: int | None = None,
        order: int = 10,
        min_free_gb: float = 0.0,
        max_terms: int = 10_000_000,
        max_mem_gb: float = 0.0,
    ):
        """Place a Sympy polynomial as the coefficient of `t^t_power`.

        Places *expr* (in *fugacities*) into the series.

        Args:
            expr (sp.Expr | SeriesResult): Symbolic polynomial expression.
            fugacities (Sequence[sp.Symbol | str] | sp.Symbol | str): Ordered
                fugacity variables indexing the exponent tuples.
            t_power (int, optional): Grading degree `k` for `t^k`. Defaults
                to `1`.
            num_vars (int | None, optional): Total number of fugacity
                variables. Defaults to `len(fugacities)`.
            order (int, optional): Series truncation order. Defaults to 10.
            min_free_gb (float, optional): Minimum free RAM threshold in GB.
                Defaults to 0.0.
            max_terms (int, optional): Maximum monomial count across all orders.
                Defaults to 10_000_000.
            max_mem_gb (float, optional): Maximum memory allocation cap in GB.
                Defaults to 0.0.

        Returns:
            PolySeries: Sparse polynomial power series with `expr` at `t_power`.

        Raises:
            TypeError: If `t_power` or `order` is not an integer.
            ValueError: If `t_power < 0`, `order < 0`, `expr` contains symbols
                outside `fugacities`, or `expr` has non-integer exponents.
        """
        if isinstance(t_power, bool) or not isinstance(t_power, int):
            raise TypeError(
                f"t_power must be an int, got {type(t_power).__name__}."
            )
        if t_power < 0:
            raise ValueError(f"t_power must be non-negative, got {t_power}.")
        if isinstance(order, bool) or not isinstance(order, int):
            raise TypeError(
                f"order must be an int, got {type(order).__name__}."
            )
        if order < 0:
            raise ValueError(f"order must be non-negative, got {order}.")
        if isinstance(fugacities, str):
            norm_fugs = [
                sp.Symbol(tok.strip(), positive=True)
                for tok in re.split(r"[,\s]+", fugacities)
                if tok.strip()
            ]
        elif isinstance(fugacities, sp.Symbol):
            norm_fugs = [fugacities]
        else:
            norm_fugs = [
                sp.Symbol(v, positive=True) if isinstance(v, str) else v
                for v in fugacities
            ]
        raw_expr = (
            expr.expr
            if isinstance(expr, SeriesResult)
            else sp.sympify(expr)
        )
        eff_num_vars = len(norm_fugs) if num_vars is None else int(num_vars)
        if eff_num_vars < len(norm_fugs):
            raise ValueError(
                f"num_vars={eff_num_vars} is smaller than "
                f"len(fugacities)={len(norm_fugs)}."
            )
        s = cls.zero(
            order,
            min_free_gb=min_free_gb,
            max_terms=max_terms,
            max_mem_gb=max_mem_gb,
        )
        s.fugacities = list(norm_fugs)
        if raw_expr == 0:
            return s
        var_to_idx = {v: i for i, v in enumerate(norm_fugs)}
        name_to_idx = {
            (v.name if isinstance(v, sp.Symbol) else str(v)): i
            for i, v in enumerate(norm_fugs)
        }
        c: dict[tuple[int, ...], Any] = {}
        for term in sp.Add.make_args(sp.expand(raw_expr)):
            coeff, mono = term.as_coeff_Mul()
            if coeff.free_symbols:
                raise ValueError(
                    f"Term coefficient {coeff!r} contains unresolved symbols."
                )
            exponents = [0] * eff_num_vars
            for factor in sp.Mul.make_args(mono):
                if factor == 1:
                    continue
                if isinstance(factor, sp.Pow):
                    base, exp = factor.as_base_exp()
                    if base in var_to_idx:
                        v_idx = var_to_idx[base]
                    elif isinstance(base, sp.Symbol) and (
                        base.name in name_to_idx
                    ):
                        v_idx = name_to_idx[base.name]
                    else:
                        raise ValueError(
                            f"Symbol or factor {base!r} in expression is not "
                            f"in fugacities={norm_fugs}."
                        )
                    if not exp.is_Integer:
                        raise ValueError(
                            f"Fugacity {base!r} has non-integer exponent "
                            f"{exp!r}; Laurent exponents must be integers."
                        )
                    exponents[v_idx] = int(exp)
                elif factor in var_to_idx:
                    exponents[var_to_idx[factor]] = 1
                elif isinstance(factor, sp.Symbol) and (
                    factor.name in name_to_idx
                ):
                    exponents[name_to_idx[factor.name]] = 1
                else:
                    raise ValueError(
                        f"Symbol or factor {factor!r} in expression is not "
                        f"in fugacities={norm_fugs}."
                    )
            key = tuple(exponents)
            if coeff.is_Integer:
                c[key] = c.get(key, 0) + int(coeff)
            elif coeff.is_real:
                c[key] = c.get(key, 0.0) + float(coeff)
            else:
                c[key] = c.get(key, 0.0) + complex(coeff)
        if t_power <= order:
            s.coeffs[t_power] = dict(c)
            s.prune_tol()
        s.check_memory()
        return s

    def to_sympy(
        self,
        fugacities: Any = None,
        grading_var: str | sp.Symbol = "t",
    ) -> SeriesResult:
        """Convert this `PolySeries` into a symbolic `SeriesResult`.

        Args:
            fugacities (Sequence[sp.Symbol | str] | str | None, optional):
                Fugacity symbols corresponding to the exponent tuples. If
                `None`, uses `self.fugacities` if available, else `x1, ..., xN`.
            grading_var (str | sp.Symbol, optional): Grading variable `t`.
                Defaults to `"t"`.

        Returns:
            SeriesResult: Symbolic power series representation.
        """
        num_vars = _infer_num_vars(self)
        g_var = (
            grading_var
            if isinstance(grading_var, sp.Symbol)
            else sp.Symbol(str(grading_var), positive=True)
        )
        if fugacities is None:
            if self.fugacities and len(self.fugacities) == num_vars:
                fugs = list(self.fugacities)
            else:
                fugs = [
                    sp.Symbol(f"x{i + 1}", positive=True)
                    for i in range(num_vars)
                ]
        elif isinstance(fugacities, str):
            fugs = _resolve_symbol_list(
                sp.Integer(1),
                fugacities,
                grading_var=g_var,
                expected_rank=num_vars,
                default_prefix=fugacities,
            )
        elif isinstance(fugacities, sp.Symbol):
            fugs = [fugacities]
        else:
            fugs = [
                s
                if isinstance(s, sp.Symbol)
                else sp.Symbol(str(s), positive=True)
                for s in fugacities
            ]

        total_expr = sp.Integer(0)
        for n, c_dict in enumerate(self.coeffs):
            if not c_dict:
                continue
            order_poly = sp.Integer(0)
            for exp_tuple, val in c_dict.items():
                if isinstance(val, int):
                    if val == 0:
                        continue
                    coeff_sym: sp.Expr = sp.Integer(val)
                else:
                    if abs(val) < 1e-12:
                        continue
                    val_real = (
                        val.real if isinstance(val, complex) else float(val)
                    )
                    val_imag = val.imag if isinstance(val, complex) else 0.0
                    if abs(val_real) < 1e-12:
                        re_sym: sp.Expr = sp.Integer(0)
                    elif abs(val_real - round(val_real)) < 1e-9:
                        re_sym = sp.Integer(int(round(val_real)))
                    else:
                        re_sym = sp.nsimplify(
                            val_real, rational=True, tolerance=1e-9
                        )
                    if abs(val_imag) < 1e-9:
                        im_sym: sp.Expr = sp.Integer(0)
                    elif abs(val_imag - round(val_imag)) < 1e-9:
                        im_sym = sp.Integer(int(round(val_imag)))
                    else:
                        im_sym = sp.nsimplify(
                            val_imag, rational=True, tolerance=1e-9
                        )
                    coeff_sym = re_sym + im_sym * sp.I
                    if coeff_sym == 0:
                        continue
                mono = sp.Integer(1)
                for var_sym, p in zip(fugs, exp_tuple, strict=False):
                    if p != 0:
                        mono *= var_sym ** int(p)
                order_poly += coeff_sym * mono
            if order_poly != 0:
                total_expr += sp.expand(order_poly) * (g_var**n)

        return SeriesResult(
            total_expr,
            grading_var=g_var,
            fugacities=fugs,
            order=self.order,
        )

    def to_latex(
        self,
        fugacities: Any = None,
        grading_var: str | sp.Symbol = "t",
    ) -> str:
        """Convert this `PolySeries` to a LaTeX string in ascending powers.

        Args:
            fugacities (Any, optional): Fugacity symbols or prefix string.
                Defaults to `None`.
            grading_var (str | sp.Symbol, optional): Grading variable `t`.
                Defaults to `"t"`.

        Returns:
            str: LaTeX representation ordered by ascending powers of `t`.
        """
        return self.to_sympy(
            fugacities=fugacities, grading_var=grading_var
        ).to_latex()

    def to_mathematica(
        self,
        fugacities: Any = None,
        grading_var: str | sp.Symbol = "t",
    ) -> str:
        """Convert this `PolySeries` to a Mathematica string.

        Args:
            fugacities (Any, optional): Fugacity symbols or prefix string.
                Defaults to `None`.
            grading_var (str | sp.Symbol, optional): Grading variable `t`.
                Defaults to `"t"`.

        Returns:
            str: Mathematica expression string.
        """
        return self.to_sympy(
            fugacities=fugacities, grading_var=grading_var
        ).to_mathematica()

    def __str__(self) -> str:
        """Return ascending-power string representation.

        Returns:
            str: Human-readable series string.
        """
        return str(self.to_sympy())

    def __repr__(self) -> str:
        """Return unambiguous ascending-power representation.

        Returns:
            str: String representation of the converted `SeriesResult`.
        """
        return repr(self.to_sympy())

    def _repr_latex_(self) -> str:
        """Return math-mode LaTeX representation for Jupyter display.

        Returns:
            str: Dollar-delimited LaTeX math string.
        """
        return self.to_sympy()._repr_latex_()


def _parse_str_series(expr_str: str) -> sp.Expr:
    """Parse a string polynomial/series expression with positive symbols.

    Args:
        expr_str (str): Algebraic polynomial or power series string.

    Returns:
        sp.Expr: Parsed SymPy expression with `positive=True` symbols.
    """
    parsed = sp.sympify(expr_str.replace("^", "**"))
    subs_pos = {
        s: sp.Symbol(s.name, positive=True)
        for s in parsed.free_symbols
        if isinstance(s, sp.Symbol)
    }
    return parsed.subs(subs_pos)


@pe.register(str)
def _(
    expr: str,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list | SeriesResult:
    """Evaluate the bosonic Plethystic Exponential of a string expression.

    Args:
        expr (str): Input series string.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | float | None, optional): Truncation degree in `t`.
            Defaults to `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.
        degree (int | float | None, optional): Optional power of `t` to
            multiply `expr` by prior to evaluating `PE`. Defaults to `None`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            `SeriesResult`.
    """
    return pe(
        _parse_str_series(expr),
        variables=variables,
        order=order,
        as_list=as_list,
        fugacities=fugacities,
        degree=degree,
    )


@pl.register(str)
def _(
    expr: str,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> list | SeriesResult:
    """Evaluate the bosonic Plethystic Logarithm of a string expression.

    Args:
        expr (str): Input Hilbert series string with unit constant term.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | float | None, optional): Truncation degree in `t`.
            Defaults to `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.
        warn (bool, optional): If `True`, emit a diagnostic `MqtoolsWarning`
            (`UserWarning`) when `c_0 != 1`. Defaults to `True`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            `SeriesResult`.
    """
    return pl(
        _parse_str_series(expr),
        variables=variables,
        order=order,
        as_list=as_list,
        fugacities=fugacities,
        warn=warn,
    )


@pef.register(str)
def _(
    expr: str,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list | SeriesResult:
    """Evaluate the fermionic Plethystic Exponential of a string expression.

    Args:
        expr (str): Input series string.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | float | None, optional): Truncation degree in `t`.
            Defaults to `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.
        degree (int | float | None, optional): Optional power of `t` to
            multiply `expr` by prior to evaluating `PEF`. Defaults to `None`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            `SeriesResult`.
    """
    return pef(
        _parse_str_series(expr),
        variables=variables,
        order=order,
        as_list=as_list,
        fugacities=fugacities,
        degree=degree,
    )


@plf.register(str)
def _(
    expr: str,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> list | SeriesResult:
    """Evaluate the fermionic Plethystic Logarithm of a string expression.

    Args:
        expr (str): Input series string with unit constant term.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | float | None, optional): Truncation degree in `t`.
            Defaults to `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.
        warn (bool, optional): If `True`, emit a diagnostic `MqtoolsWarning`
            (`UserWarning`) when `c_0 != 1`. Defaults to `True`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            `SeriesResult`.
    """
    return plf(
        _parse_str_series(expr),
        variables=variables,
        order=order,
        as_list=as_list,
        fugacities=fugacities,
        warn=warn,
    )


@pe.register(int)
@pe.register(float)
def _(
    expr: int | float,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list | SeriesResult:
    """Evaluate the bosonic Plethystic Exponential of a numeric scalar.

    Args:
        expr (int | float): Numeric scalar expression (rejecting `bool`).
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | float | None, optional): Truncation degree in `t`.
            Defaults to `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.
        degree (int | float | None, optional): Optional power of `t` to
            multiply `expr` by prior to evaluating `PE`. Defaults to `None`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            `SeriesResult`.

    Raises:
        TypeError: If `expr` is a `bool`.
        ValueError: If `expr` is a non-finite `float` (`nan` or `inf`).
    """
    if isinstance(expr, bool):
        raise TypeError(f"pe not supported for type {type(expr)}")
    if isinstance(expr, float) and not math.isfinite(expr):
        raise ValueError("Plethystic operators require a finite scalar.")
    return pe(
        sp.sympify(expr),
        variables=variables,
        order=order,
        as_list=as_list,
        fugacities=fugacities,
        degree=degree,
    )


@pl.register(int)
@pl.register(float)
def _(
    expr: int | float,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> list | SeriesResult:
    """Evaluate the bosonic Plethystic Logarithm of a numeric scalar.

    Args:
        expr (int | float): Numeric scalar expression (rejecting `bool`).
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | float | None, optional): Truncation degree in `t`.
            Defaults to `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.
        warn (bool, optional): If `True`, emit a diagnostic `MqtoolsWarning`
            (`UserWarning`) when `c_0 != 1`. Defaults to `True`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            `SeriesResult`.

    Raises:
        TypeError: If `expr` is a `bool`.
        ValueError: If `expr` is a non-finite `float` (`nan` or `inf`).
    """
    if isinstance(expr, bool):
        raise TypeError(f"pl not supported for type {type(expr)}")
    if isinstance(expr, float) and not math.isfinite(expr):
        raise ValueError("Plethystic operators require a finite scalar.")
    return pl(
        sp.sympify(expr),
        variables=variables,
        order=order,
        as_list=as_list,
        fugacities=fugacities,
        warn=warn,
    )


@pef.register(int)
@pef.register(float)
def _(
    expr: int | float,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list | SeriesResult:
    """Evaluate the fermionic Plethystic Exponential of a numeric scalar.

    Args:
        expr (int | float): Numeric scalar expression (rejecting `bool`).
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | float | None, optional): Truncation degree in `t`.
            Defaults to `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.
        degree (int | float | None, optional): Optional power of `t` to
            multiply `expr` by prior to evaluating `PEF`. Defaults to `None`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            `SeriesResult`.

    Raises:
        TypeError: If `expr` is a `bool`.
        ValueError: If `expr` is a non-finite `float` (`nan` or `inf`).
    """
    if isinstance(expr, bool):
        raise TypeError(f"pef not supported for type {type(expr)}")
    if isinstance(expr, float) and not math.isfinite(expr):
        raise ValueError("Plethystic operators require a finite scalar.")
    return pef(
        sp.sympify(expr),
        variables=variables,
        order=order,
        as_list=as_list,
        fugacities=fugacities,
        degree=degree,
    )


@plf.register(int)
@plf.register(float)
def _(
    expr: int | float,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> list | SeriesResult:
    """Evaluate the fermionic Plethystic Logarithm of a numeric scalar.

    Args:
        expr (int | float): Numeric scalar expression (rejecting `bool`).
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | float | None, optional): Truncation degree in `t`.
            Defaults to `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.
        warn (bool, optional): If `True`, emit a diagnostic `MqtoolsWarning`
            (`UserWarning`) when `c_0 != 1`. Defaults to `True`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            `SeriesResult`.

    Raises:
        TypeError: If `expr` is a `bool`.
        ValueError: If `expr` is a non-finite `float` (`nan` or `inf`).
    """
    if isinstance(expr, bool):
        raise TypeError(f"plf not supported for type {type(expr)}")
    if isinstance(expr, float) and not math.isfinite(expr):
        raise ValueError("Plethystic operators require a finite scalar.")
    return plf(
        sp.sympify(expr),
        variables=variables,
        order=order,
        as_list=as_list,
        fugacities=fugacities,
        warn=warn,
    )


# ---------------------------------------------------------------------
# PolySeries Dispatch Registration
# ---------------------------------------------------------------------


def _shift_polyseries_degree(
    expr: PolySeries, degree: int | float | None, eff_order: int
) -> PolySeries:
    """Shift a `PolySeries` by `t**degree` when `degree` is provided.

    Args:
        expr (PolySeries): Input `PolySeries`.
        degree (int | float | None): Optional non-negative integer shift.
        eff_order (int): Target truncation order.

    Returns:
        PolySeries: Shifted `PolySeries` (or `expr` when `degree is None`).

    Raises:
        ValueError: If `degree` is negative or non-integer on `PolySeries`.
    """
    if degree is None:
        return expr
    deg_rat = sp.nsimplify(degree, rational=True)
    if not deg_rat.is_Integer or int(deg_rat) < 0:
        raise ValueError(
            "PolySeries plethystic `degree` must be a non-negative integer, "
            f"got {degree!r}."
        )
    d_shift = int(deg_rat)
    if d_shift == 0:
        return expr
    new_ord = max(eff_order, expr.order + d_shift)
    shifted_coeffs: list[dict[tuple[int, ...], Any]] = [
        {} for _ in range(new_ord + 1)
    ]
    for n, c_dict in enumerate(expr.coeffs):
        if n + d_shift <= new_ord and c_dict:
            shifted_coeffs[n + d_shift] = dict(c_dict)
    out = PolySeries(
        shifted_coeffs, new_ord, expr.min_free_gb, expr.max_terms
    )
    out.fugacities = expr.fugacities
    return out


def _finalize_polyseries_dispatch(
    res: PolySeries,
    variables: Any,
    as_list: bool,
    fugacities: Any,
) -> PolySeries | list:
    """Apply optional `fugacities`, `variables`, and `as_list` on `PolySeries`.

    Args:
        res (PolySeries): Evaluated `PolySeries` result.
        variables (Any): Optional grading variable override.
        as_list (bool): If `True`, return the symbolic coefficient list by `t`
            degree.
        fugacities (Any): Optional fugacity symbol override.

    Returns:
        PolySeries | list: `res` when `as_list=False`, else its symbolic
        coefficient list up to `res.order`.
    """
    if fugacities is not None:
        if isinstance(fugacities, str):
            res.fugacities = [
                sp.Symbol(tok.strip(), positive=True)
                for tok in re.split(r"[,\s]+", fugacities)
                if tok.strip()
            ]
        elif isinstance(fugacities, sp.Symbol):
            res.fugacities = [fugacities]
        else:
            res.fugacities = [
                sp.Symbol(v, positive=True) if isinstance(v, str) else v
                for v in fugacities
            ]
    if not as_list:
        if variables is not None:
            v_spec = (
                variables[0]
                if isinstance(variables, (list, tuple)) and variables
                else variables
            )
            _resolve_grading_var(sp.Integer(1), v_spec)
        return res
    g_var: str | sp.Symbol = "t"
    if variables is not None:
        v_spec = (
            variables[0]
            if isinstance(variables, (list, tuple)) and variables
            else variables
        )
        g_var = _resolve_grading_var(sp.Integer(1), v_spec)
    sr = res.to_sympy(fugacities=res.fugacities, grading_var=g_var)
    return sr.to_list(order=res.order)


@pe.register(PolySeries)
def _(
    expr: PolySeries,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> PolySeries | list:
    """Evaluate the bosonic Plethystic Exponential of a `PolySeries`.

    Args:
        expr (PolySeries): Sparse polynomial series with zero constant term.
        variables (Any, optional): Optional grading variable used when
            `as_list=True`. Defaults to `None`.
        order (int | float | None, optional): Truncation order in `t`. Defaults
            to `expr.order`.
        as_list (bool, optional): If `True`, returns the symbolic coefficient
            list up to `order`. Defaults to `False`.
        fugacities (Any, optional): Optional fugacity symbol override attached
            to the returned `PolySeries`. Defaults to `None`.
        degree (int | float | None, optional): Optional non-negative integer
            shift multiplying `expr` by `t**degree` prior to `PE`. Defaults to
            `None`.

    Returns:
        PolySeries | list: Truncated bosonic Plethystic Exponential.
    """
    eff_order = expr.order if order is None else int(order)
    target = _shift_polyseries_degree(expr, degree, eff_order)
    res = target.pe(order=eff_order)
    return _finalize_polyseries_dispatch(res, variables, as_list, fugacities)


@pl.register(PolySeries)
def _(
    expr: PolySeries,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> PolySeries | list:
    """Evaluate the bosonic Plethystic Logarithm of a `PolySeries`.

    Args:
        expr (PolySeries): Sparse polynomial series with unit constant term.
        variables (Any, optional): Optional grading variable used when
            `as_list=True`. Defaults to `None`.
        order (int | float | None, optional): Truncation order in `t`. Defaults
            to `expr.order`.
        as_list (bool, optional): If `True`, returns the symbolic coefficient
            list up to `order`. Defaults to `False`.
        fugacities (Any, optional): Optional fugacity symbol override attached
            to the returned `PolySeries`. Defaults to `None`.
        warn (bool, optional): Emit an `MqtoolsWarning` when normalizing a
            non-unit scalar constant term. Defaults to `True`.

    Returns:
        PolySeries | list: Logarithmic derivative series truncated to `order`.
    """
    eff_order = expr.order if order is None else int(order)
    res = expr.pl(order=eff_order, warn=warn)
    return _finalize_polyseries_dispatch(res, variables, as_list, fugacities)


@pef.register(PolySeries)
def _(
    expr: PolySeries,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> PolySeries | list:
    """Evaluate the fermionic Plethystic Exponential of a `PolySeries`.

    Args:
        expr (PolySeries): Sparse polynomial series with zero constant term.
        variables (Any, optional): Optional grading variable used when
            `as_list=True`. Defaults to `None`.
        order (int | float | None, optional): Truncation order in `t`. Defaults
            to `expr.order`.
        as_list (bool, optional): If `True`, returns the symbolic coefficient
            list up to `order`. Defaults to `False`.
        fugacities (Any, optional): Optional fugacity symbol override attached
            to the returned `PolySeries`. Defaults to `None`.
        degree (int | float | None, optional): Optional non-negative integer
            shift multiplying `expr` by `t**degree` prior to `PEF`. Defaults to
            `None`.

    Returns:
        PolySeries | list: Truncated fermionic Plethystic Exponential.
    """
    eff_order = expr.order if order is None else int(order)
    target = _shift_polyseries_degree(expr, degree, eff_order)
    res = target.pef(order=eff_order)
    return _finalize_polyseries_dispatch(res, variables, as_list, fugacities)


@plf.register(PolySeries)
def _(
    expr: PolySeries,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> PolySeries | list:
    """Evaluate the fermionic Plethystic Logarithm of a `PolySeries`.

    Args:
        expr (PolySeries): Sparse polynomial series with unit constant term.
        variables (Any, optional): Optional grading variable used when
            `as_list=True`. Defaults to `None`.
        order (int | float | None, optional): Truncation order in `t`. Defaults
            to `expr.order`.
        as_list (bool, optional): If `True`, returns the symbolic coefficient
            list up to `order`. Defaults to `False`.
        fugacities (Any, optional): Optional fugacity symbol override attached
            to the returned `PolySeries`. Defaults to `None`.
        warn (bool, optional): Emit an `MqtoolsWarning` when normalizing a
            non-unit scalar constant term. Defaults to `True`.

    Returns:
        PolySeries | list: Logarithmic derivative series truncated to `order`.
    """
    eff_order = expr.order if order is None else int(order)
    res = expr.plf(order=eff_order, warn=warn)
    return _finalize_polyseries_dispatch(res, variables, as_list, fugacities)
