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
) -> tuple[sp.Expr, sp.Symbol, int, list[sp.Symbol]]:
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
            automatically multiplies a non-zero `t`-independent character by
            `t^1`. Defaults to `False`.

    Returns:
        tuple[sp.Expr, sp.Symbol, int, list[sp.Symbol]]: Resolved tuple
            `(raw_expr, main_var, eff_order, fugacs)`.
    """
    raw_expr = expr.expr if isinstance(expr, SeriesResult) else expr
    if order is None:
        eff_order = (
            int(expr.order)
            if isinstance(expr, SeriesResult) and expr.order is not None
            else 10
        )
    else:
        eff_order = int(order)

    if variables is None:
        main_var = _resolve_grading_var(expr, None)
    elif isinstance(variables, (list, tuple)):
        main_var = _resolve_grading_var(expr, variables[0])
    else:
        main_var = _resolve_grading_var(expr, variables)

    if fugacities is not None:
        fugacs = _resolve_symbol_list(expr, fugacities, main_var)
    elif isinstance(expr, SeriesResult) and expr.fugacities:
        fugacs = _resolve_symbol_list(expr, list(expr.fugacities), main_var)
    else:
        fugacs = list(raw_expr.free_symbols - {main_var})

    if degree is not None:
        exp_rat = sp.nsimplify(degree, rational=True)
        raw_expr = sp.expand(raw_expr * (main_var**exp_rat))
    elif auto_degree_1 and raw_expr != 0 and not raw_expr.has(main_var):
        raw_expr = sp.expand(raw_expr * main_var)

    if _extract_ascending_terms(raw_expr, main_var) is None:
        raw_expr = _taylor_expand_rational(
            raw_expr, main_var, order=eff_order
        )

    return raw_expr, main_var, eff_order, fugacs


# =====================================================================
# Type Stubs & Dispatchers
# =====================================================================


@overload
def pe(
    expr: list,
    variables: Any = None,
    order: int | None = 10,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list: ...


@overload
def pe(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | None = 10,
    as_list: Literal[True] = True,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list: ...


@overload
def pe(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | None = 10,
    as_list: Literal[False] = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> SeriesResult: ...


@overload
def pe(
    expr: "PolySeries",
    variables: Any = None,
    order: int | None = 10,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> "PolySeries": ...


@singledispatch
def pe(
    expr: Any,
    variables: Any = None,  # noqa: ARG001
    order: int | None = None,  # noqa: ARG001
    as_list: bool = False,  # noqa: ARG001
    fugacities: Any = None,  # noqa: ARG001
    degree: int | float | None = None,  # noqa: ARG001
) -> Any:
    """Evaluate the bosonic Plethystic Exponential of a graded series.

    For a multi-graded series f(t; z) with f(0; z) = 0, computes the
    symmetric algebra generating function:

        PE[f(t; z)] = exp(sum_{k=1}^{infinity} f(t^k; z^k) / k)

    Args:
        expr (Any): Input series as a coefficient `list`, `sp.Expr`,
            `SeriesResult`, `str`, or `PolySeries`.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | None, optional): Truncation degree in `t`. Defaults to
            `None`.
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
    """
    raise TypeError(f"pe not supported for type {type(expr)}")


@pe.register(list)
def _(
    expr: list,
    variables: Any = None,  # noqa: ARG001
    order: int | None = None,  # noqa: ARG001
    as_list: bool = False,  # noqa: ARG001
    fugacities: Any = None,
    degree: int | float | None = None,  # noqa: ARG001
) -> list:
    """Evaluate the bosonic Plethystic Exponential on a coefficient list.

    Applies the Newton--Girard recurrence n a_n = sum_{k=1}^n k p_k a_{n-k}
    with power sums p_n = sum_{k | n} (1 / k) c_{n/k}(z^k).

    Args:
        expr (list): Graded coefficient list `[c_0, c_1, ..., c_N]`.
        variables (Any, optional): Unused dispatch placeholder. Defaults to
            `None`.
        order (int | None, optional): Unused dispatch placeholder. Defaults to
            `None`.
        as_list (bool, optional): Unused dispatch placeholder. Defaults to
            `False`.
        fugacities (Any, optional): Fugacity symbols `z` raised to power
            `k` in the `k`-th Adams operation. Defaults to `None`.
        degree (int | float | None, optional): Unused dispatch placeholder.
            Defaults to `None`.

    Returns:
        list: Expanded coefficient list `[1, a_1, ..., a_N]`.
    """
    hs_list = [x.expr if isinstance(x, SeriesResult) else x for x in expr]
    resolved_fugs = _prepare_list_fugacities(hs_list, fugacities)
    N = len(hs_list) - 1
    if N < 0:
        return []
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
    return a_list


def _extract_u_graded_list(
    raw_expr: sp.Expr, main_var: sp.Symbol, eff_order: int
) -> list[Any]:
    """Extract the `u`-graded coefficient list up to `2 * eff_order`.

    Args:
        raw_expr (sp.Expr): Symbolic series in `main_var`.
        main_var (sp.Symbol): Grading variable `t`.
        eff_order (int): Maximum degree in `main_var`.

    Returns:
        list[Any]: Coefficient list `[c_0, c_{1/2}, c_1, ..., c_{eff_order}]`.
    """
    asc = _extract_ascending_terms(raw_expr, main_var)
    if asc is not None:
        out: list[Any] = [0] * (2 * eff_order + 1)
        for deg, coeff in asc:
            two_d = 2 * deg
            if getattr(two_d, "is_Integer", isinstance(two_d, int)):
                idx = int(two_d)
                if 0 <= idx <= 2 * eff_order:
                    out[idx] = coeff
        return out

    u = sp.Symbol("u", positive=True)
    f_u = sp.expand(raw_expr.subs(main_var, u**2))
    return [sp.expand(f_u.coeff(u, i)) for i in range(2 * eff_order + 1)]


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

    raw_coeffs_dicts: list[dict[tuple[Any, ...], float]] = []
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
        d_k: dict[tuple[Any, ...], float] = {}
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
            new_val = d_k.get(key, 0.0) + float(int(coeff))
            if abs(new_val) > 1e-12:
                d_k[key] = new_val
            else:
                d_k.pop(key, None)
        raw_coeffs_dicts.append(d_k)

    if denom_lcm == 1:
        coeffs_dicts: list[dict[tuple[int, ...], float]] = [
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
    elif op_name in ("pl", "plf") and coeffs_dicts[0] != {zero_key: 1.0}:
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
            if abs(val) < 1e-12:
                continue
            val_real = val.real if isinstance(val, complex) else float(val)
            if abs(val_real - round(val_real)) < 1e-9:
                coeff_sym = sp.Integer(int(round(val_real)))
            else:
                coeff_sym = sp.nsimplify(val_real, rational=True)
            if coeff_sym == 0:
                continue
            monom_factors: list[sp.Expr] = (
                [coeff_sym] if coeff_sym != 1 else []
            )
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
def _(
    expr: sp.Expr,
    variables: Any = None,
    order: int | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list | SeriesResult:
    """Evaluate the bosonic Plethystic Exponential of a SymPy expression.

    Substitutes `t = u^2` to accommodate half-integer R-charge degrees up to
    `u^(2 * order)`.

    Args:
        expr (sp.Expr): Symbolic input polynomial or series in `t`.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | None, optional): Maximum degree in `t`. Defaults to
            `None`.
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
    pl_list = _extract_u_graded_list(raw_expr, main_var, eff_order)

    fast_res = _try_fast_polyseries_plethystic(pl_list, fugacs, "pe")
    pe_list = (
        fast_res if fast_res is not None else pe(pl_list, fugacities=fugacs)
    )

    if as_list:
        return pe_list
    res_expr = sum(
        sp.expand(c) * (main_var ** (sp.Rational(n, 2)))
        for n, c in enumerate(pe_list)
    )
    return SeriesResult(
        res_expr, grading_var=main_var, fugacities=fugacs, order=eff_order
    )


@pe.register(SeriesResult)
def _(
    expr: SeriesResult,
    variables: Any = None,
    order: int | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list | SeriesResult:
    """Evaluate the bosonic Plethystic Exponential of a `SeriesResult`.

    Args:
        expr (SeriesResult): Graded series wrapper.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | None, optional): Truncation degree in `t`. Defaults to
            `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.
        degree (int | float | None, optional): Optional power of `t` to
            multiply `expr` by prior to evaluating `PE`. When `expr` is a
            static character independent of `t`, `degree` defaults to `1`
            automatically. Defaults to `None`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            cloned `SeriesResult` with preserved metadata.
    """
    raw_expr, main_var, eff_order, fugacs = _prepare_symbolic_plethystic_inputs(
        expr,
        variables,
        order,
        fugacities,
        degree=degree,
        auto_degree_1=True,
    )
    res = pe(
        raw_expr,
        variables=main_var,
        order=eff_order,
        as_list=as_list,
        fugacities=fugacs,
    )
    if as_list:
        return res
    return expr._clone(res.expr, grading_var=main_var, order=eff_order)


# ---------------------------------------------------------------------


@overload
def pl(
    expr: list,
    variables: Any = None,
    order: int | None = 10,
    as_list: bool = False,
    fugacities: Any = None,
) -> list: ...


@overload
def pl(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | None = 10,
    as_list: Literal[True] = True,
    fugacities: Any = None,
) -> list: ...


@overload
def pl(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | None = 10,
    as_list: Literal[False] = False,
    fugacities: Any = None,
) -> SeriesResult: ...


@overload
def pl(
    expr: "PolySeries",
    variables: Any = None,
    order: int | None = 10,
    as_list: bool = False,
    fugacities: Any = None,
) -> "PolySeries": ...


@singledispatch
def pl(
    expr: Any,
    variables: Any = None,  # noqa: ARG001
    order: int | None = None,  # noqa: ARG001
    as_list: bool = False,  # noqa: ARG001
    fugacities: Any = None,  # noqa: ARG001
) -> Any:
    """Evaluate the bosonic Plethystic Logarithm (inverse of `pe`).

    For a Hilbert series f(t; z) with constant term f(0; z) = 1, isolates
    the single-trace chiral ring generators and syzygy relations via
    Möbius inversion:

        PL[f(t; z)] = sum_{k=1}^{infinity} (mu(k) / k) log f(t^k; z^k)

    Args:
        expr (Any): Input Hilbert series as a coefficient `list`,
            `sp.Expr`, `SeriesResult`, `str`, or `PolySeries`.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | None, optional): Truncation degree in `t`. Defaults to
            `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity variables `z` mapped via
            `z_i |-> z_i^k`. Defaults to `None`.

    Returns:
        list | SeriesResult | PolySeries: Truncated Plethystic Logarithm.

    Raises:
        TypeError: If `expr` is not a supported series type.
    """
    raise TypeError(f"pl not supported for type {type(expr)}")


@pl.register(list)
def _(
    expr: list,
    variables: Any = None,  # noqa: ARG001
    order: int | None = None,  # noqa: ARG001
    as_list: bool = False,  # noqa: ARG001
    fugacities: Any = None,
) -> list:
    """Evaluate the bosonic Plethystic Logarithm on a coefficient list.

    Extracts logarithmic derivatives l_n = h_n - (1 / n) sum_{k=1}^{n-1}
    k l_k h_{n-k} and applies Möbius inversion
    sum_{k | n} (mu(k) / k) l_{n/k}(z^k).

    Args:
        expr (list): Hilbert series coefficient list `[1, h_1, ..., h_N]`.
        variables (Any, optional): Unused dispatch placeholder. Defaults to
            `None`.
        order (int | None, optional): Unused dispatch placeholder. Defaults to
            `None`.
        as_list (bool, optional): Unused dispatch placeholder. Defaults to
            `False`.
        fugacities (Any, optional): Fugacity symbols `z` mapped as
            `z_i |-> z_i^k`. Defaults to `None`.

    Returns:
        list: Coefficient list `[0, p_1, ..., p_N]` of `PL[f]`.

    Raises:
        ValueError: If `expr` is empty or starts with a zero constant term.
    """
    hs_list = [x.expr if isinstance(x, SeriesResult) else x for x in expr]
    if not hs_list:
        raise ValueError("HS list is empty.")
    resolved_fugs = _prepare_list_fugacities(hs_list, fugacities)

    c0 = hs_list[0]
    if c0 != 1 and c0 != 0:
        c0 = sp.cancel(c0)
    if c0 != 1 and c0 != 0:
        c0 = sp.simplify(c0)

    if c0 == 0:
        raise ValueError(
            "HS list starts with 0. The Plethystic Logarithm is undefined "
            "(requires a non-zero constant term)."
        )

    if c0 != 1:
        import warnings

        warnings.warn(
            f"HS list theoretically must start with 1 (the constant term) "
            f"for a valid PL, but got {c0}. The series will be normalized "
            f"by dividing all terms by this constant.",
            stacklevel=2,
        )
        hs_list = [sp.cancel(x / c0) for x in hs_list]
    else:
        hs_list = list(hs_list)  # copy
        hs_list[0] = c0

    N = len(hs_list) - 1
    if N == 0:
        return [0]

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

    return pl_list


@pl.register(sp.Expr)
def _(
    expr: sp.Expr,
    variables: Any = None,
    order: int | None = None,
    as_list: bool = False,
    fugacities: Any = None,
) -> list | SeriesResult:
    """Evaluate the bosonic Plethystic Logarithm of a SymPy expression.

    Args:
        expr (sp.Expr): Symbolic Hilbert series in `t` with unit constant term.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | None, optional): Maximum degree in `t`. Defaults to
            `None`.
        as_list (bool, optional): If `True`, returns the `u`-graded
            coefficient list (`u = t^(1/2)`). Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            `SeriesResult`.
    """
    raw_expr, main_var, eff_order, fugacs = _prepare_symbolic_plethystic_inputs(
        expr, variables, order, fugacities
    )
    hs_list = _extract_u_graded_list(raw_expr, main_var, eff_order)

    fast_res = _try_fast_polyseries_plethystic(hs_list, fugacs, "pl")
    pl_list = (
        fast_res if fast_res is not None else pl(hs_list, fugacities=fugacs)
    )

    if as_list:
        return pl_list
    res_expr = sum(
        sp.expand(c) * (main_var ** (sp.Rational(n, 2)))
        for n, c in enumerate(pl_list)
    )
    return SeriesResult(
        res_expr, grading_var=main_var, fugacities=fugacs, order=eff_order
    )


@pl.register(SeriesResult)
def _(
    expr: SeriesResult,
    variables: Any = None,
    order: int | None = None,
    as_list: bool = False,
    fugacities: Any = None,
) -> list | SeriesResult:
    """Evaluate the bosonic Plethystic Logarithm of a `SeriesResult`.

    Args:
        expr (SeriesResult): Graded Hilbert series wrapper.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | None, optional): Truncation degree in `t`. Defaults to
            `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            cloned `SeriesResult`.
    """
    raw_expr, main_var, eff_order, fugacs = _prepare_symbolic_plethystic_inputs(
        expr, variables, order, fugacities
    )
    res = pl(
        raw_expr,
        variables=main_var,
        order=eff_order,
        as_list=as_list,
        fugacities=fugacs,
    )
    if as_list:
        return res
    return expr._clone(res.expr, grading_var=main_var, order=eff_order)


# ---------------------------------------------------------------------


@overload
def pef(
    expr: list,
    variables: Any = None,
    order: int | None = 10,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list: ...


@overload
def pef(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | None = 10,
    as_list: Literal[True] = True,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list: ...


@overload
def pef(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | None = 10,
    as_list: Literal[False] = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> SeriesResult: ...


@overload
def pef(
    expr: "PolySeries",
    variables: Any = None,
    order: int | None = 10,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> "PolySeries": ...


@singledispatch
def pef(
    expr: Any,
    variables: Any = None,  # noqa: ARG001
    order: int | None = None,  # noqa: ARG001
    as_list: bool = False,  # noqa: ARG001
    fugacities: Any = None,  # noqa: ARG001
    degree: int | float | None = None,  # noqa: ARG001
) -> Any:
    """Evaluate the fermionic Plethystic Exponential of a graded series.

    Generates the exterior algebra character with alternating Adams signs:

        PEF[f(t; z)] = exp(sum_{k=1}^{infinity} (-1)^(k+1) f(t^k; z^k) / k)

    Args:
        expr (Any): Input series as a coefficient `list`, `sp.Expr`,
            `SeriesResult`, `str`, or `PolySeries`.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | None, optional): Truncation degree in `t`. Defaults to
            `None`.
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
    """
    raise TypeError(f"pef not supported for type {type(expr)}")


@pef.register(list)
def _(
    expr: list,
    variables: Any = None,  # noqa: ARG001
    order: int | None = None,  # noqa: ARG001
    as_list: bool = False,  # noqa: ARG001
    fugacities: Any = None,
    degree: int | float | None = None,  # noqa: ARG001
) -> list:
    """Evaluate the fermionic Plethystic Exponential on a coefficient list.

    Weights the `k`-th Adams operation by `(-1)^(k+1)` before applying the
    Newton--Girard recurrence.

    Args:
        expr (list): Graded coefficient list `[c_0, c_1, ..., c_N]`.
        variables (Any, optional): Unused dispatch placeholder. Defaults to
            `None`.
        order (int | None, optional): Unused dispatch placeholder. Defaults to
            `None`.
        as_list (bool, optional): Unused dispatch placeholder. Defaults to
            `False`.
        fugacities (Any, optional): Fugacity symbols `z` mapped as
            `z_i |-> z_i^k`. Defaults to `None`.
        degree (int | float | None, optional): Unused dispatch placeholder.
            Defaults to `None`.

    Returns:
        list: Expanded coefficient list `[1, a_1, ..., a_N]` of `PEF[f]`.
    """
    hs_list = [x.expr if isinstance(x, SeriesResult) else x for x in expr]
    resolved_fugs = _prepare_list_fugacities(hs_list, fugacities)
    N = len(hs_list) - 1
    if N < 0:
        return []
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
    return a_list


@pef.register(sp.Expr)
def _(
    expr: sp.Expr,
    variables: Any = None,
    order: int | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list | SeriesResult:
    """Evaluate the fermionic Plethystic Exponential of a SymPy expression.

    Args:
        expr (sp.Expr): Symbolic series in the grading variable `t`.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | None, optional): Maximum degree in `t`. Defaults to
            `None`.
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
    pl_list = _extract_u_graded_list(raw_expr, main_var, eff_order)

    fast_res = _try_fast_polyseries_plethystic(pl_list, fugacs, "pef")
    pe_list = (
        fast_res if fast_res is not None else pef(pl_list, fugacities=fugacs)
    )

    if as_list:
        return pe_list
    res_expr = sum(
        sp.expand(c) * (main_var ** (sp.Rational(n, 2)))
        for n, c in enumerate(pe_list)
    )
    return SeriesResult(
        res_expr, grading_var=main_var, fugacities=fugacs, order=eff_order
    )


@pef.register(SeriesResult)
def _(
    expr: SeriesResult,
    variables: Any = None,
    order: int | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list | SeriesResult:
    """Evaluate the fermionic Plethystic Exponential of a `SeriesResult`.

    Args:
        expr (SeriesResult): Graded series wrapper.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | None, optional): Truncation degree in `t`. Defaults to
            `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.
        degree (int | float | None, optional): Optional power of `t` to
            multiply `expr` by prior to evaluating `PEF`. When `expr` is a
            static character independent of `t`, `degree` defaults to `1`
            automatically. Defaults to `None`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            cloned `SeriesResult`.
    """
    raw_expr, main_var, eff_order, fugacs = _prepare_symbolic_plethystic_inputs(
        expr,
        variables,
        order,
        fugacities,
        degree=degree,
        auto_degree_1=True,
    )
    res = pef(
        raw_expr,
        variables=main_var,
        order=eff_order,
        as_list=as_list,
        fugacities=fugacs,
    )
    if as_list:
        return res
    return expr._clone(res.expr, grading_var=main_var, order=eff_order)


# ---------------------------------------------------------------------


@overload
def plf(
    expr: list,
    variables: Any = None,
    order: int | None = 10,
    as_list: bool = False,
    fugacities: Any = None,
) -> list: ...


@overload
def plf(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | None = 10,
    as_list: Literal[True] = True,
    fugacities: Any = None,
) -> list: ...


@overload
def plf(
    expr: sp.Expr | SeriesResult,
    variables: Any = None,
    order: int | None = 10,
    as_list: Literal[False] = False,
    fugacities: Any = None,
) -> SeriesResult: ...


@overload
def plf(
    expr: "PolySeries",
    variables: Any = None,
    order: int | None = 10,
    as_list: bool = False,
    fugacities: Any = None,
) -> "PolySeries": ...


@singledispatch
def plf(
    expr: Any,
    variables: Any = None,  # noqa: ARG001
    order: int | None = None,  # noqa: ARG001
    as_list: bool = False,  # noqa: ARG001
    fugacities: Any = None,  # noqa: ARG001
) -> Any:
    """Evaluate the fermionic Plethystic Logarithm (inverse of `pef`).

    Inverts the exterior algebra generating function via signed Möbius
    inversion:

        PLF[f(t; z)] = sum_{k=1}^{infinity} ((-1)^(k+1) mu(k) / k)
                       * log f(t^k; z^k)

    Args:
        expr (Any): Input series with unit constant term as a `list`,
            `sp.Expr`, `SeriesResult`, `str`, or `PolySeries`.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | None, optional): Truncation degree in `t`. Defaults to
            `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity variables `z` mapped via
            `z_i |-> z_i^k`. Defaults to `None`.

    Returns:
        list | SeriesResult | PolySeries: Truncated fermionic Plethystic
            Logarithm.

    Raises:
        TypeError: If `expr` is not a supported series type.
    """
    raise TypeError(f"plf not supported for type {type(expr)}")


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
    variables: Any = None,  # noqa: ARG001
    order: int | None = None,  # noqa: ARG001
    as_list: bool = False,  # noqa: ARG001
    fugacities: Any = None,
) -> list:
    """Evaluate the fermionic Plethystic Logarithm on a coefficient list.

    Args:
        expr (list): Series coefficient list `[1, h_1, ..., h_N]`.
        variables (Any, optional): Unused dispatch placeholder. Defaults to
            `None`.
        order (int | None, optional): Unused dispatch placeholder. Defaults to
            `None`.
        as_list (bool, optional): Unused dispatch placeholder. Defaults to
            `False`.
        fugacities (Any, optional): Fugacity symbols `z` mapped as
            `z_i |-> z_i^k`. Defaults to `None`.

    Returns:
        list: Coefficient list `[0, p_1, ..., p_N]` of `PLF[f]`.

    Raises:
        ValueError: If `expr` starts with a zero constant term `c_0 = 0`.
    """
    hs_list = [x.expr if isinstance(x, SeriesResult) else x for x in expr]
    if not hs_list:
        return []
    resolved_fugs = _prepare_list_fugacities(hs_list, fugacities)

    c0 = hs_list[0]
    if c0 != 1 and c0 != 0:
        c0 = sp.cancel(c0)
    if c0 != 1 and c0 != 0:
        c0 = sp.simplify(c0)

    if c0 == 0:
        raise ValueError(
            "HS list starts with 0. The Fermionic Plethystic Logarithm is "
            "undefined (requires a non-zero constant term)."
        )

    if c0 != 1:
        import warnings

        warnings.warn(
            f"HS list theoretically must start with 1 (the constant term) "
            f"for a valid PLF, but got {c0}. The series will be normalized "
            f"by dividing all terms by this constant.",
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
    return pl_list


@plf.register(sp.Expr)
def _(
    expr: sp.Expr,
    variables: Any = None,
    order: int | None = None,
    as_list: bool = False,
    fugacities: Any = None,
) -> list | SeriesResult:
    """Evaluate the fermionic Plethystic Logarithm of a SymPy expression.

    Args:
        expr (sp.Expr): Symbolic series in `t` with unit constant term.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | None, optional): Maximum degree in `t`. Defaults to
            `None`.
        as_list (bool, optional): If `True`, returns the `u`-graded
            coefficient list (`u = t^(1/2)`). Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            `SeriesResult`.
    """
    raw_expr, main_var, eff_order, fugacs = _prepare_symbolic_plethystic_inputs(
        expr, variables, order, fugacities
    )
    hs_list = _extract_u_graded_list(raw_expr, main_var, eff_order)

    fast_res = _try_fast_polyseries_plethystic(hs_list, fugacs, "plf")
    pl_list = (
        fast_res if fast_res is not None else plf(hs_list, fugacities=fugacs)
    )

    if as_list:
        return pl_list
    res_expr = sum(
        sp.expand(c) * (main_var ** (sp.Rational(n, 2)))
        for n, c in enumerate(pl_list)
    )
    return SeriesResult(
        res_expr, grading_var=main_var, fugacities=fugacs, order=eff_order
    )


@plf.register(SeriesResult)
def _(
    expr: SeriesResult,
    variables: Any = None,
    order: int | None = None,
    as_list: bool = False,
    fugacities: Any = None,
) -> list | SeriesResult:
    """Evaluate the fermionic Plethystic Logarithm of a `SeriesResult`.

    Args:
        expr (SeriesResult): Graded series wrapper.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | None, optional): Truncation degree in `t`. Defaults to
            `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.

    Returns:
        list | SeriesResult: Coefficient list if `as_list=True`, otherwise a
            cloned `SeriesResult`.
    """
    raw_expr, main_var, eff_order, fugacs = _prepare_symbolic_plethystic_inputs(
        expr, variables, order, fugacities
    )
    res = plf(
        raw_expr,
        variables=main_var,
        order=eff_order,
        as_list=as_list,
        fugacities=fugacs,
    )
    if as_list:
        return res
    return expr._clone(res.expr, grading_var=main_var, order=eff_order)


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
    ) -> None:
        """Initialize the polynomial power series container.

        Args:
            coeffs (list[dict]): Monomial coefficient dictionaries indexed by
                the power of `t`.
            order (int): Truncation order of the series expansion in `t`.
            min_free_gb (float): Required free memory threshold in gigabytes.
                Defaults to 0.0.
            max_terms (int): Maximum total monomial count allowed across all
                orders. Defaults to 10_000_000.
            fugacities (list[sp.Symbol] | None, optional): Ordered fugacity
                symbols indexing the exponent tuples. Defaults to `None`.
        """
        self.coeffs = coeffs
        self.order = order
        self.min_free_gb = min_free_gb
        self.max_terms = max_terms
        self.fugacities = fugacities

    @property
    def max_order(self) -> int:
        """Compatibility property for legacy `max_order` attribute.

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
    ) -> "PolySeries":
        """Construct the identically zero series up to `t^order`.

        Args:
            order (int, optional): Truncation order in `t`. Defaults to 10.
            min_free_gb (float, optional): Minimum free RAM threshold in GB.
                Defaults to 0.0.
            max_terms (int, optional): Maximum monomial count across all orders.
                Defaults to 10_000_000.

        Returns:
            PolySeries: Zero series with empty coefficient dictionaries.
        """
        return cls(
            [{} for _ in range(order + 1)],
            order,
            min_free_gb,
            max_terms,
        )

    @classmethod
    def from_scalar(
        cls,
        scalar: int | float | complex,
        num_vars: int,
        order: int = 10,
        min_free_gb: float = 0.0,
        max_terms: int = 10_000_000,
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

        Returns:
            PolySeries: Constant series concentrated at degree zero.
        """
        s = cls.zero(order, min_free_gb, max_terms)
        if scalar != 0:
            s.coeffs[0][tuple([0] * num_vars)] = scalar
        return s

    # ------------------------------------------------------------------
    # Memory safety
    # ------------------------------------------------------------------

    def check_memory(self) -> None:
        """Verify free system RAM and total monomial count against bounds.

        Checks against `min_free_gb` and `max_terms` safety caps.

        Raises:
            MemoryError: If total monomial count exceeds `self.max_terms` or
                available system RAM drops below `self.min_free_gb`.
        """
        # 1. Hard cap on term count (safety net)
        if self.max_terms > 0:
            total = sum(len(c) for c in self.coeffs)
            if total > self.max_terms:
                raise MemoryError(
                    f"PolySeries hard cap exceeded "
                    f"({total} > {self.max_terms} terms). "
                    "Raise max_terms or reduce order.",
                    total,
                )

        # 2. System RAM check
        if self.min_free_gb > 0:
            free_gb = psutil.virtual_memory().available / (1024**3)
            if free_gb < self.min_free_gb:
                raise MemoryError(
                    f"PolySeries aborted: available system RAM "
                    f"({free_gb:.2f} GB) is below the safety threshold "
                    f"({self.min_free_gb} GB). Close other apps or lower "
                    "--mem_limit (set to 0 to disable).",
                    free_gb,
                )

            # 3. Informative warning if memory is getting tight
            # (within 1GB of threshold)
            if free_gb < self.min_free_gb + 1.0:
                # We don't want to spam, so we just print if it's really tight
                pass  # Currently muted to avoid flooding tqdm

    def prune_tol(self, tol: float = 1e-12) -> None:
        """Drop monomial entries with absolute coefficient below `tol`.

        Args:
            tol (float, optional): Numerical cutoff threshold. Defaults to
                `1e-12`.
        """
        for n in range(self.order + 1):
            c = self.coeffs[n]
            to_del = [k for k, v in c.items() if abs(v) < tol]
            for k in to_del:
                del c[k]

    # ------------------------------------------------------------------
    # Arithmetic
    # ------------------------------------------------------------------

    def __add__(self, other: "PolySeries") -> "PolySeries":
        """Add two polynomial series order-by-order.

        Args:
            other (PolySeries): Summand polynomial series.

        Returns:
            PolySeries: Sum series truncated to `self.order`.
        """
        res = [self.coeffs[n].copy() for n in range(self.order + 1)]
        for n in range(min(self.order, other.order) + 1):
            for k, v in other.coeffs[n].items():
                res[n][k] = res[n].get(k, 0) + v
        fugs = self.fugacities or getattr(other, "fugacities", None)
        out = PolySeries(
            res, self.order, self.min_free_gb, self.max_terms, fugacities=fugs
        )
        out.prune_tol()
        return out

    def __neg__(self) -> "PolySeries":
        """Negate all series coefficients.

        Returns:
            PolySeries: Additive inverse `-self`.
        """
        res = [
            {k: -v for k, v in self.coeffs[n].items()}
            for n in range(self.order + 1)
        ]
        return PolySeries(
            res,
            self.order,
            self.min_free_gb,
            self.max_terms,
            fugacities=self.fugacities,
        )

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
        if isinstance(other, (int, float, complex)):
            if other == 0:
                s = PolySeries.zero(
                    self.order, self.min_free_gb, self.max_terms
                )
                s.fugacities = self.fugacities
                return s
            res = [
                {k: other * v for k, v in self.coeffs[n].items()}
                for n in range(self.order + 1)
            ]
            out = PolySeries(
                res,
                self.order,
                self.min_free_gb,
                self.max_terms,
                fugacities=self.fugacities,
            )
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
            PolySeries: Truncated product series up to `self.order`.
        """
        if isinstance(other, (int, float, complex)):
            return self.__rmul__(other)
        _add = operator.add
        res = [defaultdict(int) for _ in range(self.order + 1)]
        for n1 in range(self.order + 1):
            c1 = self.coeffs[n1]
            if not c1:
                continue
            for n2 in range(self.order + 1 - n1):
                c2 = other.coeffs[n2]
                if not c2:
                    continue
                tgt = res[n1 + n2]
                for k1, v1 in c1.items():
                    for k2, v2 in c2.items():
                        key = tuple(map(_add, k1, k2))
                        tgt[key] += v1 * v2
        res = [dict(c) for c in res]
        fugs = self.fugacities or getattr(other, "fugacities", None)
        out = PolySeries(
            res, self.order, self.min_free_gb, self.max_terms, fugacities=fugs
        )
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
        if isinstance(var_indices, int):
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
            if isinstance(item, int):
                resolved.append(item)
            else:
                name = item.name if isinstance(item, sp.Symbol) else str(item)
                if name in name_map:
                    resolved.append(name_map[name])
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
                {
                    k: v
                    for k, v in c.items()
                    if all(k[i] == 0 for i in idx_list)
                }
            )
        return PolySeries(
            res,
            self.order,
            self.min_free_gb,
            self.max_terms,
            fugacities=self.fugacities,
        )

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

        When all coefficients in `expr` are real integers, evaluates
        prod (1 - t^d x^p)^(-m) directly by in-place recurrence. Falls
        back to the Newton--Girard recurrence for fractional or complex
        weights.

        Args:
            expr (PolySeries): Input series with zero constant term.
            order (int): Truncation order in `t`.
            num_vars (int): Number of fugacity variables in exponent tuples.

        Returns:
            PolySeries: Bosonic Plethystic Exponential truncated to `order`.
        """
        _add = operator.add
        all_int = True
        int_terms = []
        for d in range(1, order + 1):
            c_f = expr.coeffs[d]
            if not c_f:
                continue
            for p, coeff in c_f.items():
                c_re = (
                    coeff.real if isinstance(coeff, complex) else float(coeff)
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

        if all_int:
            a_coeffs = [{} for _ in range(order + 1)]
            a_coeffs[0][tuple([0] * num_vars)] = 1.0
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
                                tgt[key] = tgt.get(key, 0.0) + c_a
                else:
                    for _ in range(-m):
                        for n in range(order, d - 1, -1):
                            src = a_coeffs[n - d]
                            if not src:
                                continue
                            tgt = a_coeffs[n]
                            for p_a, c_a in src.items():
                                key = tuple(map(_add, p_a, p))
                                nv = tgt.get(key, 0.0) - c_a
                                if abs(nv) < 1e-12:
                                    tgt.pop(key, None)
                                else:
                                    tgt[key] = nv
            out = cls(a_coeffs, order, expr.min_free_gb, expr.max_terms)
            out.prune_tol()
            out.check_memory()
            return out

        l_coeffs = [defaultdict(int) for _ in range(order + 1)]
        for n in range(1, order + 1):
            c_f = expr.coeffs[n]
            if not c_f:
                continue
            for k in range(1, order // n + 1):
                tgt = l_coeffs[n * k]
                for powers, coeff in c_f.items():
                    tgt[tuple(p * k for p in powers)] += coeff / k
        l_coeffs = [dict(d) for d in l_coeffs]

        a_coeffs = [defaultdict(int) for _ in range(order + 1)]
        zero_key = tuple([0] * num_vars)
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
            [dict(c) for c in a_coeffs], order, expr.min_free_gb, expr.max_terms
        )
        out.prune_tol()
        out.check_memory()
        return out

    # ------------------------------------------------------------------
    # Conversion helpers
    # ------------------------------------------------------------------

    @classmethod
    def _plethystic_log(cls, expr: "PolySeries", order: int) -> "PolySeries":
        """Invert `_plethystic_exp` via logarithmic recurrence and Mobius sum.

        From the recurrence n A_n = sum_{k=1}^n k L_k A_{n-k} with A_0 = 1,
        solves for L_n = A_n - (1 / n) sum_{k=1}^{n-1} k L_k A_{n-k} and
        applies Mobius inversion p_n(x) = sum_{k | n} (mu(k) / k) L_{n/k}(x^k).

        Args:
            expr (PolySeries): Input series with unit constant term `A_0 = 1`.
            order (int): Truncation order in `t`.

        Returns:
            PolySeries: Bosonic Plethystic Logarithm series `PL[expr]`.
        """
        _add = operator.add
        a_coeffs = expr.coeffs
        l_coeffs = [defaultdict(int) for _ in range(order + 1)]
        for n in range(1, order + 1):
            for p_a, c_a in a_coeffs[n].items():
                l_coeffs[n][p_a] += n * c_a
            for k in range(1, n):
                for p_l, c_l in l_coeffs[k].items():
                    for p_a, c_a in a_coeffs[n - k].items():
                        key = tuple(map(_add, p_l, p_a))
                        l_coeffs[n][key] -= k * c_l * c_a
            for p in list(l_coeffs[n].keys()):
                l_coeffs[n][p] /= n

        pl_coeffs = [defaultdict(int) for _ in range(order + 1)]
        for n in range(1, order + 1):
            tgt = pl_coeffs[n]
            for k in range(1, n + 1):
                if n % k == 0:
                    mu_k = int(mobius(k))
                    if mu_k == 0:
                        continue
                    l_m = l_coeffs[n // k]
                    if not l_m:
                        continue
                    scale = mu_k / k
                    for powers, coeff in l_m.items():
                        tgt[tuple(p * k for p in powers)] += scale * coeff

        out = cls(
            [dict(c) for c in pl_coeffs],
            order,
            expr.min_free_gb,
            expr.max_terms,
        )
        out.prune_tol()
        return out

    @classmethod
    def _fermionic_exp(
        cls, expr: "PolySeries", order: int, num_vars: int
    ) -> "PolySeries":
        """Compute fermionic Plethystic Exponential `PEF[expr]`.

        Weights each `k`-th Adams image by `(-1)^(k+1)` prior to applying the
        Newton--Girard recurrence.

        Args:
            expr (PolySeries): Input series with zero constant term.
            order (int): Truncation order in `t`.
            num_vars (int): Number of fugacity variables in exponent tuples.

        Returns:
            PolySeries: Fermionic Plethystic Exponential truncated to `order`.
        """
        _add = operator.add
        l_coeffs = [defaultdict(int) for _ in range(order + 1)]
        for n in range(1, order + 1):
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
        zero_key = tuple([0] * num_vars)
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
            [dict(c) for c in a_coeffs], order, expr.min_free_gb, expr.max_terms
        )
        out.prune_tol()
        out.check_memory()
        return out

    @classmethod
    def _fermionic_log(cls, expr: "PolySeries", order: int) -> "PolySeries":
        """Invert `_fermionic_exp` via logarithmic recurrence and Mobius sum.

        Solves for L_n = A_n - (1 / n) sum_{k=1}^{n-1} k L_k A_{n-k} and
        applies signed Mobius inversion
        p_n(x) = sum_{k | n} (-1)^(k+1) (mu(k) / k) L_{n/k}(x^k).

        Args:
            expr (PolySeries): Input series with unit constant term `A_0 = 1`.
            order (int): Truncation order in `t`.

        Returns:
            PolySeries: Fermionic Plethystic Logarithm series `PLF[expr]`.
        """
        _add = operator.add
        a_coeffs = expr.coeffs
        l_coeffs = [defaultdict(int) for _ in range(order + 1)]
        for n in range(1, order + 1):
            for p_a, c_a in a_coeffs[n].items():
                l_coeffs[n][p_a] += n * c_a
            for k in range(1, n):
                for p_l, c_l in l_coeffs[k].items():
                    for p_a, c_a in a_coeffs[n - k].items():
                        key = tuple(map(_add, p_l, p_a))
                        l_coeffs[n][key] -= k * c_l * c_a
            for p in list(l_coeffs[n].keys()):
                l_coeffs[n][p] /= n

        plf_coeffs = [defaultdict(int) for _ in range(order + 1)]
        for n in range(1, order + 1):
            tgt = plf_coeffs[n]
            for k in range(1, n + 1):
                if n % k == 0:
                    hk = _fermionic_mobius(k)
                    if hk == 0:
                        continue
                    l_m = l_coeffs[n // k]
                    if not l_m:
                        continue
                    scale = hk / k
                    for powers, coeff in l_m.items():
                        tgt[tuple(p * k for p in powers)] += scale * coeff

        out = cls(
            [dict(c) for c in plf_coeffs],
            order,
            expr.min_free_gb,
            expr.max_terms,
        )
        out.prune_tol()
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

    def pl(self, order: int | None = None) -> "PolySeries":
        """Evaluate the bosonic Plethystic Logarithm `PL[self]`.

        Args:
            order (int | None, optional): Truncation order in `t`. Defaults
                to `self.order`.

        Returns:
            PolySeries: Truncated bosonic Plethystic Logarithm.
        """
        eff_order = self.order if order is None else int(order)
        res = self._plethystic_log(self, eff_order)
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

    def plf(self, order: int | None = None) -> "PolySeries":
        """Evaluate the fermionic Plethystic Logarithm `PLF[self]`.

        Args:
            order (int | None, optional): Truncation order in `t`. Defaults
                to `self.order`.

        Returns:
            PolySeries: Truncated fermionic Plethystic Logarithm.
        """
        eff_order = self.order if order is None else int(order)
        res = self._fermionic_log(self, eff_order)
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

        Returns:
            PolySeries: Sparse polynomial power series with `expr` at `t_power`.
        """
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
        raw_expr = expr.expr if isinstance(expr, SeriesResult) else expr
        eff_num_vars = len(norm_fugs) if num_vars is None else int(num_vars)
        s = cls.zero(order, min_free_gb=min_free_gb, max_terms=max_terms)
        s.fugacities = list(norm_fugs)
        if t_power > order or raw_expr == 0:
            return s
        var_to_idx = {v: i for i, v in enumerate(norm_fugs)}
        name_to_idx = {
            (v.name if isinstance(v, sp.Symbol) else str(v)): i
            for i, v in enumerate(norm_fugs)
        }
        c = defaultdict(int)
        for term in sp.Add.make_args(sp.expand(raw_expr)):
            coeff, mono = term.as_coeff_Mul()
            exponents = [0] * eff_num_vars
            for factor in sp.Mul.make_args(mono):
                if isinstance(factor, sp.Pow):
                    base, exp = factor.as_base_exp()
                    if base in var_to_idx:
                        exponents[var_to_idx[base]] = int(exp)
                    elif isinstance(base, sp.Symbol) and (
                        base.name in name_to_idx
                    ):
                        exponents[name_to_idx[base.name]] = int(exp)
                elif factor in var_to_idx:
                    exponents[var_to_idx[factor]] = 1
                elif isinstance(factor, sp.Symbol) and (
                    factor.name in name_to_idx
                ):
                    exponents[name_to_idx[factor.name]] = 1
            c[tuple(exponents)] += complex(coeff)
        s.coeffs[t_power] = dict(c)
        s.prune_tol()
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
                if abs(val) < 1e-12:
                    continue
                val_real = val.real if isinstance(val, complex) else float(val)
                if abs(val_real - round(val_real)) < 1e-9:
                    coeff_sym = sp.Integer(int(round(val_real)))
                else:
                    coeff_sym = sp.nsimplify(val_real, rational=True)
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
    order: int | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list | SeriesResult:
    """Evaluate the bosonic Plethystic Exponential of a string expression.

    Args:
        expr (str): Input series string.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | None, optional): Truncation degree in `t`. Defaults to
            `None`.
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
    order: int | None = None,
    as_list: bool = False,
    fugacities: Any = None,
) -> list | SeriesResult:
    """Evaluate the bosonic Plethystic Logarithm of a string expression.

    Args:
        expr (str): Input Hilbert series string with unit constant term.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | None, optional): Truncation degree in `t`. Defaults to
            `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.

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
    )


@pef.register(str)
def _(
    expr: str,
    variables: Any = None,
    order: int | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> list | SeriesResult:
    """Evaluate the fermionic Plethystic Exponential of a string expression.

    Args:
        expr (str): Input series string.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | None, optional): Truncation degree in `t`. Defaults to
            `None`.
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
    order: int | None = None,
    as_list: bool = False,
    fugacities: Any = None,
) -> list | SeriesResult:
    """Evaluate the fermionic Plethystic Logarithm of a string expression.

    Args:
        expr (str): Input series string with unit constant term.
        variables (Any, optional): Grading variable `t`. Defaults to `None`.
        order (int | None, optional): Truncation degree in `t`. Defaults to
            `None`.
        as_list (bool, optional): If `True`, returns the coefficient list.
            Defaults to `False`.
        fugacities (Any, optional): Fugacity symbols `z`. Defaults to
            `None`.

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
    )


# ---------------------------------------------------------------------
# PolySeries Dispatch Registration
# ---------------------------------------------------------------------


@pe.register(PolySeries)
def _(
    expr: PolySeries,
    variables: Any = None,  # noqa: ARG001
    order: int | None = None,
    as_list: bool = False,  # noqa: ARG001
    fugacities: Any = None,  # noqa: ARG001
    degree: int | float | None = None,  # noqa: ARG001
) -> PolySeries:
    """Evaluate the bosonic Plethystic Exponential of a `PolySeries`.

    Args:
        expr (PolySeries): Sparse polynomial series with zero constant term.
        variables (Any, optional): Unused dispatch placeholder. Defaults to
            `None`.
        order (int | None, optional): Truncation order in `t`. Defaults to
            `expr.order`.
        as_list (bool, optional): Unused dispatch placeholder. Defaults to
            `False`.
        fugacities (Any, optional): Unused dispatch placeholder. Defaults to
            `None`.
        degree (int | float | None, optional): Unused dispatch placeholder.
            Defaults to `None`.

    Returns:
        PolySeries: Truncated bosonic Plethystic Exponential.
    """
    eff_order = expr.order if order is None else int(order)
    num_vars = _infer_num_vars(expr)
    return PolySeries._plethystic_exp(expr, eff_order, num_vars)


@pl.register(PolySeries)
def _(
    expr: PolySeries,
    variables: Any = None,  # noqa: ARG001
    order: int | None = None,
    as_list: bool = False,  # noqa: ARG001
    fugacities: Any = None,  # noqa: ARG001
) -> PolySeries:
    """Evaluate the bosonic Plethystic Logarithm of a `PolySeries`.

    Args:
        expr (PolySeries): Sparse polynomial series with unit constant term.
        variables (Any, optional): Unused dispatch placeholder. Defaults to
            `None`.
        order (int | None, optional): Truncation order in `t`. Defaults to
            `expr.order`.
        as_list (bool, optional): Unused dispatch placeholder. Defaults to
            `False`.
        fugacities (Any, optional): Unused dispatch placeholder. Defaults to
            `None`.

    Returns:
        PolySeries: Logarithmic derivative series truncated to `order`.
    """
    eff_order = expr.order if order is None else int(order)
    return PolySeries._plethystic_log(expr, eff_order)


@pef.register(PolySeries)
def _(
    expr: PolySeries,
    variables: Any = None,  # noqa: ARG001
    order: int | None = None,
    as_list: bool = False,  # noqa: ARG001
    fugacities: Any = None,  # noqa: ARG001
    degree: int | float | None = None,  # noqa: ARG001
) -> PolySeries:
    """Evaluate the fermionic Plethystic Exponential of a `PolySeries`.

    Args:
        expr (PolySeries): Sparse polynomial series with zero constant term.
        variables (Any, optional): Unused dispatch placeholder. Defaults to
            `None`.
        order (int | None, optional): Truncation order in `t`. Defaults to
            `expr.order`.
        as_list (bool, optional): Unused dispatch placeholder. Defaults to
            `False`.
        fugacities (Any, optional): Unused dispatch placeholder. Defaults to
            `None`.
        degree (int | float | None, optional): Unused dispatch placeholder.
            Defaults to `None`.

    Returns:
        PolySeries: Truncated fermionic Plethystic Exponential.
    """
    eff_order = expr.order if order is None else int(order)
    num_vars = _infer_num_vars(expr)
    return PolySeries._fermionic_exp(expr, eff_order, num_vars)


@plf.register(PolySeries)
def _(
    expr: PolySeries,
    variables: Any = None,  # noqa: ARG001
    order: int | None = None,
    as_list: bool = False,  # noqa: ARG001
    fugacities: Any = None,  # noqa: ARG001
) -> PolySeries:
    """Evaluate the fermionic Plethystic Logarithm of a `PolySeries`.

    Args:
        expr (PolySeries): Sparse polynomial series with unit constant term.
        variables (Any, optional): Unused dispatch placeholder. Defaults to
            `None`.
        order (int | None, optional): Truncation order in `t`. Defaults to
            `expr.order`.
        as_list (bool, optional): Unused dispatch placeholder. Defaults to
            `False`.
        fugacities (Any, optional): Unused dispatch placeholder. Defaults to
            `None`.

    Returns:
        PolySeries: Logarithmic derivative series truncated to `order`.
    """
    eff_order = expr.order if order is None else int(order)
    return PolySeries._fermionic_log(expr, eff_order)
