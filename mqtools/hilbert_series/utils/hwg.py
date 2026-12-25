"""Highest Weight Generating (HWG) and inverse transformations.

Encodes representation-graded Hilbert series into rational generating functions
over highest weight fugacities, and inverts them back to character expansions.
"""

from __future__ import annotations

import math
import numbers
from typing import Any

import sympy as sp

from mqtools.hilbert_series.result import (
    SeriesResult,
    _extract_ascending_terms,
    _resolve_grading_var,
    _resolve_symbol_list,
)


def _flatten_tuple(t: Any) -> tuple:
    """Recursively flatten a nested tuple or list into a single flat tuple.

    Args:
        t (Any): Scalar, tuple, or nested sequence of weight labels.

    Returns:
        tuple: Flattened 1D tuple of elements.
    """
    if not isinstance(t, (tuple, list)):
        return (t,)
    res = []
    for item in t:
        if isinstance(item, (tuple, list)):
            res.extend(_flatten_tuple(item))
        else:
            res.append(item)
    return tuple(res)


def _algebra_total_rank(algebra: Any) -> int:
    """Compute total rank of a simple or direct-sum Lie algebra spec.

    Args:
        algebra (Any): Lie algebra string, sequence of strings, or
            `RootSpace` instance.

    Returns:
        int: Total rank across all simple and abelian factors.
    """
    from mqtools.liealgebras.characters import RootSpace

    if algebra is None:
        return 0
    if isinstance(algebra, str):
        algs = [a.strip() for a in algebra.split("+") if a.strip()]
    elif isinstance(algebra, (list, tuple)):
        algs = list(algebra)
    else:
        return int(algebra.rank)

    total = 0
    for alg in algs:
        if isinstance(alg, str):
            if alg == "U1":
                total += 1
            elif alg == "A0":
                total += 0
            else:
                total += RootSpace(alg).rank
        else:
            total += int(alg.rank)
    return total


def _default_hw_symbols(
    algebra: Any, total_rank: int, expr: Any = None
) -> list[sp.Symbol]:
    """Generate default highest-weight (`m{a}_{i}`) and `u(1)` (`q{b}`) symbols.

    Assigns `m{a}_1, ..., m{a}_{r_a}` to the `a`-th non-abelian simple Lie
    algebra factor and `q1, q2, ...` to `U1` factors in the direct sum.

    Args:
        algebra (Any): Lie algebra string, sequence of factor strings, or
            `RootSpace` instance.
        total_rank (int): Expected total Cartan rank.
        expr (Any, optional): Optional symbolic expression from which existing
            `sp.Symbol` instances are matched by name. Defaults to `None`.

    Returns:
        list[sp.Symbol]: Ordered list of highest-weight and `U1` fugacities.
    """
    from mqtools.liealgebras.characters import RootSpace, canonicalize_algebra

    free_by_name: dict[str, sp.Symbol] = {}
    if expr is not None and hasattr(expr, "free_symbols"):
        for s in expr.free_symbols:
            free_by_name[s.name] = s

    def _sym(name: str) -> sp.Symbol:
        """Resolve a symbol name against `free_by_name` or construct it.

        Args:
            name (str): Symbol identifier string.

        Returns:
            sp.Symbol: Resolved or newly created symbol.
        """
        return free_by_name.get(name, sp.Symbol(name))

    if algebra is None:
        return [_sym(f"m1_{i + 1}") for i in range(total_rank)]

    if isinstance(algebra, str):
        algs = [a.strip() for a in algebra.split("+") if a.strip()]
    elif isinstance(algebra, (list, tuple)):
        algs = list(algebra)
    else:
        algs = [algebra]

    syms: list[sp.Symbol] = []
    alg_idx = 1
    q_idx = 1
    for alg in algs:
        if isinstance(alg, str):
            if alg in ("U1", "A0"):
                sub_algs = [alg]
            else:
                canon_sub = canonicalize_algebra(alg)
                sub_algs = [
                    a.strip() for a in canon_sub.split("+") if a.strip()
                ]
            for sub_alg in sub_algs:
                if sub_alg == "U1":
                    syms.append(_sym(f"q{q_idx}"))
                    q_idx += 1
                elif sub_alg == "A0":
                    continue
                else:
                    r = RootSpace(sub_alg).rank
                    for w_idx in range(1, r + 1):
                        syms.append(_sym(f"m{alg_idx}_{w_idx}"))
                    alg_idx += 1
        else:
            r = int(alg.rank)
            for w_idx in range(1, r + 1):
                syms.append(_sym(f"m{alg_idx}_{w_idx}"))
            alg_idx += 1
    return syms


def highest_weight_generating_function(
    series: Any,
    hw_fugacities: Any = "m",
    grading_var: str | sp.Symbol | None = None,
    algebra: Any = None,
    fugacities: Any = None,
    slansky: bool | None = None,
    order: int | float | None = None,
    max_t: int | float | None = None,
    max_order: int | float | None = None,
) -> SeriesResult:
    """Construct the Highest Weight Generating (HWG) function.

    The HWG maps Lie algebra characters to scalar monomials spanned by highest
    weight fugacities mu_i. Given a Hilbert series decomposed into
    irreducible representations:

        H(t) = sum_{k=0..inf} sum_{lambda} c_{k,lambda} chi_lambda t^k

    this function constructs the polynomial generating function:

        HWG(t, mu) = sum_{k=0..inf} sum_{lambda}
                     c_{k,lambda} (prod_{i=1..r} mu_i^{lambda_i}) t^k

    where r is the algebra rank and lambda_i are the integer Dynkin
    labels.

    Args:
        series (Any): Order-by-order character decomposition list/dict, or a
            symbolic series, string, or numeric scalar (automatically
            decomposed when `algebra` is supplied or when `series` is a
            decomposed `SeriesResult`).
        hw_fugacities (str | Sequence[sp.Symbol | str], optional): Highest
            weight fugacity prefix (e.g. `"m"` -> [m_1, ..., m_r]) or
            explicit symbol sequence. Defaults to `"m"`.
        grading_var (str | sp.Symbol | None, optional): Grading variable `t`.
            Defaults to `None` (resolved from `series` or `"t"`).
        algebra (str | RootSpace | dict | None, optional): Target Lie algebra
            used to decompose `series` when `series` is a symbolic expression.
            Defaults to `None`.
        fugacities (Sequence[sp.Symbol | str] | str | None, optional): Source
            character fugacities used when decomposing a symbolic `series`.
            Defaults to `None` (auto-detected).
        slansky (bool | None, optional): If `True`, uses Slansky Dynkin label
            ordering during character decomposition. Defaults to `None`
            (inheriting `series.slansky` when `series` is a `SeriesResult`,
            otherwise `False`).
        order (int | float | None, optional): Optional maximum `t`-degree to
            include in the HWG polynomial. Defaults to `None`.
        max_t (int | float | None, optional): Alias for `order`. Defaults to
            `None`.
        max_order (int | float | None, optional): Alias for `order`. Defaults
            to `None`.

    Returns:
        SeriesResult: Highest Weight Generating polynomial wrapped in
        `SeriesResult`.

    Raises:
        TypeError: If `series` is a `bool` or a string/scalar that does not
            evaluate to a symbolic `sp.Expr`.
        ValueError: If `series` is an empty or unparseable symbolic string, if
            an undecomposed `SeriesResult` or symbolic expression is passed
            without specifying `algebra`, or if a weight tuple length
            mismatches the number of highest weight fugacity symbols.
    """
    from mqtools.hilbert_series.utils.utils import decompose_series_characters
    from mqtools.liealgebras.characters import canonicalize_algebra

    if isinstance(series, bool):
        raise TypeError(
            "highest_weight_generating_function does not accept bool input."
        )
    if isinstance(series, str):
        s_clean = series.strip()
        if not s_clean:
            raise ValueError(
                "Empty expression string passed to "
                "highest_weight_generating_function."
            )
        try:
            parsed_s = sp.sympify(s_clean)
        except (sp.SympifyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Invalid symbolic expression passed to "
                f"highest_weight_generating_function: {series!r}"
            ) from exc
        if not isinstance(parsed_s, sp.Expr):
            raise TypeError(
                "Symbolic string passed to "
                "highest_weight_generating_function must evaluate to a "
                f"SymPy Expr, got {type(parsed_s).__name__}."
            )
        series = parsed_s
    elif not isinstance(series, (SeriesResult, sp.Expr)) and (
        isinstance(series, (int, float, numbers.Number))
        or hasattr(series, "__sympy__")
        or hasattr(series, "_sympy_")
    ):
        try:
            coerced_s = (
                series.__sympy__()
                if hasattr(series, "__sympy__") and callable(series.__sympy__)
                else sp.sympify(series, strict=True)
            )
        except (sp.SympifyError, TypeError, ValueError) as exc:
            raise TypeError(
                "Unsupported scalar passed to "
                f"highest_weight_generating_function: {type(series).__name__}."
            ) from exc
        if not isinstance(coerced_s, sp.Expr):
            raise TypeError(
                "Scalar passed to highest_weight_generating_function must "
                f"coerce to a SymPy Expr, got {type(coerced_s).__name__}."
            )
        series = coerced_s

    alg_match_arg: dict[str, Any] | None = None
    if isinstance(algebra, dict) and (
        "manifest_algebra" in algebra
        or "config" in algebra
        or "algebra" in algebra
    ):
        if hasattr(algebra, "_require_invertible_torus_map"):
            algebra._require_invertible_torus_map()
        alg_match_arg = algebra
        algebra = (
            algebra.get("manifest_algebra")
            or algebra.get("config")
            or algebra.get("algebra")
        )

    if algebra is None and isinstance(series, SeriesResult):
        algebra = series.algebra

    eff_slansky = (
        (series.slansky if isinstance(series, SeriesResult) else False)
        if slansky is None
        else bool(slansky)
    )

    canon_alg = (
        canonicalize_algebra(algebra) if isinstance(algebra, str) else None
    )

    eff_limit = (
        order
        if order is not None
        else max_t
        if max_t is not None
        else max_order
    )

    g_var = _resolve_grading_var(series, grading_var)
    order_meta = series.order if isinstance(series, SeriesResult) else None

    deg_pairs: list[tuple[Any, Any]] = []
    if isinstance(series, SeriesResult):
        if series._decompositions is not None and eff_slansky == series.slansky:
            lim_sym = (
                sp.nsimplify(eff_limit, rational=True)
                if eff_limit is not None
                else None
            )
            deg_pairs = [
                (k, d)
                for k, d in sorted(series._decompositions.items())
                if lim_sym is None or k <= lim_sym
            ]
        elif algebra is not None:
            decomp_sr = series.decompose(
                alg_match_arg if alg_match_arg is not None else algebra,
                fugacities=fugacities,
                grading_var=g_var,
                slansky=eff_slansky,
                order=eff_limit,
                as_list=False,
            )
            if (
                isinstance(decomp_sr, SeriesResult)
                and decomp_sr._decompositions is not None
            ):
                deg_pairs = sorted(decomp_sr._decompositions.items())
            elif isinstance(decomp_sr, dict):
                deg_pairs = [(sp.Integer(0), decomp_sr)]
        else:
            raise ValueError(
                "When passing an undecomposed SeriesResult to "
                "highest_weight_generating_function, please specify 'algebra'."
            )
    elif isinstance(series, sp.Expr):
        if algebra is None:
            raise ValueError(
                "When passing a symbolic expression to "
                "highest_weight_generating_function, please specify 'algebra'."
            )
        deg_pairs = decompose_series_characters(
            series,
            fugacities=fugacities,
            algebra=alg_match_arg if alg_match_arg is not None else algebra,
            grading_var=g_var,
            slansky=eff_slansky,
            order=eff_limit,
            _return_deg_pairs=True,
        )
    elif isinstance(series, dict):
        if (
            series
            and all(isinstance(k, (int, float, sp.Basic)) for k in series)
            and all(isinstance(v, (dict, int)) for v in series.values())
        ):
            lim_sym = (
                sp.nsimplify(eff_limit, rational=True)
                if eff_limit is not None
                else None
            )
            deg_pairs = [
                (sp.nsimplify(k, rational=True), v)
                for k, v in sorted(series.items())
                if lim_sym is None or sp.nsimplify(k, rational=True) <= lim_sym
            ]
        else:
            deg_pairs = [(sp.Integer(0), series)]
    else:
        raw_list = list(series)
        if eff_limit is not None:
            raw_list = raw_list[: int(eff_limit) + 1]
        deg_pairs = [(sp.Integer(k), d) for k, d in enumerate(raw_list)]

    # Infer expected weight tuple length
    inferred_rank = _algebra_total_rank(algebra)
    if algebra is None and inferred_rank == 0:
        for _, order_dict in deg_pairs:
            if isinstance(order_dict, dict) and order_dict:
                first_w = _flatten_tuple(next(iter(order_dict.keys())))
                inferred_rank = len(first_w)
                break

    if (
        algebra is not None
        and inferred_rank == 0
        and (hw_fugacities is None or isinstance(hw_fugacities, str))
    ):
        hw_syms: list[sp.Symbol] = []
    elif hw_fugacities is None or hw_fugacities == "m":
        hw_syms = _default_hw_symbols(canon_alg or algebra, inferred_rank)
    elif isinstance(hw_fugacities, str):
        hw_syms = _resolve_symbol_list(
            sp.Integer(1),
            hw_fugacities,
            grading_var=g_var,
            expected_rank=inferred_rank if inferred_rank > 0 else None,
            default_prefix=hw_fugacities,
        )
    else:
        hw_syms = _resolve_symbol_list(
            sp.Integer(1),
            hw_fugacities,
            grading_var=g_var,
        )

    hwg_poly = sp.Integer(0)

    for k_deg, order_dict in deg_pairs:
        if not isinstance(order_dict, dict):
            if order_dict != 0:
                hwg_poly += sp.expand(order_dict * (g_var**k_deg))
            continue

        for weight, mult in order_dict.items():
            if mult == 0:
                continue

            flat_weight = _flatten_tuple(weight)

            if len(flat_weight) != len(hw_syms):
                raise ValueError(
                    f"Length of flattened weight {flat_weight} "
                    f"({len(flat_weight)}) does not match number of highest "
                    f"weight variables ({len(hw_syms)})."
                )

            term = (
                sp.Integer(mult) if isinstance(mult, int) else sp.sympify(mult)
            )
            for i, w_val in enumerate(flat_weight):
                term *= hw_syms[i] ** w_val

            hwg_poly += sp.expand(term * (g_var**k_deg))

    inferred_max_deg: Any = (
        max((k_d for k_d, _ in deg_pairs), default=0)
        if isinstance(series, (SeriesResult, sp.Expr, dict))
        else max(0, len(deg_pairs) - 1)
    )
    raw_out_order = (
        eff_limit
        if eff_limit is not None
        else order_meta
        if order_meta is not None
        else inferred_max_deg
    )
    is_int_raw_ord = (
        isinstance(raw_out_order, (int, sp.Integer))
        or (isinstance(raw_out_order, sp.Rational) and raw_out_order.q == 1)
        or (isinstance(raw_out_order, float) and raw_out_order.is_integer())
    )
    eff_out_order = int(raw_out_order) if is_int_raw_ord else raw_out_order
    double_charge_meta = (
        series.double_charge if isinstance(series, SeriesResult) else False
    )
    return SeriesResult(
        sp.expand(hwg_poly),
        grading_var=g_var,
        fugacities=hw_syms,
        order=eff_out_order,
        algebra=canon_alg,
        double_charge=double_charge_meta,
        slansky=eff_slansky,
    )


def hwg_to_hs(
    expr: Any,
    algebra: Any = None,
    hw_fugacities: Any = "m",
    fugacities: Any = None,
    grading_var: str | sp.Symbol | None = None,
    order: int | float | None = None,
    as_list: bool = False,
    max_t: int | float | None = None,
    max_order: int | float | None = None,
    slansky: bool | None = None,
) -> SeriesResult | list:
    """Invert an HWG function to reconstruct the refined Hilbert series.

    Because the character map does not distribute multiplicatively
    (chi_{lambda+rho} != chi_lambda chi_rho), reconstructing the
    physical Hilbert series requires isolating the weight tuple
    lambda = (lambda_1, ..., lambda_r) from each HWG monomial
    prod_{i=1..r} mu_i^{lambda_i} and evaluating the corresponding Weyl
    character polynomial chi_lambda(z).

    Args:
        expr (Any): HWG polynomial, rational generating function, symbolic
            string, numeric scalar, or coefficient sequence (`list` or
            `tuple`).
        algebra (str | list[str] | RootSpace | dict | None, optional): Lie
            algebra specification (e.g. `"E6"` or `"A2 + U1"`). Defaults to
            `None` (inferred from `expr.algebra` if available).
        hw_fugacities (str | Sequence[sp.Symbol | str], optional): Highest
            weight fugacity prefix (e.g. `"m"`) or symbol sequence. Defaults
            to `"m"`.
        fugacities (str | Sequence[sp.Symbol | str] | None, optional): Target
            character fugacities z_i (e.g. `"z"` or `[z1, z2]`). Defaults
            to `None` (generating `z1, ..., zr`).
        grading_var (str | sp.Symbol | None, optional): Grading variable `t`.
            Defaults to `None` (auto-detected).
        order (int | float | None, optional): Series expansion order when
            `expr` is a rational function or truncated polynomial. Defaults to
            `10` (or `expr.order`).
        as_list (bool, optional): If `True`, returns the list of coefficient
            polynomials by order. Defaults to `False`.
        max_t (int | float | None, optional): Alias for `order`. Defaults to
            `None`.
        max_order (int | float | None, optional): Alias for `order`. Defaults
            to `None`.
        slansky (bool | None, optional): Whether highest-weight exponents use
            Slansky Dynkin ordering. When `None`, inherits `expr.slansky` if
            `expr` is a `SeriesResult`, else `False`. Defaults to `None`.

    Returns:
        SeriesResult | list[sp.Expr]: Reconstructed refined Hilbert series.

    Raises:
        TypeError: If `expr` is a `bool`, contains `bool` coefficients, or
            cannot be coerced to a symbolic expression or coefficient
            sequence.
        ValueError: If `expr` is an empty or unparseable symbolic string, or
            if `algebra` is not specified and cannot be inferred from `expr`.
    """
    from mqtools.hilbert_series.result import _taylor_expand_rational
    from mqtools.liealgebras.characters import (
        RootSpace,
        canonicalize_algebra,
        irrep_character,
    )

    if isinstance(expr, bool):
        raise TypeError("hwg_to_hs does not accept bool input.")

    eff_slansky = (
        (expr.slansky if isinstance(expr, SeriesResult) else False)
        if slansky is None
        else bool(slansky)
    )
    dc_meta = expr.double_charge if isinstance(expr, SeriesResult) else False

    if isinstance(expr, str):
        s_clean = expr.strip()
        if not s_clean:
            raise ValueError("Empty expression string passed to hwg_to_hs.")
        try:
            raw_expr: Any = sp.sympify(s_clean)
        except (sp.SympifyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid symbolic expression passed to hwg_to_hs: {expr!r}"
            ) from exc
        if not isinstance(raw_expr, sp.Expr):
            raise TypeError(
                "Symbolic string passed to hwg_to_hs must evaluate to a "
                f"SymPy Expr, got {type(raw_expr).__name__}."
            )
    elif isinstance(expr, SeriesResult):
        raw_expr = expr.expr
    elif isinstance(expr, (list, tuple)):
        coerced_seq: list[sp.Expr] = []
        for item in expr:
            if isinstance(item, bool):
                raise TypeError(
                    "hwg_to_hs coefficient sequence cannot contain bool."
                )
            if isinstance(item, SeriesResult):
                c_item: Any = item.expr
            elif isinstance(item, str):
                it_clean = item.strip()
                if not it_clean:
                    raise ValueError(
                        "Empty expression string in hwg_to_hs sequence."
                    )
                try:
                    c_item = sp.sympify(it_clean)
                except (sp.SympifyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        "Invalid symbolic string in hwg_to_hs sequence: "
                        f"{item!r}"
                    ) from exc
            elif hasattr(item, "__sympy__") and callable(item.__sympy__):
                c_item = item.__sympy__()
            else:
                try:
                    c_item = sp.sympify(item, strict=True)
                except (sp.SympifyError, TypeError, ValueError) as exc:
                    raise TypeError(
                        "Unsupported coefficient type in hwg_to_hs sequence: "
                        f"{type(item).__name__}."
                    ) from exc
            if not isinstance(c_item, sp.Expr):
                raise TypeError(
                    "hwg_to_hs sequence items must coerce to SymPy Expr, "
                    f"got {type(c_item).__name__}."
                )
            coerced_seq.append(c_item)
        raw_expr = coerced_seq
    else:
        try:
            raw_expr = (
                expr.__sympy__()
                if hasattr(expr, "__sympy__") and callable(expr.__sympy__)
                else sp.sympify(expr, strict=True)
            )
        except (sp.SympifyError, TypeError, ValueError) as exc:
            raise TypeError(
                f"Unsupported expr type for hwg_to_hs: {type(expr).__name__}."
            ) from exc
        if not isinstance(raw_expr, sp.Expr):
            raise TypeError(
                "hwg_to_hs requires a symbolic expression or sequence, got "
                f"{type(expr).__name__}."
            )

    if isinstance(algebra, dict) and (
        "manifest_algebra" in algebra
        or "config" in algebra
        or "algebra" in algebra
    ):
        if hasattr(algebra, "_require_invertible_torus_map"):
            algebra._require_invertible_torus_map()
        algebra = (
            algebra.get("manifest_algebra")
            or algebra.get("config")
            or algebra.get("algebra")
        )
    if algebra is None and isinstance(expr, SeriesResult):
        algebra = expr.algebra
    if algebra is None:
        raise ValueError("Target 'algebra' must be specified for hwg_to_hs.")

    eff_order = (
        order
        if order is not None
        else max_t
        if max_t is not None
        else max_order
        if max_order is not None
        else expr.order
        if isinstance(expr, SeriesResult) and expr.order is not None
        else 10
    )

    g_var = _resolve_grading_var(raw_expr, grading_var)

    if isinstance(algebra, str):
        canon_alg = canonicalize_algebra(algebra)
        algebras: list[Any] = [
            a.strip() for a in canon_alg.split("+") if a.strip()
        ]
    elif isinstance(algebra, (list, tuple)):
        canon_alg = canonicalize_algebra(algebra)
        algebras = []
        for item in algebra:
            if isinstance(item, str):
                if item == "A0":
                    algebras.append("A0")
                else:
                    c_item = canonicalize_algebra(item)
                    algebras.extend(
                        a.strip() for a in c_item.split("+") if a.strip()
                    )
            else:
                algebras.append(item)
    elif isinstance(algebra, RootSpace):
        canon_alg = canonicalize_algebra(algebra)
        algebras = [algebra]
    else:
        algebras = [algebra]
        canon_alg = None

    total_rank = _algebra_total_rank(algebras)

    expr_for_syms = (
        raw_expr if not isinstance(raw_expr, list) else sp.Add(*raw_expr)
    )
    if total_rank == 0 and (
        hw_fugacities is None or isinstance(hw_fugacities, str)
    ):
        hw_syms = []
    elif (
        isinstance(expr, SeriesResult)
        and expr.fugacities
        and len(expr.fugacities) == total_rank
        and hw_fugacities in (None, "m")
    ):
        hw_syms = list(expr.fugacities)
    elif hw_fugacities in (None, "m"):
        default_syms = _default_hw_symbols(
            algebras, total_rank, expr=expr_for_syms
        )
        free_names = (
            {s.name for s in expr_for_syms.free_symbols}
            if hasattr(expr_for_syms, "free_symbols")
            else set()
        )
        default_names = {s.name for s in default_syms}
        legacy_names = {f"m{i + 1}" for i in range(total_rank)} | {
            f"m_{i + 1}" for i in range(total_rank)
        }
        if not (free_names & default_names) and (free_names & legacy_names):
            hw_syms = _resolve_symbol_list(
                expr_for_syms,
                "m",
                grading_var=g_var,
                expected_rank=total_rank if total_rank > 0 else None,
                default_prefix="m",
            )
        else:
            hw_syms = default_syms
    else:
        hw_syms = _resolve_symbol_list(
            expr_for_syms,
            hw_fugacities,
            grading_var=g_var,
            expected_rank=total_rank if total_rank > 0 else None,
            default_prefix="m" if isinstance(hw_fugacities, str) else "m",
        )

    if len(hw_syms) == 0 and (
        fugacities is None or isinstance(fugacities, str)
    ):
        fugs: list[sp.Symbol] = []
    elif fugacities is None:
        fugs = [
            sp.Symbol(f"z{i + 1}", positive=True) for i in range(len(hw_syms))
        ]
    else:
        fugs = _resolve_symbol_list(
            sp.Integer(1),
            fugacities,
            grading_var=g_var,
            expected_rank=len(hw_syms),
            default_prefix=fugacities if isinstance(fugacities, str) else "z",
        )

    def _replace_in_poly(poly_expr: Any) -> sp.Expr:
        """Replace HWG monomials prod_i mu_i^{lambda_i} with characters.

        Args:
            poly_expr (Any): Polynomial coefficient at a single t-order.

        Returns:
            sp.Expr: Expanded Weyl character sum in `fugs`.
        """
        p_exp = sp.expand(
            poly_expr.expr if isinstance(poly_expr, SeriesResult) else poly_expr
        )
        if p_exp == 0:
            return sp.Integer(0)

        terms = p_exp.args if p_exp.is_Add else [p_exp]

        res = sp.Integer(0)
        for term in terms:
            powers = term.as_powers_dict()
            weight = []
            coeff = sp.Integer(1)
            for var, p in powers.items():
                if var not in hw_syms:
                    coeff *= var**p

            for var in hw_syms:
                p_var = powers.get(var, 0)
                weight.append(
                    int(p_var)
                    if getattr(p_var, "is_Integer", isinstance(p_var, int))
                    else sp.nsimplify(p_var, rational=True)
                )

            weight_t = tuple(weight)

            char_val = sp.Integer(1)
            var_idx = 0
            weight_idx = 0
            for alg in algebras:
                if alg == "U1":
                    r = 1
                elif alg == "A0":
                    r = 0
                elif isinstance(alg, str):
                    r = RootSpace(alg).rank
                else:
                    r = int(alg.rank)

                w_sub = weight_t[weight_idx : weight_idx + r]
                v_sub = fugs[var_idx : var_idx + r]

                if r > 0:
                    char_val *= irrep_character(
                        alg, w_sub, v_sub, slansky=eff_slansky
                    ).expr
                else:
                    char_val *= 1

                weight_idx += r
                var_idx += r

            res += coeff * char_val
        return sp.expand(res)

    if isinstance(raw_expr, list):
        sliced_list = (
            raw_expr[: int(eff_order) + 1]
            if order is not None or max_t is not None or max_order is not None
            else raw_expr
        )
        coeffs = [_replace_in_poly(c) for c in sliced_list]
        if as_list:
            return coeffs
        total = sum(c * (g_var**k) for k, c in enumerate(coeffs))
        return SeriesResult(
            total,
            grading_var=g_var,
            fugacities=fugs,
            order=max(0, len(coeffs) - 1),
            algebra=canon_alg,
            double_charge=dc_meta,
            slansky=eff_slansky,
        )

    if raw_expr.has(g_var):
        asc = _extract_ascending_terms(raw_expr, g_var)
        if asc is None:
            series_expansion = _taylor_expand_rational(
                raw_expr, g_var, order=eff_order
            )
        else:
            series_expansion = raw_expr
    else:
        series_expansion = raw_expr

    series_expansion = sp.expand(series_expansion)
    asc = _extract_ascending_terms(series_expansion, g_var)

    if asc is not None:
        if any(d < 0 for d, c in asc if c != 0):
            raise ValueError(
                "hwg_to_hs does not support negative grading exponents."
            )
        lim_sym = sp.nsimplify(eff_order, rational=True)
        asc_lim = [(d, c) for d, c in asc if d <= lim_sym]
        if as_list:
            q_step = 1
            for d, _ in asc_lim:
                q_step = math.lcm(q_step, int(sp.Rational(d).q))
            has_explicit_ord = (
                order is not None or max_t is not None or max_order is not None
            )
            if q_step > 1:
                max_qx = (
                    int(math.floor(q_step * float(lim_sym) + 1e-12))
                    if has_explicit_ord
                    else max(
                        (
                            int(q_step * sp.Rational(d))
                            for d, _ in asc_lim
                            if d >= 0
                        ),
                        default=0,
                    )
                )
                cmap_qx = {
                    int(q_step * sp.Rational(d)): c for d, c in asc_lim
                }
                return [
                    _replace_in_poly(cmap_qx.get(k, sp.Integer(0)))
                    for k in range(max_qx + 1)
                ]
            max_d = max((int(d) for d, _ in asc_lim if d >= 0), default=0)
            cmap = {int(d): c for d, c in asc_lim}
            return [
                _replace_in_poly(cmap.get(k, sp.Integer(0)))
                for k in range(max_d + 1)
            ]

        total = sp.Integer(0)
        max_seen_rat: Any = sp.Integer(0)
        for deg_val, coeff_expr in asc_lim:
            total += _replace_in_poly(coeff_expr) * (g_var**deg_val)
            if deg_val > max_seen_rat:
                max_seen_rat = deg_val
        is_int_max = getattr(
            max_seen_rat, "is_Integer", isinstance(max_seen_rat, int)
        )
        out_ord: Any = (
            int(max_seen_rat)
            if is_int_max
            else float(max_seen_rat)
            if isinstance(max_seen_rat, sp.Rational) and max_seen_rat.q == 2
            else max_seen_rat
        )
        return SeriesResult(
            total,
            grading_var=g_var,
            fugacities=fugs,
            order=out_ord,
            algebra=canon_alg,
            double_charge=dc_meta,
            slansky=eff_slansky,
        )

    if series_expansion.has(g_var):
        try:
            max_deg = int(sp.degree(series_expansion, gen=g_var))
        except (sp.PolynomialError, TypeError, ValueError, AttributeError):
            max_deg = int(eff_order)
    else:
        max_deg = 0

    max_deg = min(max_deg, int(eff_order))

    coeffs = []
    for k in range(max_deg + 1):
        c = sp.expand(
            series_expansion.subs(g_var, 0)
            if k == 0
            else series_expansion.coeff(g_var, k)
        )
        coeffs.append(_replace_in_poly(c))

    if as_list:
        return coeffs

    total = sum(c * (g_var**k) for k, c in enumerate(coeffs))
    return SeriesResult(
        total,
        grading_var=g_var,
        fugacities=fugs,
        order=max_deg,
        algebra=canon_alg,
        double_charge=dc_meta,
        slansky=eff_slansky,
    )
