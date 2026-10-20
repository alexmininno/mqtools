r"""Highest Weight Generating (HWG) and inverse transformations.

Encodes representation-graded Hilbert series into rational generating functions
over highest weight fugacities, and inverts them back to character expansions.
"""

from __future__ import annotations

from typing import Any

import sympy as sp

from mqtools.hilbert_series.result import (
    SeriesResult,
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
            :class:`RootSpace` instance.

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


def highest_weight_generating_function(
    series: Any,
    hw_fugacities: Any = "m",
    grading_var: str | sp.Symbol | None = None,
    algebra: Any = None,
    fugacities: Any = None,
    slansky: bool = False,
) -> SeriesResult:
    r"""Construct the Highest Weight Generating (HWG) function.

    The HWG maps Lie algebra characters to scalar monomials spanned by highest
    weight fugacities $\mu_i$. Given a Hilbert series decomposed into
    irreducible representations:

    .. math::
        \mathcal{H}(t) =
        \sum_{k=0}^{\infty} \sum_{\lambda} c_{k,\lambda} \, \chi_\lambda t^k ,

    this function constructs the polynomial generating function:

    .. math::
        \mathrm{HWG}(t, \bm{\mu}) = \sum_{k=0}^{\infty} \sum_{\lambda}
        c_{k,\lambda} \left( \prod_{i=1}^{r} \mu_i^{\lambda_i} \right) t^k \, ,

    where $r$ is the algebra rank and $\lambda_i$ are the integer Dynkin
    labels.

    Args:
        series (list[dict] | dict | SeriesResult | sp.Expr): Order-by-order
            character decomposition list/dict, or a symbolic series (which is
            automatically decomposed when ``algebra`` is supplied or when
            ``series`` is a decomposed ``SeriesResult``).
        hw_fugacities (str | Sequence[sp.Symbol | str], optional): Highest
            weight fugacity prefix (e.g. ``"m"`` $\to [m_1, \dots, m_r]$) or
            explicit symbol sequence. Defaults to ``"m"``.
        grading_var (str | sp.Symbol | None, optional): Grading variable $t$.
            Defaults to ``None`` (resolved from ``series`` or ``"t"``).
        algebra (str | RootSpace | None, optional): Target Lie algebra used to
            decompose ``series`` when ``series`` is a symbolic expression.
            Defaults to ``None``.
        fugacities (Sequence[sp.Symbol | str] | str | None, optional): Source
            character fugacities used when decomposing a symbolic ``series``.
            Defaults to ``None`` (auto-detected).
        slansky (bool, optional): If ``True``, uses Slansky Dynkin label
            ordering during character decomposition. Defaults to ``False``.

    Returns:
        SeriesResult: Highest Weight Generating polynomial wrapped in
        ``SeriesResult``.

    Raises:
        ValueError: If an undecomposed ``SeriesResult`` or symbolic expression
            is passed without specifying ``algebra``, or if a weight tuple
            length mismatches the number of highest weight fugacity symbols.
    """
    from mqtools.hilbert_series.utils.utils import decompose_series_characters

    g_var = _resolve_grading_var(series, grading_var)
    order_meta = series.order if isinstance(series, SeriesResult) else None

    if isinstance(series, SeriesResult):
        if series._decompositions is not None:
            max_k = max(series._decompositions.keys(), default=-1)
            decomp_series = [
                series._decompositions.get(k, {}) for k in range(max_k + 1)
            ]
        elif algebra is not None:
            decomp_series = series.decompose(
                algebra,
                fugacities=fugacities,
                grading_var=g_var,
                slansky=slansky,
                as_list=True,
            )
            if isinstance(decomp_series, dict):
                decomp_series = [decomp_series]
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
        decomp_series = decompose_series_characters(
            series,
            fugacities=fugacities,
            algebra=algebra,
            grading_var=g_var,
            slansky=slansky,
        )
        if isinstance(decomp_series, dict):
            decomp_series = [decomp_series]
    elif isinstance(series, dict):
        if (
            series
            and all(isinstance(k, int) for k in series)
            and all(isinstance(v, (dict, int)) for v in series.values())
        ):
            max_k = max(series.keys())
            decomp_series = [series.get(k, {}) for k in range(max_k + 1)]
        else:
            decomp_series = [series]
    else:
        decomp_series = list(series)

    # Infer expected weight tuple length
    inferred_rank = _algebra_total_rank(algebra)
    if inferred_rank == 0:
        for order_dict in decomp_series:
            if isinstance(order_dict, dict) and order_dict:
                first_w = _flatten_tuple(next(iter(order_dict.keys())))
                inferred_rank = len(first_w)
                break

    if hw_fugacities is None:
        hw_fugacities = "m"

    if isinstance(hw_fugacities, str):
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

    for k, order_dict in enumerate(decomp_series):
        if not isinstance(order_dict, dict):
            if order_dict != 0:
                hwg_poly += sp.expand(order_dict * (g_var**k))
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

            term = sp.Integer(mult)
            for i, w_val in enumerate(flat_weight):
                term *= hw_syms[i] ** w_val

            hwg_poly += sp.expand(term * (g_var**k))

    return SeriesResult(
        sp.expand(hwg_poly),
        grading_var=g_var,
        fugacities=hw_syms,
        order=order_meta
        if order_meta is not None
        else max(0, len(decomp_series) - 1),
    )


def hwg_to_hs(
    expr: Any,
    algebra: Any,
    hw_fugacities: Any = "m",
    fugacities: Any = None,
    grading_var: str | sp.Symbol | None = None,
    order: int = 10,
    as_list: bool = False,
) -> SeriesResult | list:
    r"""Invert an HWG function to reconstruct the refined Hilbert series.

    Because the character map does not distribute multiplicatively
    ($\chi_{\lambda+\rho} \neq \chi_\lambda \chi_\rho$), reconstructing the
    physical Hilbert series requires isolating the weight tuple
    $\lambda = (\lambda_1, \dots, \lambda_r)$ from each HWG monomial
    $\prod_{i=1}^r \mu_i^{\lambda_i}$ and evaluating the corresponding Weyl
    character polynomial $\chi_{\lambda}(\bm{z})$.

    Args:
        expr (SeriesResult | sp.Expr | list[sp.Expr]): HWG polynomial, rational
            generating function, or coefficient list.
        algebra (str | list[str] | RootSpace): Lie algebra specification (e.g.
            ``"E6"`` or ``"A2 + U1"``).
        hw_fugacities (str | Sequence[sp.Symbol | str], optional): Highest
            weight fugacity prefix (e.g. ``"m"``) or symbol sequence. Defaults
            to ``"m"``.
        fugacities (str | Sequence[sp.Symbol | str] | None, optional): Target
            character fugacities $z_i$ (e.g. ``"z"`` or ``[z1, z2]``). Defaults
            to ``None`` (generating ``z1, ..., zr``).
        grading_var (str | sp.Symbol | None, optional): Grading variable $t$.
            Defaults to ``None`` (auto-detected).
        order (int, optional): Series expansion order when ``expr`` is a
            rational function. Defaults to ``10``.
        as_list (bool, optional): If ``True``, returns the list of coefficient
            polynomials by order. Defaults to ``False``.

    Returns:
        SeriesResult | list[sp.Expr]: Reconstructed refined Hilbert series.
    """
    from mqtools.liealgebras.characters import RootSpace, irrep_character

    raw_expr = expr.expr if isinstance(expr, SeriesResult) else expr
    g_var = _resolve_grading_var(expr, grading_var)

    if isinstance(algebra, str):
        algebras = [a.strip() for a in algebra.split("+") if a.strip()]
    elif isinstance(algebra, (list, tuple)):
        algebras = list(algebra)
    else:
        algebras = [algebra]

    total_rank = _algebra_total_rank(algebras)

    if hw_fugacities is None:
        hw_syms = _resolve_symbol_list(
            raw_expr if not isinstance(raw_expr, list) else sp.Add(*raw_expr),
            None,
            grading_var=g_var,
            expected_rank=total_rank if total_rank > 0 else None,
            default_prefix="m",
        )
    else:
        hw_syms = _resolve_symbol_list(
            raw_expr if not isinstance(raw_expr, list) else sp.Add(*raw_expr),
            hw_fugacities,
            grading_var=g_var,
            expected_rank=total_rank if total_rank > 0 else None,
            default_prefix="m" if isinstance(hw_fugacities, str) else "m",
        )

    if fugacities is None:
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
        r"""Replace HWG monomials $\prod_i \mu_i^{\lambda_i}$ with characters.

        Args:
            poly_expr (Any): Polynomial coefficient at a single $t$-order.

        Returns:
            sp.Expr: Expanded Weyl character sum in ``fugs``.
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
                weight.append(int(powers.get(var, 0)))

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
                    char_val *= irrep_character(alg, w_sub, v_sub).expr
                else:
                    char_val *= 1

                weight_idx += r
                var_idx += r

            res += coeff * char_val
        return sp.expand(res)

    if isinstance(raw_expr, list):
        coeffs = [_replace_in_poly(c) for c in raw_expr]
        if as_list:
            return coeffs
        total = sum(c * (g_var**k) for k, c in enumerate(coeffs))
        return SeriesResult(
            total,
            grading_var=g_var,
            fugacities=fugs,
            order=max(0, len(coeffs) - 1),
        )

    if raw_expr.has(g_var):
        try:
            is_poly = raw_expr.is_polynomial(g_var)
        except (sp.PolynomialError, TypeError, ValueError, AttributeError):
            is_poly = False

        if not is_poly:
            series_expansion = sp.series(
                raw_expr, g_var, 0, order + 1
            ).removeO()
        else:
            series_expansion = raw_expr
    else:
        series_expansion = raw_expr

    series_expansion = sp.expand(series_expansion)

    if series_expansion.has(g_var):
        try:
            max_deg = int(sp.degree(series_expansion, gen=g_var))
        except (sp.PolynomialError, TypeError, ValueError, AttributeError):
            max_deg = order
    else:
        max_deg = 0

    max_deg = min(max_deg, order)

    coeffs = []
    for k in range(max_deg + 1):
        c = sp.expand(series_expansion.coeff(g_var, k))
        coeffs.append(_replace_in_poly(c))

    if as_list:
        return coeffs

    total = sum(c * (g_var**k) for k, c in enumerate(coeffs))
    return SeriesResult(
        total,
        grading_var=g_var,
        fugacities=fugs,
        order=max_deg,
    )
