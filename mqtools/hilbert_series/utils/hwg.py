r"""Highest Weight Generating (HWG) and inverse transformations.

Encodes representation-graded Hilbert series into rational generating functions
over highest weight fugacities, and inverts them back to character expansions.
"""

import sympy as sp


def _flatten_tuple(t):
    """Recursively flattens a nested tuple or list into a single flat tuple."""
    if not isinstance(t, (tuple, list)):
        return (t,)
    res = []
    for item in t:
        if isinstance(item, (tuple, list)):
            res.extend(_flatten_tuple(item))
        else:
            res.append(item)
    return tuple(res)


def highest_weight_generating_function(
    decomp_series, hw_fugacities, grading_var=None
):
    r"""Constructs unrefined Highest Weight Generating (HWG) function.

    The HWG acts as a projection that maps standard Lie algebra characters
    to scalar monomials spanned by highest weight fugacities $\mu_i$.
    Given a Hilbert series decomposed into irreducible representations:
    $$
    \mathcal{H}(t) =
    \sum_{k=0}^{\infty} \sum_{\lambda} c_{k,\lambda} \chi_\lambda t^k,
    $$
    this algorithm constructs the scalar polynomial generating function:
    $$
    \text{HWG}(t, \bm{\mu}) = \sum_{k=0}^{\infty} \sum_{\lambda}
    c_{k,\lambda} \left( \prod_{i=1}^{r} \mu_i^{\lambda_i} \right) t^k
    $$
    where $r$ is the algebra rank and $\lambda_i$ are the integer Dynkin
    labels. The resulting HWG is mathematically vital because executing the
    Plethystic Logarithm directly on this scalar polynomial trivially yields
    the highest weight representations governing the moduli space's free
    generators and relations without incurring the heavy combinatorial
    overhead of evaluating discrete algebraic tensor plethystics.

    Args:
        decomp_series (List[Dict[Tuple[int, ...], int]] | Dict[...]): The
            order-by-order decomposition mapping irreducible weight tuples
            $\lambda$ to integer multiplicities $c_{k,\lambda}$.
        hw_fugacities (List[sp.Symbol]): The array of highest weight fugacities
            $[\mu_1, \ldots, \mu_r]$ corresponding to the simple roots.
        grading_var (sp.Symbol, optional): The topological or grading
            fugacity (defaults to `t`).

    Returns:
        sp.Expr: The algebraic Highest Weight Generating polynomial.
    """
    if grading_var is None:
        grading_var = sp.Symbol("t")

    if isinstance(decomp_series, dict):
        decomp_series = [decomp_series]

    hwg_poly = sp.Integer(0)

    for k, order_dict in enumerate(decomp_series):
        if not isinstance(order_dict, dict):
            # Constant scalar, e.g. 1 at order 0
            if order_dict != 0:
                hwg_poly += sp.expand(order_dict * (grading_var**k))
            continue

        for weight, mult in order_dict.items():
            if mult == 0:
                continue

            flat_weight = _flatten_tuple(weight)

            if len(flat_weight) != len(hw_fugacities):
                raise ValueError(
                    f"Length of flattened weight {flat_weight} "
                    f"({len(flat_weight)}) does not match number of highest "
                    f"weight variables ({len(hw_fugacities)})."
                )

            term = sp.Integer(mult)
            for i, w_val in enumerate(flat_weight):
                term *= hw_fugacities[i] ** w_val

            hwg_poly += sp.expand(term * (grading_var**k))

    return sp.expand(hwg_poly)


def hwg_to_hs(
    expr,
    algebra,
    hw_fugacities,
    fugacities=None,
    grading_var=None,
    order=10,
    as_list=False,
):
    r"""Inverts HWG mapping to reconstruct algebraic Hilbert series.

    Because the character homomorphism does not distribute multiplicatively:
    $$\chi_{\lambda+\rho} \neq \chi_\lambda \chi_\rho,$$
    reconstructing the physical Hilbert series requires isolating the exact
    tuple representation $\lambda = (\lambda_1, \ldots, \lambda_r)$ from the
    scalar HWG monomials $\prod \mu_i^{\lambda_i}$ before execution. This
    function systematically partitions the combined exponents back into
    discrete Dynkin label tuples and evaluates them as standard Weyl
    character polynomials $\chi_{\lambda}(\bm{z})$ for the specified
    semisimple product algebras $\mathcal{G} = \bigotimes \mathcal{G}_a$.

    Args:
        expr (sp.Expr | List[sp.Expr]): The unrefined HWG scalar polynomial,
            rational function, or its ordered coefficient array.
        algebra (str | List[str]): The Lie algebra specification (e.g.,
            `"E6"` or `"A2 + U1"`).
        hw_fugacities (List[sp.Symbol]): The array of highest weight fugacities
            $\mu_i$ currently spanning the expression.
        fugacities (List[sp.Symbol], optional): The array of refined
            character fugacities $z_i$ to inject into the restored
            polynomials.
        grading_var (sp.Symbol, optional): The topological grading fugacity
            (defaults to `t`).
        order (int): The expansion cutoff limit if `expr` is provided as an
            unexpanded rational function.
        as_list (bool): If `True`, bypasses series recombination and
            returns explicit order-by-order arrays.

    Returns:
        sp.Expr | List[sp.Expr]: The exact refined Hilbert series (or its
            Plethystic Logarithm) written in Weyl character notation.
    """
    import sympy as sp

    from mqtools.liealgebras.characters import RootSpace, irrep_character

    if grading_var is None:
        grading_var = sp.Symbol("t")

    if fugacities is None:
        fugacities = [sp.Symbol(f"z{i + 1}") for i in range(len(hw_fugacities))]

    if isinstance(algebra, str):
        algebras = [a.strip() for a in algebra.split("+")]
    else:
        algebras = algebra

    def _replace_in_poly(poly):
        poly = sp.expand(poly)
        if poly == 0:
            return sp.Integer(0)

        terms = poly.args if poly.is_Add else [poly]

        res = sp.Integer(0)
        for term in terms:
            powers = term.as_powers_dict()
            weight = []
            coeff = sp.Integer(1)
            for var, p in powers.items():
                if var in hw_fugacities:
                    pass
                else:
                    coeff *= var**p

            for var in hw_fugacities:
                weight.append(int(powers.get(var, 0)))

            weight = tuple(weight)

            char_val = sp.Integer(1)
            var_idx = 0
            weight_idx = 0
            for alg in algebras:
                if alg == "U1":
                    r = 1
                elif alg == "A0":
                    r = 0
                else:
                    r = RootSpace(alg).rank

                w_sub = weight[weight_idx : weight_idx + r]
                v_sub = fugacities[var_idx : var_idx + r]

                if r > 0:
                    char_val *= irrep_character(alg, w_sub, v_sub)
                else:
                    char_val *= 1

                weight_idx += r
                var_idx += r

            res += coeff * char_val
        return sp.expand(res)

    if isinstance(expr, list):
        coeffs = [_replace_in_poly(c) for c in expr]
        if as_list:
            return coeffs
        else:
            return sum(c * (grading_var**k) for k, c in enumerate(coeffs))

    if expr.has(grading_var):
        try:
            is_poly = expr.is_polynomial(grading_var)
        except (sp.PolynomialError, TypeError, ValueError, AttributeError):
            is_poly = False

        if not is_poly:
            series_expansion = sp.series(
                expr, grading_var, 0, order + 1
            ).removeO()
        else:
            series_expansion = expr
    else:
        series_expansion = expr

    series_expansion = sp.expand(series_expansion)

    if series_expansion.has(grading_var):
        try:
            max_deg = int(sp.degree(series_expansion, gen=grading_var))
        except (sp.PolynomialError, TypeError, ValueError, AttributeError):
            max_deg = order
    else:
        max_deg = 0

    max_deg = min(max_deg, order)

    coeffs = []
    for k in range(max_deg + 1):
        c = sp.expand(series_expansion.coeff(grading_var, k))
        coeffs.append(_replace_in_poly(c))

    if as_list:
        return coeffs
    else:
        return sum(c * (grading_var**k) for k, c in enumerate(coeffs))
