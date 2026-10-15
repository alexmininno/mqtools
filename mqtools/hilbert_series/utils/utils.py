r"""Fugacity substitution and character decomposition helpers for graded series.

Provides utilities for rewriting polynomial series in terms of root fugacities
and decomposing graded expansions into irreducible Lie algebra representations.
"""

import sympy as sp


def rewrite_in_fugacities(series, fugacity_map):
    """Rewrites a series in terms of new fugacities using a substitution map.

    Handles lists of coefficients (like the output of HS or PL up to some
    order) or single sympy expressions, gracefully bypassing constants
    (integers/floats) that don't have a `.subs` method.

    Args:
        series: A single sympy expression, or a list of expressions/numbers.
        fugacity_map (dict): A dictionary mapping old variables to new
            expressions.

    Returns:
        The rewritten series in the same format as the input.
    """
    if isinstance(series, list):
        return [
            c.subs(fugacity_map) if hasattr(c, "subs") else c for c in series
        ]
    else:
        return series.subs(fugacity_map) if hasattr(series, "subs") else series


def decompose_series_characters(series, fugacities, algebra, grading_var=None):
    """Decomposes a graded series into Lie algebra representations.

    Decomposes order by order into irreducible representations.

    Args:
        series: A single sympy expression or a list of graded polynomials
            (e.g. from PL or HS).
        fugacities (list): The character variables (fugacities) associated
            with the algebra.
        algebra (str or RootSpace): The target algebra, e.g. "E6".
        grading_var (sympy.Symbol, optional): The grading variable (e.g. t)
            to expand the polynomial over. If provided and `series` is a
            polynomial, returns a list of decompositions up to the max
            degree. If None and `series` is a polynomial with 't' as a free
            symbol, defaults to 't'.

    Returns:
        The decomposed series, where polynomials are replaced by
        dictionaries mapping Dynkin labels (tuples) to integer
        multiplicities. Constant integer/float coefficients (like 0 or 1)
        are preserved as scalars.
    """
    import sympy as sp

    from mqtools.liealgebras.characters import (
        character_decomposition,
    )

    def _decompose(c):
        if c == 0 or c == 1 or isinstance(c, (int, float)):
            return c
        try:
            return character_decomposition(c, fugacities, algebra)
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            ZeroDivisionError,
        ) as e:
            import warnings

            warnings.warn(f"Failed to decompose character: {e}", stacklevel=2)
            return c

    if isinstance(series, list):
        return [_decompose(c) for c in series]

    # If not a list, treat it as a polynomial
    if grading_var is None:
        t_sym = sp.Symbol("t")
        if hasattr(series, "free_symbols") and t_sym in series.free_symbols:
            grading_var = t_sym

    if grading_var is not None and hasattr(series, "coeff"):
        series = sp.expand(series)
        max_deg = sp.degree(series, gen=grading_var)

        # sp.degree returns -oo for 0, check if it's an integer
        if hasattr(max_deg, "is_number") and max_deg.is_number and max_deg >= 0:
            return [
                _decompose(series.coeff(grading_var, k))
                for k in range(int(max_deg) + 1)
            ]

    return _decompose(series)


def collect_expansion(expr, grading_var=None):
    """Collects terms in an expanded Hilbert Series with respect to a variable.

    Simplifies powers (including fractional and negative), expands
    coefficients, and collects the variable. Equivalent to Mathematica's
    Collect[expr, grading_var].

    Args:
        expr: Expanded Hilbert series expression.
        grading_var: SymPy symbol for the grading variable. Defaults to ``t``.

    Returns:
        SymPy expression collected in powers of ``grading_var``.
    """
    import sympy as sp

    if grading_var is None:
        grading_var = sp.Symbol("t")

    # Ensure fractional powers over topological fugacities are simplified
    expr, reps = sp.posify(expr)
    expr = expr.subs(reps)

    expr = sp.powsimp(expr)
    collected = sp.collect(expr, grading_var, evaluate=False)

    if isinstance(collected, dict):
        terms = []
        for p, coeff in collected.items():
            terms.append(sp.expand(coeff) * p)
        res = sp.Add(*terms) if terms else sp.Integer(0)
    else:
        # If collect didn't return a dict (e.g. no grading_var), just expand
        res = sp.expand(collected)

    return res


def omega_z2_replace(expr, omega_var):
    """Replaces integer powers of a Z2 symmetry fugacity with Z2 equivalents.

    omega^n -> omega if n is odd else 1.
    Equivalent to replacing omega^2 -> 1 iteratively.
    """
    return expr.replace(
        lambda e: e.is_Pow and e.base == omega_var and e.exp.is_Integer,
        lambda e: omega_var if e.exp % 2 != 0 else 1,
    )


# Backward compatibility (deprecated, will be removed in a future release)
omega_Z2_replace = omega_z2_replace  # noqa: N816


def to_latex(expr):
    """Converts a sympy polynomial/expression to LaTeX.

    Variables with numbering (e.g., z0, z1, x_1) will be properly formatted
    with subscripts.
    """
    import re

    import sympy as sp

    t = sp.Symbol("t")

    expr = sp.powsimp(expr)
    collected = sp.collect(expr, t, evaluate=False)

    if isinstance(collected, dict):
        res = sp.Integer(0)
        for p, coeff in collected.items():
            res += sp.expand(coeff) * p
    else:
        res = sp.expand(collected)

    replacements = {}
    for sym in res.free_symbols:
        match = re.fullmatch(r"([a-zA-Z]+)_?(\d+)", sym.name)
        if match:
            new_name = f"{match.group(1)}_{match.group(2)}"
            if new_name != sym.name:
                replacements[sym] = sp.Symbol(new_name)

    if replacements:
        res = res.subs(replacements)

    return sp.latex(res, order="rev-lex")


def to_mathematica(expr):
    """Converts a sympy polynomial/expression to Mathematica syntax.

    Variables with numbering (e.g., z0, z1, x_1) will be properly formatted
    as arrays (e.g., z[0]).
    """
    import re

    import sympy as sp
    from sympy.printing.mathematica import mathematica_code

    t = sp.Symbol("t")

    expr = sp.powsimp(expr)
    collected = sp.collect(expr, t, evaluate=False)

    if isinstance(collected, dict):
        res = sp.Integer(0)
        for p, coeff in collected.items():
            res += sp.expand(coeff) * p
    else:
        res = sp.expand(collected)

    replacements = {}
    for sym in res.free_symbols:
        match = re.fullmatch(r"([a-zA-Z]+)_?(\d+)", sym.name)
        if match:
            func = sp.Function(match.group(1))
            replacements[sym] = func(int(match.group(2)))

    if replacements:
        res = res.subs(replacements)

    return mathematica_code(res)


def _detect_palindromic_prefix(coeffs, max_order):
    """Checks if a truncated coefficient array is a palindromic prefix.

    Checks if `coeffs` (up to `max_order`) is the prefix of a palindromic
    (or anti-palindromic) array of some degree D.
    If it is, returns (True, D, sign, full_reconstructed_coeffs).
    """
    # We search for a true degree D from 0 to 2*max_order - 1.
    for D in range(2 * max_order):
        # check palindromic
        pal_ok = True
        pal_checked = 0
        for i in range(max_order + 1):
            j = D - i
            if i < j <= max_order:
                pal_checked += 1
                if coeffs[i] != coeffs[j]:
                    pal_ok = False
                    break

        if pal_ok and pal_checked > 0:
            full_coeffs = [0] * (D + 1)
            for i in range(D + 1):
                if i <= max_order:
                    full_coeffs[i] = coeffs[i]
                else:
                    full_coeffs[i] = coeffs[D - i]

            return True, D, 1, full_coeffs

        # check anti-palindromic
        anti_ok = True
        anti_checked = 0
        for i in range(max_order + 1):
            j = D - i
            if i < j <= max_order:
                anti_checked += 1
                if coeffs[i] != -coeffs[j]:
                    anti_ok = False
                    break
        if anti_ok and anti_checked > 0:
            full_coeffs = [0] * (D + 1)
            for i in range(D + 1):
                if i <= max_order:
                    full_coeffs[i] = coeffs[i]
                else:
                    full_coeffs[i] = -coeffs[D - i]
            return True, D, -1, full_coeffs

    return False, 0, 0, None


def _yield_a_vals(generators, max_sum):
    if not generators:
        yield ()
        return

    k = len(generators)

    def recurse(idx, remaining_sum):
        if idx == k - 1:
            if remaining_sum <= generators[idx][1]:
                yield (remaining_sum,)
            return
        for a in range(min(remaining_sum, generators[idx][1]) + 1):
            for tail in recurse(idx + 1, remaining_sum - a):
                yield (a,) + tail

    for s in range(max_sum + 1):
        yield from recurse(0, s)


def _poly_mul_trunc(c1, c2, max_order):
    res = [0] * (max_order + 1)
    for i in range(len(c1)):
        if c1[i] == 0:
            continue
        for j in range(len(c2)):
            if i + j > max_order:
                break
            res[i + j] += c1[i] * c2[j]
    return res


def _binomial_expansion(a, d, max_order):
    import math

    res = [0] * (max_order + 1)
    # (1 - x^d)^a = sum_{k=0}^a binom(a, k) (-1)^k x^{d*k}
    for k in range(a + 1):
        deg = d * k
        if deg > max_order:
            break
        coeff = math.comb(a, k)
        if k % 2 == 1:
            coeff = -coeff
        res[deg] = coeff
    return res


def resume_it(
    expr, grading_var=None, max_order=None, min_zeros=0, max_denom_power=50
):
    """Reconstructs the rational function form of a truncated polynomial.

    Attempts to reconstruct an unrefined Hilbert Series such that its
    numerator is palindromic. It can aggressively mirror partial
    palindromes to find the full function.

    Args:
        expr: A sympy polynomial in `grading_var`.
        grading_var: SymPy symbol for the grading variable. Defaults to ``t``.
        max_order: The maximum order the polynomial is truncated to. If None,
            uses degree of `expr`.
        min_zeros: The minimum number of identically zero terms at the end of
            the polynomial required to confidently declare it terminates.
        max_denom_power: The maximum sum of exponents in the trial denominator
            to prevent combinatorial explosion.
    """
    from .plethystics import pl

    if grading_var is None:
        grading_var = sp.Symbol("t")

    expr = sp.expand(expr)
    if max_order is None:
        max_order = sp.degree(expr, gen=grading_var)

    coeffs = [expr.coeff(grading_var, i) for i in range(max_order + 1)]
    min_degree = 0
    while min_degree <= max_order and coeffs[min_degree] == 0:
        min_degree += 1

    if min_degree > max_order:
        return sp.Integer(0)

    leading_coeff = coeffs[min_degree]
    factor = leading_coeff * grading_var**min_degree

    # poly_norm is normalized to start with 1
    poly_norm = sp.expand(expr / factor)

    # We only take the PL of poly_norm up to the remaining known order
    order_limit = max_order - min_degree
    pl_res = pl(poly_norm, [grading_var], order=order_limit)
    pl_res = sp.expand(pl_res)

    # Extract generators (positive coefficients in PL)
    generators = []
    for i in range(1, order_limit + 1):
        c = pl_res.coeff(grading_var, i)
        if c > 0:
            generators.append((i, int(c)))

    poly_norm_coeffs = [
        int(poly_norm.coeff(grading_var, i)) for i in range(order_limit + 1)
    ]

    # We yield combinations of powers for denominators bounded by
    # max_denom_power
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

        pal, _D, _sign, full_coeffs = _detect_palindromic_prefix(
            num_coeffs, order_limit
        )

        if pal:
            # We found a prefix that matches a palindrome.
            # Reconstruct the numerator symbolically
            full_num = sum(
                c * grading_var**i for i, c in enumerate(full_coeffs)
            )

            # Construct the final denominator symbolically for the output
            denom = sp.Integer(1)
            for (d, _c), a in zip(generators, a_vals, strict=False):
                if a > 0:
                    denom *= (1 - grading_var**d) ** a
            return factor * (full_num / denom)

    return None
