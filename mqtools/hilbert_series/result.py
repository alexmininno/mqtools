"""Symbolic power series container and algebraic manipulation interface.

Provides `SeriesResult`, a SymPy-interoperable wrapper for moduli space
Hilbert series, plethystic generating functions, and Lie algebra characters.
Enforces ascending-degree display in the grading variable `t` and exposes
fluent methods for coefficient extraction, fugacity specialization, plethystic
operations, character decomposition, highest weight generating functions, and
Molien--Weyl / discrete group integration.
"""

from __future__ import annotations

import contextlib
import math
import re
from collections.abc import Iterator, Sequence
from typing import Any

import sympy as sp


def _resolve_grading_var(
    expr: sp.Expr | Any, grading_var: str | sp.Symbol | None = None
) -> sp.Symbol:
    """Resolve the grading variable symbol against free symbols.

    Args:
        expr (sp.Expr | Any): Target symbolic expression or `SeriesResult`.
        grading_var (str | sp.Symbol | None, optional): Explicit grading symbol
            or variable name. Defaults to `None` (which resolves to `"t"`).

    Returns:
        sp.Symbol: Matching `sp.Symbol` instance.
    """
    if isinstance(expr, SeriesResult):
        if grading_var is None:
            return expr.grading_var
        expr = expr.expr

    target_name = "t" if grading_var is None else str(grading_var)
    if hasattr(expr, "free_symbols"):
        for s in expr.free_symbols:
            if s.name == target_name:
                return s
    if isinstance(grading_var, sp.Symbol):
        return grading_var
    return sp.Symbol(target_name, positive=True)


def _resolve_symbol_list(
    expr: sp.Expr | Any,
    symbols_spec: Any,
    grading_var: sp.Symbol | None = None,
    expected_rank: int | None = None,
    default_prefix: str = "z",
) -> list[sp.Symbol]:
    """Coerce a user-supplied fugacity specification into an ordered list.

    Supports `None` (auto-detecting non-grading free symbols), a string prefix
    such as `"x"` (generating `[x1, ..., xr]`), a comma/space-delimited
    string `"x1, x2"`, or an iterable of strings and `sp.Symbol` objects.

    Args:
        expr (sp.Expr | Any): Expression whose free symbols are matched by name.
        symbols_spec (Any): Fugacity specification.
        grading_var (sp.Symbol | None, optional): Grading variable excluded from
            automatic symbol detection. Defaults to `None`.
        expected_rank (int | None, optional): Algebra rank r used when
            expanding a string prefix or validating auto-detected symbols.
            Defaults to `None`.
        default_prefix (str, optional): Prefix used when no free symbols exist
            and `expected_rank` is known. Defaults to `"z"`.

    Returns:
        list[sp.Symbol]: Ordered list of resolved `sp.Symbol` instances.

    Raises:
        ValueError: If `expected_rank` is specified and auto-detected
            fugacities do not match the expected count.
    """
    raw_expr = expr.expr if isinstance(expr, SeriesResult) else expr
    g_var = _resolve_grading_var(expr, grading_var)
    free_by_name: dict[str, sp.Symbol] = {}
    if hasattr(raw_expr, "free_symbols"):
        for s in raw_expr.free_symbols:
            free_by_name[s.name] = s

    def _lookup_sym(name: str) -> sp.Symbol:
        """Resolves a symbol name against free symbols in `expr`.

        Args:
            name (str): Target symbol name.

        Returns:
            sp.Symbol: Matched free symbol or a positive `sp.Symbol`.
        """
        if name in free_by_name:
            return free_by_name[name]
        m_sep = re.fullmatch(r"([a-zA-Z]+)_(\d+)", name)
        if m_sep:
            alt = f"{m_sep.group(1)}{m_sep.group(2)}"
            if alt in free_by_name:
                return free_by_name[alt]
        m_nosep = re.fullmatch(r"([a-zA-Z]+)(\d+)", name)
        if m_nosep:
            alt = f"{m_nosep.group(1)}_{m_nosep.group(2)}"
            if alt in free_by_name:
                return free_by_name[alt]
        return sp.Symbol(name, positive=True)

    def _natural_key(sym: sp.Symbol) -> tuple:
        """Constructs a natural alphanumeric sort key for a SymPy symbol.

        Args:
            sym (sp.Symbol): Symbol to sort.

        Returns:
            tuple: Alternating string and integer token tuple.
        """
        parts = re.split(r"(\d+)", sym.name)
        return tuple(int(p) if p.isdigit() else p for p in parts)

    if symbols_spec is None:
        if isinstance(expr, SeriesResult) and expr.fugacities:
            candidates = [
                _lookup_sym(s.name)
                for s in expr.fugacities
                if s.name != g_var.name
            ]
        else:
            candidates = sorted(
                [s for s in free_by_name.values() if s.name != g_var.name],
                key=_natural_key,
            )
        if expected_rank is not None and len(candidates) == 0:
            return [
                _lookup_sym(f"{default_prefix}{i + 1}")
                for i in range(expected_rank)
            ]
        if expected_rank is not None and 0 < len(candidates) < expected_rank:
            m_pref = re.match(r"^([a-zA-Z]+)", candidates[0].name)
            pref = m_pref.group(1) if m_pref else default_prefix
            existing = {s.name for s in candidates}
            idx = 1
            while len(candidates) < expected_rank:
                cname = f"{pref}{idx}"
                if cname not in existing:
                    candidates.append(_lookup_sym(cname))
                    existing.add(cname)
                idx += 1
            return candidates
        if expected_rank is not None and len(candidates) != expected_rank:
            raise ValueError(
                f"Expected {expected_rank} fugacity variables for the target "
                f"algebra, but auto-detected {len(candidates)}: {candidates}. "
                f"Please pass 'fugacities' explicitly."
            )
        return candidates

    if isinstance(symbols_spec, sp.Symbol):
        return [_lookup_sym(symbols_spec.name)]

    if isinstance(symbols_spec, str):
        s_clean = symbols_spec.strip()
        if "," in s_clean or " " in s_clean:
            names = [
                tok.strip()
                for tok in re.split(r"[,\s]+", s_clean)
                if tok.strip()
            ]
            return [_lookup_sym(name) for name in names]
        if s_clean in free_by_name and (
            expected_rank is None or expected_rank == 1
        ):
            return [free_by_name[s_clean]]
        if expected_rank is not None:
            if expected_rank == 1 and re.fullmatch(r"[a-zA-Z]+_?\d+", s_clean):
                return [_lookup_sym(s_clean)]
            # Check if symbols like x1..xr or x_1..x_r are in free_by_name
            cand_no_sep = [f"{s_clean}{i + 1}" for i in range(expected_rank)]
            cand_sep = [f"{s_clean}_{i + 1}" for i in range(expected_rank)]
            if all(c in free_by_name for c in cand_sep):
                return [free_by_name[c] for c in cand_sep]
            if all(c in free_by_name for c in cand_no_sep):
                return [free_by_name[c] for c in cand_no_sep]
            if expected_rank == 1 and s_clean in free_by_name:
                return [free_by_name[s_clean]]
            return [
                _lookup_sym(f"{s_clean}{i + 1}") for i in range(expected_rank)
            ]
        # No expected_rank: match prefix against free_symbols if possible
        if s_clean in free_by_name:
            return [free_by_name[s_clean]]
        if re.fullmatch(r"[a-zA-Z]+_?\d+", s_clean):
            return [_lookup_sym(s_clean)]
        prefix_matches = sorted(
            [
                sym
                for name, sym in free_by_name.items()
                if name != g_var.name
                and re.fullmatch(rf"{re.escape(s_clean)}_?\d+", name)
            ],
            key=_natural_key,
        )
        if prefix_matches:
            return prefix_matches
        return [_lookup_sym(s_clean)]

    if isinstance(symbols_spec, (list, tuple, set)):
        out = []
        for item in symbols_spec:
            if isinstance(item, sp.Symbol):
                out.append(_lookup_sym(item.name))
            elif isinstance(item, str):
                out.append(_lookup_sym(item))
            else:
                out.append(item)
        return out

    return [symbols_spec]


def _extract_ascending_terms(
    expr: sp.Expr, grading_var: sp.Symbol
) -> list[tuple[int | sp.Rational, sp.Expr]] | None:
    """Decompose a polynomial or Laurent series in `grading_var`.

    Args:
        expr (sp.Expr): Symbolic expression to decompose.
        grading_var (sp.Symbol): Grading variable `t`.

    Returns:
        list[tuple[int | sp.Rational, sp.Expr]] | None: List of
        `(degree, coeff)` pairs sorted in ascending order of `degree`, or
        `None` if `expr` is a non-Laurent rational function of
        `grading_var`.
    """
    is_sr = isinstance(expr, SeriesResult)
    if is_sr and grading_var == expr.grading_var:
        cached = getattr(expr, "_asc_terms_cache", False)
        if cached is not False:
            return cached

    expr_s = expr.expr if is_sr else expr
    if not isinstance(expr_s, sp.Basic):
        res: list[tuple[int | sp.Rational, sp.Expr]] | None = [
            (0, sp.sympify(expr_s))
        ]
        if is_sr and grading_var == expr.grading_var:
            expr._asc_terms_cache = res
        return res

    if not expr_s.has(grading_var):
        res = [(0, expr_s)]
        if is_sr and grading_var == expr.grading_var:
            expr._asc_terms_cache = res
        return res

    # Fast single-pass scan for expanded or collected Puiseux polynomials
    fast_buckets: dict[int | sp.Rational, list[sp.Expr]] = {}
    needs_expand_deg: set[int | sp.Rational] = set()
    fast_ok = True
    for term in sp.Add.make_args(expr_s):
        if not term.has(grading_var):
            fast_buckets.setdefault(0, []).append(term)
            continue
        deg_rat: int | sp.Rational = 0
        c_args: list[sp.Expr] = []
        has_add = False
        for arg in sp.Mul.make_args(term):
            if arg == grading_var:
                deg_rat += 1
            elif isinstance(arg, sp.Pow) and arg.base == grading_var:
                if arg.exp.is_Integer:
                    deg_rat += int(arg.exp)
                elif arg.exp.is_Rational:
                    deg_rat += sp.Rational(arg.exp)
                else:
                    fast_ok = False
                    break
            elif not arg.has(grading_var):
                if (
                    isinstance(arg, sp.Pow)
                    and not arg.base.is_Symbol
                    and not isinstance(arg.base, sp.Add)
                ):
                    arg = sp.powdenest(arg, force=True)
                elif isinstance(arg, sp.Add):
                    has_add = True
                c_args.append(arg)
            else:
                fast_ok = False
                break
        if not fast_ok:
            break
        deg_key: int | sp.Rational = (
            int(deg_rat)
            if isinstance(deg_rat, (int, sp.Integer))
            or (isinstance(deg_rat, sp.Rational) and deg_rat.q == 1)
            else deg_rat
        )
        c_term = sp.Mul(*c_args) if c_args else sp.Integer(1)
        if has_add and len(c_args) > 1:
            needs_expand_deg.add(deg_key)
        fast_buckets.setdefault(deg_key, []).append(c_term)

    if fast_ok:
        deg_to_coeff: dict[int | sp.Rational, sp.Expr] = {}
        for deg_key, bucket in fast_buckets.items():
            c_sum = sp.Add(*bucket)
            if deg_key in needs_expand_deg:
                c_sum = sp.expand(c_sum)
            if c_sum != 0:
                deg_to_coeff[deg_key] = c_sum
        res = (
            sorted(deg_to_coeff.items(), key=lambda item: float(item[0]))
            if deg_to_coeff
            else [(0, sp.Integer(0))]
        )
        if is_sr and grading_var == expr.grading_var:
            expr._asc_terms_cache = res
        return res

    # Fallback: check if rational function with grading_var in denominator
    _num, den = sp.fraction(sp.together(expr_s))
    if den.has(grading_var) and (
        isinstance(den, sp.Add)
        or any(
            (
                isinstance(arg, sp.Add)
                or (isinstance(arg, sp.Pow) and isinstance(arg.base, sp.Add))
            )
            and arg.has(grading_var)
            for arg in sp.Mul.make_args(den)
        )
    ):
        if is_sr and grading_var == expr.grading_var:
            expr._asc_terms_cache = None
        return None

    # Substitute grading_var = u^q_lcm to handle rational Puiseux powers cleanly
    u = sp.Dummy("u_grading", positive=True)
    try:
        expr_pos, reps = sp.posify(expr_s)
        expr_clean = sp.powsimp(expr_pos).subs(reps)
    except (ValueError, TypeError, sp.SympifyError):
        expr_clean = expr_s

    q_lcm = 2
    for pw in expr_clean.atoms(sp.Pow):
        if pw.base == grading_var:
            if pw.exp.is_Rational:
                q_lcm = math.lcm(q_lcm, int(sp.Rational(pw.exp).q))
            elif not pw.exp.is_Integer:
                if is_sr and grading_var == expr.grading_var:
                    expr._asc_terms_cache = None
                return None
        elif (
            pw.base.has(grading_var)
            and pw.exp.is_Rational
            and not pw.exp.is_Integer
        ):
            q_lcm = math.lcm(q_lcm, int(sp.Rational(pw.exp).q))

    f_u = sp.expand(expr_clean.subs(grading_var, u**q_lcm))
    collected = sp.collect(f_u, u, evaluate=False)
    if not isinstance(collected, dict):
        if is_sr and grading_var == expr.grading_var:
            expr._asc_terms_cache = None
        return None

    deg_to_coeff = {}
    for p_term, coeff in collected.items():
        if coeff.has(u) or coeff.has(grading_var):
            if is_sr and grading_var == expr.grading_var:
                expr._asc_terms_cache = None
            return None
        if p_term == 1:
            deg_qx = 0
        elif p_term == u:
            deg_qx = 1
        elif isinstance(p_term, sp.Pow) and p_term.base == u:
            if not p_term.exp.is_Integer:
                if is_sr and grading_var == expr.grading_var:
                    expr._asc_terms_cache = None
                return None
            deg_qx = int(p_term.exp)
        else:
            if is_sr and grading_var == expr.grading_var:
                expr._asc_terms_cache = None
            return None

        deg = (
            deg_qx // q_lcm
            if deg_qx % q_lcm == 0
            else sp.Rational(deg_qx, q_lcm)
        )
        c_exp = sp.expand(coeff)
        if c_exp.has(u) or c_exp.has(grading_var):
            if is_sr and grading_var == expr.grading_var:
                expr._asc_terms_cache = None
            return None
        if c_exp != 0:
            deg_to_coeff[deg] = c_exp

    res = (
        sorted(deg_to_coeff.items(), key=lambda item: float(item[0]))
        if deg_to_coeff
        else [(0, sp.Integer(0))]
    )
    if is_sr and grading_var == expr.grading_var:
        expr._asc_terms_cache = res
    return res


def _taylor_expand_rational(
    expr: sp.Expr,
    grading_var: sp.Symbol,
    order: int | float | None = None,
) -> sp.Expr:
    """Taylor-expand a rational expression in `grading_var` around zero.

    Substitutes `grading_var = u^2` to expand both integer and half-integer
    powers up to `grading_var^order`.

    Args:
        expr (sp.Expr): Symbolic expression to expand.
        grading_var (sp.Symbol): Grading variable `t`.
        order (int | float | None, optional): Maximum expansion degree in
            `grading_var`. Defaults to `10` when `None`.

    Returns:
        sp.Expr: Expanded polynomial or Puiseux series in `grading_var`.
    """
    eff_order = 10.0 if order is None else float(order)
    u = sp.Dummy("u_taylor", positive=True)
    try:
        expr_pos, reps = sp.posify(expr)
        expr_clean = sp.powsimp(expr_pos).subs(reps)
    except (ValueError, TypeError, sp.SympifyError):
        expr_clean = expr

    q_lcm = 2
    for pw in expr_clean.atoms(sp.Pow):
        if pw.base == grading_var and pw.exp.is_Rational:
            q_lcm = math.lcm(q_lcm, int(sp.Rational(pw.exp).q))

    f_u = sp.powsimp(expr_clean.subs(grading_var, u**q_lcm))
    u_max = max(0, int(math.floor(q_lcm * eff_order + 1e-12)))
    try:
        ser_u = sp.series(f_u, u, 0, u_max + 1).removeO()
        u_sub = grading_var ** sp.Rational(1, q_lcm)
        expanded = sp.expand(ser_u.subs(u, u_sub))
        if expanded.has(u):
            return sp.expand(expr)
        return expanded
    except (
        ValueError,
        TypeError,
        sp.PoleError,
        sp.SympifyError,
        NotImplementedError,
    ):
        return sp.expand(expr)


def _decompose_rational_ascending(
    expr: sp.Expr, grading_var: sp.Symbol
) -> tuple[sp.Expr, list[sp.Expr]] | None:
    """Decompose a rational expression into numerator and sorted denominator.

    Normalizes factor signs so each additive denominator factor has a positive
    leading term at `grading_var = 0`, and sorts denominator factors in
    ascending order of their lowest non-zero `grading_var` degree.

    Args:
        expr (sp.Expr): Symbolic rational expression.
        grading_var (sp.Symbol): Grading variable `t`.

    Returns:
        tuple[sp.Expr, list[sp.Expr]] | None: Tuple `(num, den_factors)` if
        `expr` is a rational function with `grading_var` in the denominator,
        otherwise `None`.
    """
    raw = expr.expr if isinstance(expr, SeriesResult) else sp.sympify(expr)
    if not isinstance(raw, sp.Basic):
        return None
    num, den = sp.fraction(raw)
    if den == 1:
        num, den = sp.fraction(sp.together(raw))
    if den == 1 or not den.has(grading_var):
        return None
    if _extract_ascending_terms(num, grading_var) is None:
        return None

    raw_factors = list(sp.Mul.make_args(den))
    norm_factors: list[sp.Expr] = []
    for fac in raw_factors:
        if (
            isinstance(fac, sp.Pow)
            and fac.exp.is_Integer
            and isinstance(fac.base, sp.Add)
        ):
            b_terms = _extract_ascending_terms(fac.base, grading_var)
            if (
                b_terms
                and b_terms[0][0] == 0
                and b_terms[0][1].is_number
                and b_terms[0][1] < 0
            ):
                norm_factors.append(sp.Pow(-fac.base, fac.exp, evaluate=False))
                if int(fac.exp) % 2 != 0:
                    num = -num
                continue
        elif isinstance(fac, sp.Add):
            b_terms = _extract_ascending_terms(fac, grading_var)
            if (
                b_terms
                and b_terms[0][0] == 0
                and b_terms[0][1].is_number
                and b_terms[0][1] < 0
            ):
                norm_factors.append(-fac)
                num = -num
                continue
        elif fac.is_Number and fac < 0:
            num = -num
            if fac != -1:
                norm_factors.append(-fac)
            continue
        norm_factors.append(fac)

    if not norm_factors:
        norm_factors = [sp.Integer(1)]

    def _den_factor_sort_key(fac: sp.Expr) -> tuple[int, float, float, str]:
        """Sort key ordering denominator factors by lowest `t`-degree.

        Args:
            fac (sp.Expr): Multiplicative denominator factor.

        Returns:
            tuple[int, float, float, str]: Ascending sort key tuple.
        """
        base = fac.base if isinstance(fac, sp.Pow) else fac
        if not base.has(grading_var):
            return (0, 0.0, 0.0, str(fac))
        b_terms = _extract_ascending_terms(base, grading_var)
        if not b_terms:
            return (2, 0.0, 0.0, str(fac))
        nz = [float(d) for d, _ in b_terms if d != 0]
        min_nz = min(nz) if nz else 0.0
        max_d = max(float(d) for d, _ in b_terms)
        return (1, min_nz, max_d, str(fac))

    norm_factors.sort(key=_den_factor_sort_key)
    return sp.expand(num), norm_factors


def _format_ascending_str(expr: sp.Expr, grading_var: sp.Symbol) -> str:
    """Format a series expression as a string in ascending powers of `t`.

    Args:
        expr (sp.Expr): Symbolic expression.
        grading_var (sp.Symbol): Grading variable `t`.

    Returns:
        str: Human-readable string with terms ordered from `t^0` upward.
    """
    terms = _extract_ascending_terms(expr, grading_var)
    if terms is None:
        rat_parts = _decompose_rational_ascending(expr, grading_var)
        if rat_parts is None:
            return str(expr)
        num, den_factors = rat_parts
        num_terms = _extract_ascending_terms(num, grading_var)
        num_s = _format_ascending_str(num, grading_var)
        if (
            (num_terms is not None and len(num_terms) > 1)
            or " + " in num_s
            or " - " in num_s
        ):
            num_s = f"({num_s})"

        fac_strs: list[str] = []
        for fac in den_factors:
            if isinstance(fac, sp.Pow):
                b_s = _format_ascending_str(fac.base, grading_var)
                b_terms = _extract_ascending_terms(fac.base, grading_var)
                if (
                    (b_terms is not None and len(b_terms) > 1)
                    or isinstance(fac.base, (sp.Add, sp.Mul, sp.Pow))
                    or " + " in b_s
                    or " - " in b_s
                ):
                    b_s = f"({b_s})"
                exp = fac.exp
                exp_s = (
                    f"({exp})"
                    if (isinstance(exp, sp.Rational) and exp.q != 1)
                    or exp.is_negative
                    else f"{exp}"
                )
                fac_strs.append(f"{b_s}**{exp_s}")
            else:
                f_s = _format_ascending_str(fac, grading_var)
                f_terms = _extract_ascending_terms(fac, grading_var)
                if (
                    (f_terms is not None and len(f_terms) > 1)
                    or isinstance(fac, sp.Add)
                    or " + " in f_s
                    or " - " in f_s
                ):
                    f_s = f"({f_s})"
                fac_strs.append(f_s)

        den_s = fac_strs[0] if len(fac_strs) == 1 else f"({'*'.join(fac_strs)})"
        return f"{num_s}/{den_s}"

    parts: list[str] = []
    t_name = grading_var.name
    for deg, coeff in terms:
        if coeff == 0:
            continue
        if deg == 0:
            parts.append(str(coeff))
            continue

        t_str = (
            t_name
            if deg == 1
            else f"{t_name}**({deg})"
            if isinstance(deg, sp.Rational) and deg.q != 1
            else f"{t_name}**{deg}"
        )

        if coeff == 1:
            parts.append(t_str)
        elif coeff == -1:
            parts.append(f"-{t_str}")
        elif isinstance(coeff, sp.Add):
            parts.append(f"({coeff})*{t_str}")
        else:
            parts.append(f"{coeff}*{t_str}")

    if not parts:
        return "0"

    out = parts[0]
    for p in parts[1:]:
        if p.startswith("-"):
            out += f" - {p[1:]}"
        else:
            out += f" + {p}"
    return out


class SeriesResult:
    """SymPy-compatible power series object for moduli space Hilbert series.

    Wraps a `sympy.Expr` representing a graded Hilbert series, plethystic
    logarithm, highest weight generating function, or Lie algebra character
    polynomial. Preserves full arithmetic and symbolic interoperability with
    SymPy via `_sympy_()` and attribute delegation while displaying series in
    ascending powers of the grading variable `t`:

        HS(t; z) = sum_{k >= 0} c_k(z) t^k

    Args:
        expr (sp.Expr | int | float | SeriesResult): Underlying symbolic
            expression.
        grading_var (str | sp.Symbol | None, optional): Grading variable symbol
            (defaults to `t`).
        fugacities (Sequence[sp.Symbol | str] | None, optional): Non-grading
            fugacity symbols present in the series. If `None`, auto-detected
            from `expr.free_symbols`.
        order (int | float | None, optional): Truncation degree in
            `grading_var`. Defaults to `None`.
        branch (str | None, optional): Moduli space branch identifier
            (`"coulomb"`, `"higgs"`, `"wreathed_coulomb"`,
            `"wreathed_higgs"`, or `None`).
        node_fugacities (dict[int, tuple[sp.Symbol, ...]] | None, optional):
            Mapping from quiver node indices to their associated fugacity
            symbols. Defaults to `None`.
        double_charge (bool, optional): Whether monopole R-charge exponents are
            doubled (t -> t^2). Defaults to `False`.
        slansky (bool, optional): Whether Dynkin labels or fundamental-weight
            fugacities follow Slansky ordering. Defaults to `False`.
    """

    _op_priority = 20.0

    def __init__(
        self,
        expr: Any,
        grading_var: str | sp.Symbol | None = None,
        fugacities: Any = None,
        order: int | float | None = None,
        branch: str | None = None,
        node_fugacities: dict[int, tuple[sp.Symbol, ...]] | None = None,
        double_charge: bool | None = None,
        decompositions: list | dict | None = None,
        algebra: str | None = None,
        slansky: bool = False,
    ) -> None:
        """Initialize the `SeriesResult` wrapper.

        Args:
            expr (Any): Underlying symbolic expression or `SeriesResult`.
            grading_var (str | sp.Symbol | None): Grading variable symbol.
            fugacities (Any): Non-grading fugacity specification.
            order (int | float | None): Truncation degree in `grading_var`.
            branch (str | None): Moduli space branch identifier.
            node_fugacities (dict[int, tuple[sp.Symbol, ...]] | None): Mapping
                from quiver node indices to fugacity symbols.
            double_charge (bool | None): Whether monopole R-charge exponents
                are doubled.
            decompositions (list | dict | None): Precomputed character
                decompositions per t-order.
            algebra (str | None): Canonical Lie algebra identifier associated
                with the series.
            slansky (bool, optional): Whether Dynkin labels or
                fundamental-weight fugacities follow Slansky ordering. Defaults
                to `False`.

        Raises:
            TypeError: If `expr` is an unrecognized dictionary or non-symbolic
                container.
            ValueError: If `expr` is an empty or unparseable symbolic string.
        """
        asc_cache_from_list: list[tuple[int | sp.Rational, sp.Expr]] | None = (
            None
        )
        dc_explicit = double_charge is not None
        eff_double_charge = bool(double_charge) if dc_explicit else False
        eff_slansky = bool(slansky)

        if isinstance(expr, sp.Dict):
            expr = dict(expr)

        if isinstance(expr, dict):
            is_serialized_dict = any(
                k in expr
                for k in ("coefficients", "hilbert_series", "srepr", "expr")
            )
            if is_serialized_dict:
                if grading_var is None:
                    grading_var = sp.Symbol(
                        str(expr.get("grading_var", "t")), positive=True
                    )
                if fugacities is None and "fugacities" in expr:
                    fugacities = expr["fugacities"]
                if order is None and "order" in expr:
                    order = expr["order"]
                if branch is None and "branch" in expr:
                    branch = expr["branch"]
                if node_fugacities is None and "node_fugacities" in expr:
                    node_fugacities = {
                        int(k): tuple(
                            sp.Symbol(str(s), positive=True) for s in v
                        )
                        for k, v in expr["node_fugacities"].items()
                    }
                if not dc_explicit and "double_charge" in expr:
                    eff_double_charge = bool(expr["double_charge"])
                    dc_explicit = True
                if algebra is None and "algebra" in expr:
                    algebra = expr["algebra"]
                if not eff_slansky and "slansky" in expr:
                    eff_slansky = bool(expr["slansky"])
                if (
                    decompositions is None
                    and "decompositions" in expr
                    and expr["decompositions"] is not None
                ):
                    raw_dec = expr["decompositions"]
                    if isinstance(raw_dec, dict):
                        rehyd_dec: dict[Any, Any] = {}
                        for k_str, w_val in raw_dec.items():
                            k_rat = sp.nsimplify(k_str, rational=True)
                            k_key = (
                                int(k_rat)
                                if getattr(k_rat, "is_Integer", False)
                                else k_rat
                            )
                            if isinstance(w_val, dict):
                                w_parsed = {
                                    (
                                        tuple(
                                            int(x.strip())
                                            for x in str(wk).split(",")
                                            if x.strip()
                                        )
                                        if isinstance(wk, str)
                                        else tuple(wk)
                                    ): int(mv)
                                    for wk, mv in w_val.items()
                                }
                                if algebra is not None:
                                    from ..liealgebras.tensor_products import (
                                        RepSum,
                                    )

                                    rehyd_dec[k_key] = RepSum(
                                        algebra,
                                        w_parsed,
                                        slansky=eff_slansky,
                                    )
                                else:
                                    rehyd_dec[k_key] = w_parsed
                            else:
                                rehyd_dec[k_key] = w_val
                        decompositions = rehyd_dec
                    elif isinstance(raw_dec, list):
                        decompositions = list(raw_dec)
                if "coefficients" in expr and expr["coefficients"] is not None:
                    expr = list(expr["coefficients"])
                elif "hilbert_series" in expr and isinstance(
                    expr["hilbert_series"], (list, tuple)
                ):
                    expr = list(expr["hilbert_series"])
                elif "srepr" in expr and expr["srepr"] is not None:
                    expr = sp.sympify(expr["srepr"])
                elif "expr" in expr:
                    if isinstance(expr["expr"], sp.Basic):
                        expr = expr["expr"]
                    else:
                        raw_str = str(expr["expr"])
                        loc_syms: dict[str, sp.Symbol] = {}
                        g_name = (
                            str(grading_var) if grading_var is not None else "t"
                        )
                        loc_syms[g_name] = sp.Symbol(g_name, positive=True)
                        if isinstance(fugacities, (list, tuple)):
                            non_ident_fugs: list[str] = []
                            for f_s in fugacities:
                                f_str = str(f_s)
                                if f_str.isidentifier():
                                    loc_syms[f_str] = sp.Symbol(
                                        f_str, positive=True
                                    )
                                else:
                                    non_ident_fugs.append(f_str)
                            non_ident_fugs.sort(key=len, reverse=True)
                            for f_idx, f_str in enumerate(non_ident_fugs):
                                ph = f"_mq_fug_{f_idx}"
                                raw_str = raw_str.replace(f_str, ph)
                                loc_syms[ph] = sp.Symbol(f_str)
                        expr = sp.sympify(raw_str, locals=loc_syms)
            elif all(
                not isinstance(k, bool)
                and isinstance(k, (int, float, sp.Integer, sp.Rational))
                for k in expr
            ):
                if isinstance(grading_var, sp.Symbol):
                    g_sym_d = grading_var
                elif isinstance(grading_var, str):
                    g_sym_d = sp.Symbol(grading_var, positive=True)
                else:
                    g_sym_d = sp.Symbol("t", positive=True)
                dict_terms: list[sp.Expr] = []
                for deg_k, raw_v in expr.items():
                    c_v = (
                        raw_v.expr if isinstance(raw_v, SeriesResult) else raw_v
                    )
                    c_sym_v = sp.sympify(c_v)
                    if c_sym_v == 0:
                        continue
                    d_rat = sp.nsimplify(deg_k, rational=True)
                    dict_terms.append(
                        c_sym_v * (g_sym_d**d_rat) if d_rat != 0 else c_sym_v
                    )
                expr = sp.Add(*dict_terms) if dict_terms else sp.Integer(0)
                grading_var = g_sym_d
            else:
                raise TypeError(
                    "Unrecognized dictionary passed to SeriesResult; expected "
                    "a serialized SeriesResult dict or a {degree: coeff} map."
                )

        if isinstance(expr, SeriesResult):
            if grading_var is None:
                grading_var = expr.grading_var
            if fugacities is None:
                fugacities = expr.fugacities
            if order is None:
                order = expr.order
            if branch is None:
                branch = expr.branch
            if node_fugacities is None:
                node_fugacities = expr.node_fugacities
            if not dc_explicit:
                eff_double_charge = expr.double_charge
                dc_explicit = getattr(expr, "_double_charge_explicit", False)
            if decompositions is None:
                decompositions = expr._decompositions
            if algebra is None:
                algebra = expr.algebra
            if not eff_slansky:
                eff_slansky = getattr(expr, "slansky", False)
            expr = expr.expr
        elif isinstance(expr, (list, tuple)):
            seq = list(expr)
            if isinstance(grading_var, sp.Symbol):
                g_sym = grading_var
            elif isinstance(grading_var, str):
                g_sym = sp.Symbol(grading_var, positive=True)
            else:
                g_sym = sp.Symbol("t", positive=True)
            step_half = not eff_double_charge
            if (
                step_half
                and order is not None
                and len(seq) == int(float(order)) + 1
                and len(seq) != int(round(2 * float(order))) + 1
            ):
                step_half = False
            if order is None and seq:
                max_idx = len(seq) - 1
                if step_half:
                    order = (
                        max_idx // 2
                        if max_idx % 2 == 0
                        else float(max_idx) / 2.0
                    )
                else:
                    order = max_idx
            asc_terms: list[tuple[int | sp.Rational, sp.Expr]] = []
            res_terms: list[sp.Expr] = []
            for idx, raw_c in enumerate(seq):
                c_val = raw_c.expr if isinstance(raw_c, SeriesResult) else raw_c
                if c_val == 0:
                    continue
                c_sym = sp.sympify(c_val)
                if c_sym == 0:
                    continue
                if step_half:
                    deg: int | sp.Rational = (
                        idx // 2 if idx % 2 == 0 else sp.Rational(idx, 2)
                    )
                else:
                    deg = idx
                asc_terms.append((deg, c_sym))
                res_terms.append(c_sym * (g_sym**deg) if deg != 0 else c_sym)
            expr = sp.Add(*res_terms) if res_terms else sp.Integer(0)
            grading_var = g_sym
            asc_cache_from_list = asc_terms or [(0, sp.Integer(0))]

        if isinstance(expr, str):
            s_expr = expr.strip()
            if not s_expr:
                raise ValueError(
                    "Empty expression string passed to SeriesResult."
                )
            try:
                parsed_expr = sp.sympify(s_expr)
            except (sp.SympifyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid symbolic expression passed to SeriesResult: "
                    f"{expr!r}"
                ) from exc
        else:
            parsed_expr = sp.sympify(expr)
        if isinstance(parsed_expr, sp.Dict) or not isinstance(
            parsed_expr, sp.Expr
        ):
            raise TypeError(
                f"SeriesResult requires a symbolic expression, got "
                f"{type(parsed_expr).__name__}."
            )
        self.expr: sp.Expr = parsed_expr
        self.grading_var: sp.Symbol = _resolve_grading_var(
            self.expr, grading_var
        )

        if fugacities is None:
            self.fugacities: tuple[sp.Symbol, ...] = tuple(
                _resolve_symbol_list(self.expr, None, self.grading_var)
            )
        else:
            self.fugacities = tuple(
                s
                for s in _resolve_symbol_list(
                    self.expr, fugacities, self.grading_var
                )
                if isinstance(s, sp.Symbol)
            )

        self.order: int | float | None = order
        self.branch: str | None = branch
        self.node_fugacities: dict[int, tuple[sp.Symbol, ...]] = (
            dict(node_fugacities) if node_fugacities is not None else {}
        )
        self.double_charge: bool = eff_double_charge
        self._double_charge_explicit: bool = dc_explicit
        self._decompositions = decompositions
        self.algebra: str | None = algebra
        self.slansky: bool = eff_slansky
        self._asc_terms_cache: (
            list[tuple[int | sp.Rational, sp.Expr]] | None | bool
        ) = asc_cache_from_list if asc_cache_from_list is not None else False

    @classmethod
    def from_list(
        cls,
        coeffs: Sequence[Any],
        grading_var: str | sp.Symbol | None = None,
        order: int | float | None = None,
        double_charge: bool = False,
        half_steps: bool | None = None,
        **kwargs: Any,
    ) -> SeriesResult:
        """Construct a `SeriesResult` polynomial from a coefficient list.

        Args:
            coeffs (Sequence[Any]): Coefficient list `[c_0, c_1, ...]` where
                index `k` corresponds to `t^{k/2}` when `double_charge=False`
                (matching `hilbert_series_coulomb_branch(..., as_list=True)`)
                or `t^k` when `double_charge=True`.
            grading_var (str | sp.Symbol | None, optional): Grading variable
                symbol or name. Defaults to `t`.
            order (int | float | None, optional): Explicit truncation order.
                Defaults to `None` (inferred from `len(coeffs)`).
            double_charge (bool, optional): Whether exponents of `t` are
                doubled (`t^k` instead of `t^{k/2}`). Defaults to `False`.
            half_steps (bool | None, optional): Explicit override controlling
                whether index `k` maps to `t^{k/2}` (`True`) or `t^k`
                (`False`), bypassing automatic length-vs-`order` heuristics.
                Defaults to `None`.
            **kwargs (Any): Additional metadata keyword arguments forwarded to
                `SeriesResult`.

        Returns:
            SeriesResult: Symbolic polynomial series in `grading_var`.
        """
        if half_steps is None:
            return cls(
                list(coeffs),
                grading_var=grading_var,
                order=order,
                double_charge=double_charge,
                **kwargs,
            )
        seq = list(coeffs)
        if isinstance(grading_var, sp.Symbol):
            g_sym = grading_var
        elif isinstance(grading_var, str):
            g_sym = sp.Symbol(grading_var, positive=True)
        else:
            g_sym = sp.Symbol("t", positive=True)
        step_half = bool(half_steps)
        eff_ord = order
        if eff_ord is None and seq:
            max_idx = len(seq) - 1
            eff_ord = (
                (max_idx // 2 if max_idx % 2 == 0 else float(max_idx) / 2.0)
                if step_half
                else max_idx
            )
        asc_terms: list[tuple[int | sp.Rational, sp.Expr]] = []
        res_terms: list[sp.Expr] = []
        for idx, raw_c in enumerate(seq):
            c_val = raw_c.expr if isinstance(raw_c, SeriesResult) else raw_c
            if c_val == 0:
                continue
            c_sym = sp.sympify(c_val)
            if c_sym == 0:
                continue
            deg: int | sp.Rational = (
                (idx // 2 if idx % 2 == 0 else sp.Rational(idx, 2))
                if step_half
                else idx
            )
            asc_terms.append((deg, c_sym))
            res_terms.append(c_sym * (g_sym**deg) if deg != 0 else c_sym)
        built_expr = sp.Add(*res_terms) if res_terms else sp.Integer(0)
        out_sr = cls(
            built_expr,
            grading_var=g_sym,
            order=eff_ord,
            double_charge=double_charge,
            **kwargs,
        )
        out_sr._asc_terms_cache = asc_terms or [(0, sp.Integer(0))]
        return out_sr

    def _clone(self, new_expr: Any, **overrides: Any) -> SeriesResult:
        """Construct a derived `SeriesResult` preserving metadata.

        Args:
            new_expr (Any): Symbolic expression for the new `SeriesResult`.
            **overrides (Any): Metadata fields to override on the clone.

        Returns:
            SeriesResult: Derived `SeriesResult` instance.
        """
        kwargs = {
            "grading_var": self.grading_var,
            "fugacities": None,
            "order": self.order,
            "branch": self.branch,
            "node_fugacities": self.node_fugacities,
            "double_charge": (
                self.double_charge
                if getattr(self, "_double_charge_explicit", False)
                else None
            ),
            "algebra": self.algebra,
            "slansky": self.slansky,
        }
        kwargs.update(overrides)
        out_clone = SeriesResult(new_expr, **kwargs)
        if "_quiver" in self.__dict__ and "_quiver" not in out_clone.__dict__:
            out_clone._quiver = self._quiver
        return out_clone

    # ------------------------------------------------------------------
    # SymPy Interoperability & Delegation
    # ------------------------------------------------------------------

    def _sympy_(self) -> sp.Expr:
        """Return the underlying `sympy.Expr` for SymPy coercion.

        Returns:
            sp.Expr: Underlying symbolic expression.
        """
        return self.expr

    def __getattr__(self, name: str) -> Any:
        """Delegate unknown attribute and method lookups to `self.expr`.

        Args:
            name (str): Attribute or method name to look up on `self.expr`.

        Returns:
            Any: Attribute value or wrapped callable delegating to `self.expr`.

        Raises:
            AttributeError: If `name` is a dunder attribute, `expr` is not yet
                initialized, or `name` does not exist on `self.expr`.
        """
        if (
            name.startswith("__") and name.endswith("__")
        ) or "expr" not in self.__dict__:
            raise AttributeError(name)
        attr = getattr(self.expr, name)
        if callable(attr):

            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                """Invokes `attr` and wraps `sp.Expr` outputs in `SeriesResult`.

                Args:
                    *args (Any): Positional arguments forwarded to `attr`.
                    **kwargs (Any): Keyword arguments forwarded to `attr`.

                Returns:
                    Any: Wrapped `SeriesResult` or raw return value.
                """
                res = attr(*args, **kwargs)
                if isinstance(res, sp.Expr):
                    return self._clone(res)
                return res

            return _wrapped
        return attr

    # ------------------------------------------------------------------
    # Arithmetic & Comparison Dunders
    # ------------------------------------------------------------------

    def _align_expr(self, other: Any) -> sp.Expr:
        """Coerce `other` to `sp.Expr` and align symbols by name.

        Args:
            other (Any): Expression or `SeriesResult` to coerce and align.

        Returns:
            sp.Expr: Symbolic expression with free symbols aligned to `self`.
        """
        raw = (
            other.expr if isinstance(other, SeriesResult) else sp.sympify(other)
        )
        if not hasattr(raw, "free_symbols") or not raw.free_symbols:
            return raw
        known = {s.name: s for s in self.expr.free_symbols}
        known.setdefault(self.grading_var.name, self.grading_var)
        for f in self.fugacities:
            known.setdefault(f.name, f)
        for name, sym in list(known.items()):
            m_sep = re.fullmatch(r"([a-zA-Z]+)_(\d+)", name)
            if m_sep:
                known.setdefault(f"{m_sep.group(1)}{m_sep.group(2)}", sym)
            m_nosep = re.fullmatch(r"([a-zA-Z]+)(\d+)", name)
            if m_nosep:
                known.setdefault(f"{m_nosep.group(1)}_{m_nosep.group(2)}", sym)
        rep = {
            s: known[s.name]
            for s in raw.free_symbols
            if s.name in known and s != known[s.name]
        }
        return raw.xreplace(rep) if rep else raw

    def _binary_op(
        self,
        other: Any,
        op_fn: Any,
        *,
        reverse: bool = False,
        op_kind: str = "add",
    ) -> SeriesResult:
        """Evaluate a binary arithmetic operation with metadata propagation.

        Args:
            other (Any): Operand expression or `SeriesResult`.
            op_fn (Callable): Two-argument arithmetic operator on `sp.Expr`.
            reverse (bool, optional): Whether `other` is the left operand.
                Defaults to `False`.
            op_kind (str, optional): Operation category (`"add"`, `"mul"`, or
                `"div"`). Defaults to `"add"`.

        Returns:
            SeriesResult: Resulting `SeriesResult` truncated to the common
            polynomial validity order when applicable.

        Raises:
            ValueError: If two `t`-dependent `SeriesResult` operands have
                mismatched `double_charge` conventions.
        """
        other_expr = self._align_expr(other)
        is_other_sr = isinstance(other, SeriesResult)
        self_has_t = self.expr.has(self.grading_var)
        other_has_t = other_expr.has(self.grading_var)
        if (
            is_other_sr
            and self_has_t
            and other_has_t
            and self.double_charge != other.double_charge
        ):
            raise ValueError(
                "Cannot combine SeriesResult instances with mismatched "
                f"double_charge ({self.double_charge} vs "
                f"{other.double_charge})."
            )

        raw_res = (
            op_fn(other_expr, self.expr)
            if reverse
            else op_fn(self.expr, other_expr)
        )

        def _min_t_deg(poly_e: sp.Expr) -> int | sp.Rational | None:
            """Extract the minimum `t`-exponent of a non-zero polynomial.

            Args:
                poly_e (sp.Expr): Operand expression.

            Returns:
                int | sp.Rational | None: Minimum `t`-degree, or `None` if `0`.
            """
            if poly_e == 0:
                return None
            asc_p = _extract_ascending_terms(poly_e, self.grading_var)
            if not asc_p:
                return 0
            return asc_p[0][0]

        eff_order: int | float | None
        if op_kind == "mul":
            v_self = _min_t_deg(self.expr)
            v_other = _min_t_deg(other_expr)
            if v_self is None or v_other is None:
                ords_m = [
                    o
                    for o in (
                        self.order,
                        other.order if is_other_sr else None,
                    )
                    if o is not None
                ]
                eff_order = min(ords_m) if ords_m else None
            else:
                bounds_m: list[sp.Expr] = []
                if self.order is not None:
                    bounds_m.append(
                        sp.nsimplify(self.order, rational=True) + v_other
                    )
                if is_other_sr and other.order is not None:
                    bounds_m.append(
                        sp.nsimplify(other.order, rational=True) + v_self
                    )
                if bounds_m:
                    min_b = min(bounds_m)
                    eff_order = (
                        int(min_b)
                        if getattr(min_b, "is_Integer", False)
                        else float(min_b)
                    )
                else:
                    eff_order = None
        elif is_other_sr:
            if self.order is not None and other.order is not None:
                eff_order = min(self.order, other.order)
            elif self.order is not None:
                eff_order = self.order
            else:
                eff_order = other.order
        else:
            eff_order = self.order

        if (
            eff_order is not None
            and op_kind != "div"
            and _extract_ascending_terms(raw_res, self.grading_var) is not None
        ):
            expanded_res = sp.expand(raw_res)
            asc_res = _extract_ascending_terms(expanded_res, self.grading_var)
            if asc_res is not None:
                kept_terms = [
                    c * (self.grading_var**d) if d != 0 else c
                    for d, c in asc_res
                    if float(d) <= float(eff_order) + 1e-12
                ]
                raw_res = (
                    sp.expand(sp.Add(*kept_terms))
                    if kept_terms
                    else sp.Integer(0)
                )

        merged_nf = dict(self.node_fugacities)
        if is_other_sr:
            for k_n, v_n in other.node_fugacities.items():
                if k_n not in merged_nf:
                    merged_nf[k_n] = v_n

        if is_other_sr and not self_has_t and other_has_t:
            eff_dc = (
                other.double_charge
                if (
                    other.double_charge
                    or getattr(other, "_double_charge_explicit", False)
                )
                else None
            )
        else:
            eff_dc = (
                self.double_charge
                if (
                    self.double_charge
                    or getattr(self, "_double_charge_explicit", False)
                )
                else None
            )

        is_scalar_other = not is_other_sr and isinstance(other_expr, sp.Number)
        eff_alg = self.algebra if is_scalar_other else None
        return self._clone(
            raw_res,
            order=eff_order,
            node_fugacities=merged_nf,
            double_charge=eff_dc,
            algebra=eff_alg,
            decompositions=None,
        )

    def __add__(self, other: Any) -> SeriesResult:
        """Add `other` to this series.

        Args:
            other (Any): Right-hand addend.

        Returns:
            SeriesResult: Sum wrapped in a `SeriesResult`.
        """
        return self._binary_op(other, lambda a, b: a + b)

    def __radd__(self, other: Any) -> SeriesResult:
        """Add this series to `other`.

        Args:
            other (Any): Left-hand addend.

        Returns:
            SeriesResult: Sum wrapped in a `SeriesResult`.
        """
        return self._binary_op(other, lambda a, b: a + b, reverse=True)

    def __sub__(self, other: Any) -> SeriesResult:
        """Subtract `other` from this series.

        Args:
            other (Any): Subtrahend expression or series.

        Returns:
            SeriesResult: Difference wrapped in a `SeriesResult`.
        """
        return self._binary_op(other, lambda a, b: a - b)

    def __rsub__(self, other: Any) -> SeriesResult:
        """Subtract this series from `other`.

        Args:
            other (Any): Minuend expression or series.

        Returns:
            SeriesResult: Difference wrapped in a `SeriesResult`.
        """
        return self._binary_op(other, lambda a, b: a - b, reverse=True)

    def __mul__(self, other: Any) -> SeriesResult:
        """Multiply this series by `other`.

        Args:
            other (Any): Right-hand multiplier.

        Returns:
            SeriesResult: Product wrapped in a `SeriesResult`.
        """
        return self._binary_op(other, lambda a, b: a * b, op_kind="mul")

    def __rmul__(self, other: Any) -> SeriesResult:
        """Multiply `other` by this series.

        Args:
            other (Any): Left-hand multiplier.

        Returns:
            SeriesResult: Product wrapped in a `SeriesResult`.
        """
        return self._binary_op(
            other, lambda a, b: a * b, reverse=True, op_kind="mul"
        )

    def __truediv__(self, other: Any) -> SeriesResult:
        """Divide this series by `other`.

        Args:
            other (Any): Divisor expression or series.

        Returns:
            SeriesResult: Quotient wrapped in a `SeriesResult`.
        """
        return self._binary_op(other, lambda a, b: a / b, op_kind="div")

    def __rtruediv__(self, other: Any) -> SeriesResult:
        """Divide `other` by this series.

        Args:
            other (Any): Dividend expression or series.

        Returns:
            SeriesResult: Quotient wrapped in a `SeriesResult`.
        """
        return self._binary_op(
            other, lambda a, b: a / b, reverse=True, op_kind="div"
        )

    def __pow__(self, power: Any) -> SeriesResult:
        """Raise this series to `power`.

        Args:
            power (Any): Exponent expression or number.

        Returns:
            SeriesResult: Exponentiated series wrapped in a `SeriesResult`.
        """
        p_expr = self._align_expr(power)
        raw_res = self.expr**p_expr
        eff_pow_order = self.order
        if (
            self.order is not None
            and getattr(p_expr, "is_Integer", False)
            and int(p_expr) >= 0
            and _extract_ascending_terms(raw_res, self.grading_var) is not None
        ):
            p_int = int(p_expr)
            if p_int > 0 and self.expr != 0:
                asc_s = _extract_ascending_terms(self.expr, self.grading_var)
                v_s = asc_s[0][0] if asc_s else 0
                ord_p = (
                    sp.nsimplify(self.order, rational=True) + (p_int - 1) * v_s
                )
                eff_pow_order = (
                    int(ord_p)
                    if getattr(ord_p, "is_Integer", False)
                    else float(ord_p)
                )
            expanded_res = sp.expand(raw_res)
            asc_res = _extract_ascending_terms(expanded_res, self.grading_var)
            if asc_res is not None and eff_pow_order is not None:
                kept_terms = [
                    c * (self.grading_var**d) if d != 0 else c
                    for d, c in asc_res
                    if float(d) <= float(eff_pow_order) + 1e-12
                ]
                raw_res = (
                    sp.expand(sp.Add(*kept_terms))
                    if kept_terms
                    else sp.Integer(0)
                )
        eff_alg = self.algebra if p_expr == 1 else None
        return self._clone(
            raw_res, order=eff_pow_order, algebra=eff_alg, decompositions=None
        )

    def __neg__(self) -> SeriesResult:
        """Negate this series.

        Returns:
            SeriesResult: Negated series.
        """
        return self._clone(-self.expr)

    def __pos__(self) -> SeriesResult:
        """Unary positive operator.

        Returns:
            SeriesResult: This `SeriesResult` instance unchanged.
        """
        return self

    @staticmethod
    def _normalize_eq_symbols(expr_in: sp.Expr) -> sp.Expr:
        """Canonicalize `x_k` and `xk` symbols to positive `xk` symbols.

        Args:
            expr_in (sp.Expr): Symbolic expression to normalize.

        Returns:
            sp.Expr: Expression with canonicalized positive free symbols.
        """
        if not hasattr(expr_in, "free_symbols") or not expr_in.free_symbols:
            return expr_in
        rep = {
            s: sp.Symbol(
                re.sub(r"^([a-zA-Z]+)_(\d+)$", r"\1\2", s.name),
                positive=True,
            )
            for s in expr_in.free_symbols
            if isinstance(s, sp.Symbol)
        }
        return expr_in.xreplace(rep) if rep else expr_in

    def __eq__(self, other: object) -> bool:
        """Compare equality with another `SeriesResult` or `sp.Expr`.

        Args:
            other (object): Object or expression to compare against.

        Returns:
            bool: True if the underlying symbolic expressions and grading
            charge conventions are equal.
        """
        if isinstance(other, SeriesResult):
            other_raw: Any = other.expr
        else:
            try:
                other_raw = sp.sympify(other)
            except (ValueError, TypeError, sp.SympifyError):
                return False
            if not isinstance(other_raw, sp.Expr):
                return False

        self_norm = self._normalize_eq_symbols(self.expr)
        other_norm = self._normalize_eq_symbols(other_raw)

        expr_eq = self_norm == other_norm
        if not expr_eq:
            try:
                diff = self_norm - other_norm
                expr_eq = sp.expand(diff) == 0 or sp.cancel(diff) == 0
            except (ValueError, TypeError, sp.SympifyError):
                return False
        if not expr_eq:
            return False

        if isinstance(other, SeriesResult) and bool(
            self.double_charge
        ) != bool(other.double_charge):
            g_norm = sp.Symbol(
                re.sub(
                    r"^([a-zA-Z]+)_(\d+)$", r"\1\2", self.grading_var.name
                ),
                positive=True,
            )
            if not self_norm.has(g_norm) or not other_norm.has(g_norm):
                return True
            asc_chk = _extract_ascending_terms(self_norm, g_norm)
            if asc_chk is not None:
                return not any(d != 0 and c != 0 for d, c in asc_chk)
            try:
                return not sp.cancel(self_norm).has(g_norm)
            except (ValueError, TypeError, sp.SympifyError):
                return False
        return True

    def __hash__(self) -> int:
        """Return canonical hash consistent with `SeriesResult.__eq__`.

        Returns:
            int: Canonical hash value of the symbol-normalized canceled
            rational form of `self.expr` and grading convention.
        """
        norm_expr = self._normalize_eq_symbols(self.expr)
        try:
            num, den = sp.fraction(sp.cancel(norm_expr))
            canon = sp.expand(num) / sp.expand(den)
        except (ValueError, TypeError, sp.SympifyError):
            canon = sp.expand(norm_expr)
        if self.double_charge:
            g_norm = sp.Symbol(
                re.sub(
                    r"^([a-zA-Z]+)_(\d+)$", r"\1\2", self.grading_var.name
                ),
                positive=True,
            )
            if canon.has(g_norm):
                return hash((canon, True))
        return hash(canon)

    def __bool__(self) -> bool:
        """Return `True` if the underlying expression is non-zero.

        Returns:
            bool: True if `self.expr` is non-zero.
        """
        return bool(self.expr != 0)

    # ------------------------------------------------------------------
    # Indexing, Coefficients & Substitution
    # ------------------------------------------------------------------

    def __getitem__(self, degree: int | float | sp.Rational | slice) -> Any:
        """Extract the coefficient of t^degree (or a slice).

        Args:
            degree (int | float | sp.Rational | slice): Target power k of the
                grading variable `t`, or an integer slice `start:stop`.

        Returns:
            sp.Expr | int | list: Coefficient c_k(z) at t^k.

        Raises:
            ValueError: If `degree` is a slice with zero step.
        """
        if isinstance(degree, slice):
            if degree.step is not None:
                step_rat = sp.nsimplify(degree.step, rational=True)
                if step_rat == 0:
                    raise ValueError("slice step cannot be zero")
            else:
                s_terms = _extract_ascending_terms(self, self.grading_var)
                has_frac = bool(
                    s_terms
                    and any(
                        isinstance(d, sp.Rational) and d.q != 1
                        for d, _ in s_terms
                    )
                )
                step_rat = sp.Rational(1, 2) if has_frac else sp.Integer(1)
            start_rat = (
                sp.Integer(0)
                if degree.start is None
                else sp.nsimplify(degree.start, rational=True)
            )
            if degree.stop is None:
                ord_lim = (
                    sp.nsimplify(self.order, rational=True)
                    if self.order is not None
                    else sp.Integer(10)
                )
                stop_rat = ord_lim + step_rat
            else:
                stop_rat = sp.nsimplify(degree.stop, rational=True)
            out_slice: list[Any] = []
            cur_deg = start_rat
            while cur_deg < stop_rat if step_rat > 0 else cur_deg > stop_rat:
                out_slice.append(self[cur_deg])
                cur_deg += step_rat
            return out_slice

        deg_rat = (
            sp.Rational(str(degree))
            if isinstance(degree, float)
            else sp.sympify(degree)
        )

        terms = _extract_ascending_terms(self, self.grading_var)
        if terms is None:
            target_ord = max(
                float(deg_rat),
                float(self.order) if self.order is not None else 0.0,
                0.0,
            )
            exp_poly = _taylor_expand_rational(
                self.expr, self.grading_var, order=target_ord
            )
            terms = _extract_ascending_terms(exp_poly, self.grading_var)

        if terms is not None:
            for d, c in terms:
                if d == deg_rat:
                    return int(c) if c.is_Integer else c
            return 0

        expanded = sp.expand(self.expr)
        if deg_rat == 0:
            c0 = expanded.subs(self.grading_var, 0)
            return int(c0) if c0.is_Integer else c0
        if getattr(deg_rat, "is_Integer", False):
            c = expanded.coeff(self.grading_var, int(deg_rat))
            return int(c) if c.is_Integer else c
        acc_terms: list[sp.Expr] = []
        for term in sp.Add.make_args(expanded):
            p_dict = term.as_powers_dict()
            t_exp = sp.nsimplify(p_dict.get(self.grading_var, 0), rational=True)
            if t_exp == deg_rat:
                rest_factors = [
                    b**e for b, e in p_dict.items() if b != self.grading_var
                ]
                acc_terms.append(
                    sp.Mul(*rest_factors) if rest_factors else sp.Integer(1)
                )
        c = sp.Add(*acc_terms) if acc_terms else sp.Integer(0)
        return int(c) if c.is_Integer else c

    def _nonzero_terms(
        self, *, max_degree: int | float | sp.Rational | None = None
    ) -> list[tuple[int | sp.Rational, int | sp.Expr]]:
        """Extract ascending non-zero `(degree, coeff)` pairs.

        Args:
            max_degree (int | float | sp.Rational | None, optional): Optional
                upper degree cutoff overriding `self.order`. Defaults to
                `None`.

        Returns:
            list[tuple[int | sp.Rational, int | sp.Expr]]: Sorted `(degree,
            coeff)` pairs with non-zero coefficients (`int` for integer
            degrees and scalar integer coefficients).

        Raises:
            TypeError: If `max_degree` has an invalid type or if `self` is an
                untruncated rational function with `self.order is None` and
                `max_degree is None`.
        """
        if max_degree is not None and (
            isinstance(max_degree, bool)
            or not isinstance(max_degree, (int, float, sp.Integer, sp.Rational))
        ):
            raise TypeError(
                "max_degree must be an int, float, Rational, or None, "
                f"got {type(max_degree).__name__}."
            )
        eff_max = max_degree if max_degree is not None else self.order
        terms = _extract_ascending_terms(self, self.grading_var)
        if terms is None:
            if eff_max is None:
                u_chk = sp.Dummy("u_poly_chk", positive=True)
                try:
                    q_chk = 2
                    for pw in self.expr.atoms(sp.Pow):
                        if pw.base == self.grading_var and pw.exp.is_Rational:
                            q_chk = math.lcm(q_chk, int(sp.Rational(pw.exp).q))
                    canc_u = sp.cancel(
                        self.expr.subs(self.grading_var, u_chk**q_chk)
                    )
                    _, den_u = sp.fraction(canc_u)
                    is_monom_den = not isinstance(den_u, sp.Add) and all(
                        not arg.has(u_chk)
                        or arg == u_chk
                        or (
                            isinstance(arg, sp.Pow)
                            and arg.base == u_chk
                            and arg.exp.is_Integer
                        )
                        for arg in sp.Mul.make_args(den_u)
                    )
                    if is_monom_den:
                        poly_expr = sp.expand(canc_u).subs(
                            u_chk,
                            self.grading_var ** sp.Rational(1, q_chk),
                        )
                        terms = _extract_ascending_terms(
                            poly_expr, self.grading_var
                        )
                except (ValueError, TypeError, sp.SympifyError):
                    terms = None
                if terms is None:
                    raise TypeError(
                        "Cannot iterate over an untruncated rational "
                        "SeriesResult with order=None; pass max_degree=... "
                        "or call .truncate(order) first."
                    )
            else:
                ord_arg: int | float = (
                    int(eff_max)
                    if isinstance(eff_max, (int, sp.Integer))
                    else float(eff_max)
                )
                trunc = self.truncate(ord_arg)
                terms = _extract_ascending_terms(trunc, self.grading_var)
                if terms is None:
                    terms = [(0, trunc.expr)]

        max_rat = (
            sp.nsimplify(eff_max, rational=True)
            if eff_max is not None
            else None
        )
        out: list[tuple[int | sp.Rational, int | sp.Expr]] = []
        for deg, coeff in terms:
            if coeff == 0:
                continue
            deg_rat = sp.nsimplify(deg, rational=True)
            if max_rat is not None and deg_rat > max_rat:
                continue
            norm_deg: int | sp.Rational = (
                int(deg_rat)
                if isinstance(deg_rat, sp.Integer)
                or (isinstance(deg_rat, sp.Rational) and deg_rat.q == 1)
                else deg_rat
            )
            norm_coeff: int | sp.Expr = (
                int(coeff) if getattr(coeff, "is_Integer", False) else coeff
            )
            out.append((norm_deg, norm_coeff))
        return out

    def degrees(
        self, *, max_degree: int | float | None = None
    ) -> tuple[int | sp.Rational, ...]:
        """Return ascending tuple of degrees with non-zero coefficients.

        Args:
            max_degree (int | float | None, optional): Maximum expansion degree
                in `self.grading_var` when `self` is a rational series or when
                capping a truncated series. Defaults to `None` (using
                `self.order` when set).

        Returns:
            tuple[int | sp.Rational, ...]: Ascending degrees (`int` for integer
            exponents, `sp.Rational` for fractional exponents) carrying
            non-zero coefficients.

        Raises:
            TypeError: If `self` is an untruncated rational function with
                `self.order is None` and `max_degree is None`.
        """
        return tuple(
            deg for deg, _ in self._nonzero_terms(max_degree=max_degree)
        )

    def items(
        self, *, max_degree: int | float | None = None
    ) -> Iterator[tuple[int | sp.Rational, sp.Expr]]:
        """Yield ascending `(degree, coeff)` pairs for non-zero terms.

        Args:
            max_degree (int | float | None, optional): Maximum expansion degree
                in `self.grading_var` when `self` is a rational series or when
                capping a truncated series. Defaults to `None` (using
                `self.order` when set).

        Returns:
            Iterator[tuple[int | sp.Rational, sp.Expr]]: Iterator of `(degree,
            coeff)` pairs in ascending degree order.

        Raises:
            TypeError: If `self` is an untruncated rational function with
                `self.order is None` and `max_degree is None`.
        """
        return iter(self._nonzero_terms(max_degree=max_degree))

    def __iter__(self) -> Iterator[tuple[int | sp.Rational, sp.Expr]]:
        """Iterate over ascending `(degree, coeff)` pairs of non-zero terms.

        Returns:
            Iterator[tuple[int | sp.Rational, sp.Expr]]: Iterator returned by
            `self.items()`.

        Raises:
            TypeError: If `self` is an untruncated rational function with
                `self.order is None`.
        """
        return self.items()

    def __contains__(self, degree: object) -> bool:
        """Return `True` if `t^degree` has a non-zero coefficient in `self`.

        Evaluates `bool(self[degree] != 0)` directly in O(1) lookup without
        iterating over the series.

        Args:
            degree (object): Candidate integer, float, or `sp.Rational` degree
                in `self.grading_var`.

        Returns:
            bool: `True` if `degree` is a finite real/rational exponent with
            `self[degree] != 0`, `False` otherwise.
        """
        if isinstance(degree, bool) or not isinstance(
            degree, (int, float, sp.Integer, sp.Rational)
        ):
            return False
        if isinstance(degree, float) and not math.isfinite(degree):
            return False
        return bool(self[degree] != 0)

    def expand(
        self, order: int | float | None = None, **kwargs: Any
    ) -> SeriesResult:
        """Expand and truncate the series in `self.grading_var`.

        When `self.expr` is a rational function in `self.grading_var`, performs
        a Taylor expansion around zero up to `order` (defaulting to
        `self.order` or `10`). When `self.expr` is a polynomial or Laurent
        series, expands all products and truncates terms above `order` when
        specified.

        Args:
            order (int | float | None, optional): Optional truncation degree in
                `self.grading_var`. Defaults to `None`.
            **kwargs (Any): Keyword arguments forwarded to `sympy.expand`.

        Returns:
            SeriesResult: Expanded (and optionally truncated) `SeriesResult`.
        """
        is_ord_num = isinstance(order, (int, float)) and not isinstance(
            order, bool
        )
        if _extract_ascending_terms(self.expr, self.grading_var) is None:
            eff_ord = (
                order
                if is_ord_num
                else (self.order if self.order is not None else 10)
            )
            exp_expr = _taylor_expand_rational(
                self.expr, self.grading_var, order=eff_ord
            )
            return self._clone(exp_expr, order=eff_ord)

        expanded = sp.expand(self.expr, **kwargs)
        if is_ord_num:
            terms = _extract_ascending_terms(expanded, self.grading_var)
            if terms is not None:
                res = sp.Integer(0)
                for deg, c in terms:
                    if float(deg) <= float(order):
                        res += c * (self.grading_var**deg)
                return self._clone(sp.expand(res), order=order)
        return self._clone(expanded)

    def truncate(self, order: int | float | None = None) -> SeriesResult:
        """Truncate the series to terms of degree at most `order` in `t`.

        Alias for `self.expand(order=order)`.

        Args:
            order (int | float | None, optional): Maximum degree in
                `self.grading_var`. Defaults to `self.order`.

        Returns:
            SeriesResult: Truncated `SeriesResult`.
        """
        eff_ord = order if order is not None else self.order
        return self.expand(order=eff_ord)

    def convolve_free_hypers(
        self,
        n_hypers: int,
        *,
        quotient: Any = None,
        order: int | float | None = None,
    ) -> SeriesResult:
        """Multiply this series by `n_hypers` decoupled free hypermultiplets.

        Convolves `self` with `free_hypers_hilbert_series(n_hypers, ...)`
        under the optional abelian quotient `quotient`, truncating cleanly to
        `order` (or `self.order` when `order is None`) via fast ascending
        polynomial multiplication while preserving `self`'s metadata (`branch`,
        `grading_var`, `double_charge`, `fugacities`, `node_fugacities`, and
        `_quiver`).

        Args:
            n_hypers (int): Non-negative number of decoupled hypermultiplets.
            quotient (Any, optional): Optional finite abelian symplectic
                quotient specification (`None`, `int`, `Sequence[int]`, or
                `{"orders": ..., "charges": ...}`). Defaults to `None`.
            order (int | float | None, optional): Explicit truncation degree in
                `self.grading_var` overriding `self.order`. Defaults to `None`.

        Returns:
            SeriesResult: Convolved `SeriesResult` instance (`self` when
            `n_hypers == 0`).

        Raises:
            TypeError: If `n_hypers`, `quotient`, or `order` has an invalid
                type.
            ValueError: If `n_hypers < 0`, `order < 0`, or `quotient` is
                invalid.
        """
        from ..core import (
            _normalize_free_sector_quotient,
            _require_int_not_bool,
        )
        from .utils.utils import (
            _validate_hs_order,
            free_hypers_hilbert_series,
        )

        h_cnt = _require_int_not_bool(n_hypers, "n_hypers")
        if h_cnt < 0:
            raise ValueError(f"n_hypers must be non-negative, got {n_hypers}.")
        _normalize_free_sector_quotient(quotient, n_hypers=h_cnt)
        if order is not None:
            eff_t_ord: int | float | None = _validate_hs_order(order)
        else:
            eff_t_ord = self.order

        if h_cnt == 0:
            return self

        delta_ord: int | float | None
        if eff_t_ord is None:
            delta_ord = None
        elif self.double_charge:
            delta_ord = 0.5 * float(eff_t_ord)
        else:
            delta_ord = eff_t_ord

        hs_free = free_hypers_hilbert_series(
            h_cnt,
            order=delta_ord,
            quotient=quotient,
            double_charge=self.double_charge,
            refined=False,
            grading_var=self.grading_var,
            branch=self.branch,
        )

        kept_fugs = self.fugacities if self.fugacities else None
        if eff_t_ord is None:
            out_rat = self._clone(
                self.expr * hs_free.expr,
                fugacities=kept_fugs,
                order=None,
                double_charge=self.double_charge,
                decompositions=None,
            )
            out_rat._double_charge_explicit = getattr(
                self, "_double_charge_explicit", False
            )
            return out_rat

        g_var = self.grading_var
        asc_self = _extract_ascending_terms(self, g_var)
        if asc_self is None:
            exp_self = _taylor_expand_rational(
                self.expr, g_var, order=eff_t_ord
            )
            asc_self = _extract_ascending_terms(exp_self, g_var) or [
                (0, exp_self)
            ]
        asc_free = _extract_ascending_terms(hs_free, g_var) or [
            (0, hs_free.expr)
        ]

        lim_rat = sp.nsimplify(eff_t_ord, rational=True)
        int_buckets: dict[int | sp.Rational, int] = {}
        sym_buckets: dict[int | sp.Rational, list[sp.Expr]] = {}
        for d1, c1 in asc_self:
            if c1 == 0 or d1 > lim_rat:
                continue
            c1_is_int = getattr(c1, "is_Integer", False)
            c1_int = int(c1) if c1_is_int else 0
            for d2, c2 in asc_free:
                if c2 == 0:
                    continue
                d_sum = d1 + d2
                if d_sum > lim_rat:
                    break
                d_key: int | sp.Rational = (
                    int(d_sum)
                    if isinstance(d_sum, (int, sp.Integer))
                    or (isinstance(d_sum, sp.Rational) and d_sum.q == 1)
                    else d_sum
                )
                c2_int = int(c2)
                if c1_is_int:
                    int_buckets[d_key] = (
                        int_buckets.get(d_key, 0) + c1_int * c2_int
                    )
                else:
                    sym_buckets.setdefault(d_key, []).append(
                        c1 if c2_int == 1 else c2_int * c1
                    )

        all_degs = sorted(
            set(int_buckets) | set(sym_buckets), key=lambda d: float(d)
        )
        out_asc: list[tuple[int | sp.Rational, sp.Expr]] = []
        out_terms: list[sp.Expr] = []
        for d_k in all_degs:
            parts_k: list[sp.Expr] = []
            i_val = int_buckets.get(d_k, 0)
            if i_val != 0:
                parts_k.append(sp.Integer(i_val))
            s_list = sym_buckets.get(d_k)
            if s_list:
                parts_k.extend(s_list)
            c_tot = sp.expand(sp.Add(*parts_k)) if parts_k else sp.Integer(0)
            if c_tot == 0:
                continue
            out_asc.append((d_k, c_tot))
            out_terms.append(c_tot if d_k == 0 else c_tot * (g_var**d_k))

        prod_expr = sp.Add(*out_terms) if out_terms else sp.Integer(0)
        out_sr = self._clone(
            prod_expr,
            fugacities=kept_fugs,
            order=eff_t_ord,
            double_charge=self.double_charge,
            decompositions=None,
        )
        out_sr._double_charge_explicit = getattr(
            self, "_double_charge_explicit", False
        )
        out_sr._asc_terms_cache = out_asc or [(0, sp.Integer(0))]
        return out_sr

    def coeff(self, var_or_deg: Any, n: Any = None) -> Any:
        """Extract a polynomial coefficient by degree or `(variable, degree)`.

        Supports single-argument degree lookup `hs.coeff(2)` (extracting the
        coefficient of t^2), `hs.coeff(2, "z_1")` (degree first, variable
        second), and standard two-argument SymPy lookup `hs.coeff("z_1", 2)`
        or `hs.coeff(t, 2)`. When extracting the coefficient of a non-grading
        fugacity from a series in `self.grading_var`, returns a `SeriesResult`.

        Args:
            var_or_deg (int | float | sp.Rational | str | sp.Symbol): Target
                degree in `self.grading_var` when `n is None`, target
                degree when `n` is a variable identifier, or target variable
                when `n` is a degree.
            n (Any, optional): Variable identifier or exponent. Defaults to
                `None`.

        Returns:
            SeriesResult | sp.Expr | int: Extracted coefficient.
        """
        if isinstance(var_or_deg, (int, float, sp.Integer, sp.Rational)):
            if n is None:
                return self[var_or_deg]
            if isinstance(n, (str, sp.Basic, SeriesResult)) and not isinstance(
                n, (int, float, sp.Integer, sp.Rational)
            ):
                var_or_deg, n = n, var_or_deg

        if isinstance(var_or_deg, str):
            var_sym = _resolve_symbol_list(
                self.expr, var_or_deg, self.grading_var
            )[0]
        elif isinstance(var_or_deg, SeriesResult):
            var_sym = var_or_deg.expr
        else:
            var_sym = var_or_deg

        base_expr = (
            self.expand().expr
            if _extract_ascending_terms(self.expr, self.grading_var) is None
            else sp.expand(self.expr)
        )
        if n is None:
            c = base_expr.coeff(var_sym)
            if isinstance(c, sp.Integer):
                return int(c)
            if isinstance(c, sp.Expr) and c.has(self.grading_var):
                return self._clone(c)
            return c
        if var_sym == self.grading_var:
            return self[n]
        deg_rat = sp.Rational(str(n)) if isinstance(n, float) else n
        if deg_rat == 0:
            c0 = sp.Add(
                *(
                    term
                    for term in sp.Add.make_args(base_expr)
                    if not term.has(var_sym)
                )
            )
            if isinstance(c0, sp.Integer):
                return int(c0)
            if isinstance(c0, sp.Expr) and c0.has(self.grading_var):
                return self._clone(c0)
            return c0
        c = base_expr.coeff(var_sym, deg_rat)
        if isinstance(c, sp.Integer):
            return int(c)
        if isinstance(c, sp.Expr) and c.has(self.grading_var):
            return self._clone(c)
        return c

    def coefficients(
        self,
        as_sympy: bool = False,
        order: int | float | None = None,
    ) -> dict[int | sp.Rational, Any]:
        """Return an ordered dictionary mapping t-exponents to coefficients.

        Args:
            as_sympy (bool, optional): If `True`, retains `sp.Integer` /
                `sp.Rational` instances for scalar coefficients. If `False`,
                converts pure integer coefficients to Python `int`. Defaults
                to `False`.
            order (int | float | None, optional): Maximum expansion degree when
                `self.expr` is a rational function. Defaults to `self.order`
                (or `10`).

        Returns:
            dict[int | sp.Rational, Any]: Mapping `{degree: coeff}` sorted by
            ascending degree.
        """
        terms = _extract_ascending_terms(self.expr, self.grading_var)
        if terms is None:
            eff_ord = (
                order
                if order is not None
                else (self.order if self.order is not None else 10)
            )
            exp_poly = _taylor_expand_rational(
                self.expr, self.grading_var, order=eff_ord
            )
            terms = _extract_ascending_terms(exp_poly, self.grading_var)
            if terms is None:
                return {0: self.expr}

        out: dict[int | sp.Rational, Any] = {}
        for deg, c in terms:
            if order is not None and float(deg) > float(order):
                continue
            if not as_sympy and c.is_Integer:
                out[deg] = int(c)
            else:
                out[deg] = c
        return out

    def to_list(
        self,
        order: int | float | None = None,
        half_steps: bool | None = None,
    ) -> list[Any]:
        """Return the dense list of expansion coefficients up to `order`.

        Args:
            order (int | float | None, optional): Maximum degree in
                `self.grading_var`. Defaults to `self.order` (or maximum
                degree in the polynomial).
            half_steps (bool | None, optional): Explicit override controlling
                whether coefficients are sampled on half-integer steps
                `0, 1/2, 1, ...` (`True`) or integer steps `0, 1, 2, ...`
                (`False`). When `None`, half-integer steps are used iff any
                non-zero half-integer term is present. Defaults to `None`.

        Returns:
            list[Any]: List of coefficients `[c_0, c_1, ..., c_order]` (or in
            half-integer steps `0, 1/2, 1, ...` when `half_steps` is `True` or
            auto-detected).
        """
        terms = _extract_ascending_terms(self.expr, self.grading_var)
        if terms is None:
            eff_ord = (
                order
                if order is not None
                else (self.order if self.order is not None else 10)
            )
            exp_poly = _taylor_expand_rational(
                self.expr, self.grading_var, order=eff_ord
            )
            terms = _extract_ascending_terms(exp_poly, self.grading_var)

        max_deg = (
            order
            if order is not None
            else (
                self.order
                if self.order is not None
                else (max((d for d, _ in terms), default=0) if terms else 0)
            )
        )
        use_half = (
            bool(
                terms
                and any(
                    isinstance(d, sp.Rational) and d.q == 2 for d, _ in terms
                )
            )
            if half_steps is None
            else bool(half_steps)
        )
        if use_half:
            max_2x = int(round(2 * float(max_deg)))
            return [self[sp.Rational(k, 2)] for k in range(max_2x + 1)]
        return [self[k] for k in range(int(max_deg) + 1)]

    def subs(self, *args: Any, **kwargs: Any) -> SeriesResult:
        """Substitute variables or expressions using string or Symbol keys.

        Accepts a dictionary `hs.subs({"z0": 1})`, a pair
        `hs.subs("z0", 1)`, an iterable of pairs, or keyword arguments
        `hs.subs(z0=1)`. String variable names are automatically matched to
        the corresponding `sp.Symbol` in `self.expr.free_symbols`.

        Args:
            *args: Positional substitution arguments (mapping dict, iterable of
                pairs, or `(old, new)`).
            **kwargs: Keyword substitutions `var_name=replacement`.

        Returns:
            SeriesResult: Transformed series with substitutions applied.

        Raises:
            TypeError: If more than two positional arguments are provided.
        """
        free_by_name = {s.name: s for s in self.expr.free_symbols}

        def _coerce_key(k: Any) -> Any:
            """Coerces a substitution key into a matched `sp.Symbol` or expr.

            Args:
                k (Any): Variable name, symbol, or expression.

            Returns:
                Any: Coerced SymPy key.
            """
            if isinstance(k, str):
                return _resolve_symbol_list(self.expr, k, self.grading_var)[0]
            if isinstance(k, sp.Symbol):
                return _resolve_symbol_list(
                    self.expr, k.name, self.grading_var
                )[0]
            if isinstance(k, SeriesResult):
                return k.expr
            return k

        def _coerce_val(v: Any) -> Any:
            """Coerces a substitution replacement into a symbol or expression.

            Args:
                v (Any): Replacement value or variable name.

            Returns:
                Any: Coerced replacement value.
            """
            if isinstance(v, str):
                return free_by_name.get(v, sp.Symbol(v, positive=True))
            if isinstance(v, SeriesResult):
                return v.expr
            return v

        sub_dict: dict[Any, Any] = {}
        if len(args) == 1:
            arg0 = args[0]
            if isinstance(arg0, dict):
                for k, v in arg0.items():
                    sub_dict[_coerce_key(k)] = _coerce_val(v)
            elif isinstance(arg0, (list, tuple, set)):
                for k, v in arg0:
                    sub_dict[_coerce_key(k)] = _coerce_val(v)
            else:
                return self._clone(self.expr.subs(arg0))
        elif len(args) == 2:
            sub_dict[_coerce_key(args[0])] = _coerce_val(args[1])
        elif len(args) > 2:
            raise TypeError(
                "subs() takes at most 2 positional arguments "
                f"({len(args)} given)"
            )

        for k, v in kwargs.items():
            sub_dict[_coerce_key(k)] = _coerce_val(v)

        new_expr = self.expr.subs(sub_dict)
        return self._clone(new_expr)

    def unrefine(self, *nodes_or_fugacities: Any, **subs: Any) -> SeriesResult:
        """Specialize all or selected global symmetry fugacities to `1`.

        When called with no arguments (`hs.unrefine()`), substitutes `1` for
        every non-grading fugacity variable in the series. When passed node
        indices (`int`) or fugacity names/symbols (`str` or `sp.Symbol`),
        sets only those specific fugacities to `1`.

        Args:
            *nodes_or_fugacities: Optional node indices (e.g. `0, 2` or
                `[0, 2]`) or fugacity identifiers (e.g. `"z0"`, `"w"`) to
                unrefine.
            **subs: Explicit keyword specializations (e.g. `z0=1`).

        Returns:
            SeriesResult: Unrefined or partially unrefined series.
        """
        free_by_name = {s.name: s for s in self.expr.free_symbols}
        targets: list[Any] = []
        for item in nodes_or_fugacities:
            if isinstance(item, (list, tuple, set)):
                targets.extend(item)
            else:
                targets.append(item)

        sub_map: dict[sp.Symbol, Any] = {}
        new_node_fugs = dict(self.node_fugacities)
        if not targets and not subs:
            rs_helper = None
            if self.algebra is not None:
                # Pure abelian ("U1") or trivial ("A0") algebras are not
                # semi-simple RepSum roots and fall back to setting chi -> 1.
                with contextlib.suppress(ValueError, KeyError):
                    from ..liealgebras.tensor_products import RepSum

                    rs_helper = RepSum(self.algebra, slansky=self.slansky)
            for s in self.expr.free_symbols:
                if s != self.grading_var:
                    m_chi_alg = re.fullmatch(
                        r"chi\(([A-Za-z0-9]+),\[([-\d,\s]+)\]\)", s.name
                    )
                    m_chi = re.fullmatch(r"chi\[([-\d,\s]+)\]", s.name)
                    if m_chi_alg:
                        fac_alg = m_chi_alg.group(1)
                        w_tuple = tuple(
                            int(x.strip())
                            for x in m_chi_alg.group(2).split(",")
                            if x.strip()
                        )
                        if fac_alg in ("U1", "A0"):
                            sub_map[s] = 1
                        else:
                            from ..liealgebras import weyl_dimension

                            sub_map[s] = weyl_dimension(
                                fac_alg, w_tuple, slansky=self.slansky
                            )
                    elif m_chi and rs_helper is not None:
                        w_tuple = tuple(
                            int(x.strip())
                            for x in m_chi.group(1).split(",")
                            if x.strip()
                        )
                        sub_map[s] = rs_helper._term_dim(
                            rs_helper._coerce_key(w_tuple)
                        )
                    else:
                        sub_map[s] = 1
            new_node_fugs = {}
        else:
            for tgt in targets:
                if isinstance(tgt, int):
                    new_node_fugs.pop(tgt, None)
                    if tgt in self.node_fugacities:
                        for sym in self.node_fugacities[tgt]:
                            resolved = _resolve_symbol_list(
                                self.expr, sym.name, self.grading_var
                            )[0]
                            sub_map[resolved] = 1
                    else:
                        # Fallback to standard Coulomb (z{idx}, z_{idx}) and
                        # Higgs (yf{idx}_*, xf{idx}) naming conventions
                        for name, sym in free_by_name.items():
                            if name in (
                                f"z{tgt}",
                                f"z_{tgt}",
                                f"xf{tgt}",
                                f"x{tgt}",
                            ) or re.fullmatch(rf"yf?{tgt}_\d+", name):
                                sub_map[sym] = 1
                elif isinstance(tgt, str):
                    resolved_syms = _resolve_symbol_list(
                        self.expr, tgt, self.grading_var
                    )
                    for r_sym in resolved_syms:
                        if r_sym.name in free_by_name:
                            sub_map[free_by_name[r_sym.name]] = 1
                        else:
                            for name, sym in free_by_name.items():
                                if name == tgt or re.fullmatch(
                                    rf"{re.escape(tgt)}_?\d+", name
                                ):
                                    sub_map[sym] = 1
                elif isinstance(tgt, sp.Symbol):
                    resolved = _resolve_symbol_list(
                        self.expr, tgt.name, self.grading_var
                    )[0]
                    sub_map[resolved] = 1

            for k, v in subs.items():
                sym = _resolve_symbol_list(self.expr, k, self.grading_var)[0]
                sub_map[sym] = (
                    free_by_name.get(v, sp.Symbol(v, positive=True))
                    if isinstance(v, str)
                    else v
                )

        try:
            xrep_map = {k: sp.sympify(v) for k, v in sub_map.items()}
            subbed = self.expr.xreplace(xrep_map)
        except (ValueError, TypeError, sp.SympifyError):
            subbed = self.expr.subs(sub_map)
        if _extract_ascending_terms(subbed, self.grading_var) is None:
            num, den = sp.fraction(subbed)
            new_expr = sp.expand(num) / den
        else:
            new_expr = sp.expand(subbed)
        remaining_free = new_expr.free_symbols
        pruned_node_fugs = {
            n_id: tuple(s for s in syms if s in remaining_free)
            for n_id, syms in new_node_fugs.items()
            if any(s in remaining_free for s in syms)
        }
        return self._clone(new_expr, node_fugacities=pruned_node_fugs)

    # ------------------------------------------------------------------
    # Chained Domain Operations
    # ------------------------------------------------------------------

    def collect(
        self, grading_var: str | sp.Symbol | None = None
    ) -> SeriesResult:
        """Collect terms in powers of the grading variable `t`.

        Args:
            grading_var (str | sp.Symbol | None, optional): Grading variable to
                collect in. Defaults to `self.grading_var`.

        Returns:
            SeriesResult: Collected series expression.
        """
        from .utils.utils import collect_expansion

        g_var = (
            self.grading_var
            if grading_var is None
            else _resolve_grading_var(self.expr, grading_var)
        )
        return collect_expansion(self, grading_var=g_var)

    def pl(
        self,
        order: int | float | None = None,
        variables: Any = None,
        as_list: bool = False,
        fugacities: Any = None,
        *,
        warn: bool = True,
    ) -> SeriesResult | list:
        """Evaluate the bosonic Plethystic Logarithm PL.

        Args:
            order (int | float | None, optional): Truncation degree in `t`.
                Defaults to `self.order` (or `10` if unset).
            variables (Any, optional): Grading variable(s). Defaults to
                `self.grading_var`.
            as_list (bool, optional): If `True`, returns the list of
                coefficients. Defaults to `False`.
            fugacities (Any, optional): Non-grading fugacities. Defaults to
                `self.fugacities`.
            warn (bool, optional): If `True`, emit a diagnostic
                `MqtoolsWarning` (`UserWarning`) when normalizing `c_0 != 1`.
                Defaults to `True`.

        Returns:
            SeriesResult | list: Plethystic logarithm of the series.
        """
        from .utils.plethystics import pl

        eff_order = (
            order
            if order is not None
            else (self.order if self.order is not None else 10)
        )
        return pl(
            self,
            variables=variables,
            order=eff_order,
            as_list=as_list,
            fugacities=fugacities,
            warn=warn,
        )

    def at_degree(self, degree: int | float = 1) -> SeriesResult:
        """Multiply the series by `grading_var**degree`.

        Places a static character or series at a specified R-charge degree
        without requiring manual declaration of the grading symbol `t`.

        Args:
            degree (int | float, optional): Power of `self.grading_var` to
                multiply by. Defaults to `1`.

        Returns:
            SeriesResult: Graded series `self * self.grading_var**degree`.
        """
        exp_rat = sp.nsimplify(degree, rational=True)
        new_expr = sp.expand(self.expr * (self.grading_var**exp_rat))
        return self._clone(new_expr)

    def pe(
        self,
        order: int | float | None = None,
        variables: Any = None,
        as_list: bool = False,
        fugacities: Any = None,
        degree: int | float | None = None,
    ) -> SeriesResult | list:
        """Evaluate the bosonic Plethystic Exponential PE.

        Args:
            order (int | float | None, optional): Truncation degree in `t`.
                Defaults to `self.order` (or `10` if unset).
            variables (Any, optional): Grading variable(s). Defaults to
                `self.grading_var`.
            as_list (bool, optional): If `True`, returns the list of
                coefficients. Defaults to `False`.
            fugacities (Any, optional): Non-grading fugacities. Defaults to
                `self.fugacities`.
            degree (int | float | None, optional): Optional power of `t` to
                multiply `self` by prior to evaluating `PE`. When `self` is a
                static character independent of `t`, `degree` defaults to `1`
                automatically. Defaults to `None`.

        Returns:
            SeriesResult | list: Plethystic exponential of the series.
        """
        from .utils.plethystics import pe

        eff_order = (
            order
            if order is not None
            else (self.order if self.order is not None else 10)
        )
        return pe(
            self,
            variables=variables,
            order=eff_order,
            as_list=as_list,
            fugacities=fugacities,
            degree=degree,
        )

    def pef(
        self,
        order: int | float | None = None,
        variables: Any = None,
        as_list: bool = False,
        fugacities: Any = None,
        degree: int | float | None = None,
    ) -> SeriesResult | list:
        """Evaluate the fermionic Plethystic Exponential PEF.

        Args:
            order (int | float | None, optional): Truncation degree in `t`.
                Defaults to `self.order` (or `10` if unset).
            variables (Any, optional): Grading variable(s). Defaults to
                `self.grading_var`.
            as_list (bool, optional): If `True`, returns the list of
                coefficients. Defaults to `False`.
            fugacities (Any, optional): Non-grading fugacities. Defaults to
                `self.fugacities`.
            degree (int | float | None, optional): Optional power of `t` to
                multiply `self` by prior to evaluating `PEF`. When `self` is a
                static character independent of `t`, `degree` defaults to `1`
                automatically. Defaults to `None`.

        Returns:
            SeriesResult | list: Fermionic plethystic exponential of the series.
        """
        from .utils.plethystics import pef

        eff_order = (
            order
            if order is not None
            else (self.order if self.order is not None else 10)
        )
        return pef(
            self,
            variables=variables,
            order=eff_order,
            as_list=as_list,
            fugacities=fugacities,
            degree=degree,
        )

    def plf(
        self,
        order: int | float | None = None,
        variables: Any = None,
        as_list: bool = False,
        fugacities: Any = None,
        *,
        warn: bool = True,
    ) -> SeriesResult | list:
        """Evaluate the fermionic Plethystic Logarithm PLF.

        Args:
            order (int | float | None, optional): Truncation degree in `t`.
                Defaults to `self.order` (or `10` if unset).
            variables (Any, optional): Grading variable(s). Defaults to
                `self.grading_var`.
            as_list (bool, optional): If `True`, returns the list of
                coefficients. Defaults to `False`.
            fugacities (Any, optional): Non-grading fugacities. Defaults to
                `self.fugacities`.
            warn (bool, optional): If `True`, emit a diagnostic
                `MqtoolsWarning` (`UserWarning`) when normalizing `c_0 != 1`.
                Defaults to `True`.

        Returns:
            SeriesResult | list: Fermionic plethystic logarithm of the series.
        """
        from .utils.plethystics import plf

        eff_order = (
            order
            if order is not None
            else (self.order if self.order is not None else 10)
        )
        return plf(
            self,
            variables=variables,
            order=eff_order,
            as_list=as_list,
            fugacities=fugacities,
            warn=warn,
        )

    def resum(
        self,
        grading_var: str | sp.Symbol | None = None,
        order: int | float | None = None,
        max_denom_power: int = 50,
        strict: bool = False,
        *,
        warn: bool = True,
    ) -> SeriesResult | None:
        """Reconstruct the closed rational generating function.

        Args:
            grading_var (str | sp.Symbol | None, optional): Grading variable.
                Defaults to `self.grading_var`.
            order (int | float | None, optional): Truncation order. Defaults to
                `self.order`.
            max_denom_power (int, optional): Upper bound on denominator exponent
                sum. Defaults to `50`.
            strict (bool, optional): If `True`, require at least two trailing
                zero numerator coefficients to verify termination, returning
                `None` otherwise. Defaults to `False`.
            warn (bool, optional): If `True`, emit an `MqtoolsWarning` when a
                low-order reconstruction is unverified. Defaults to `True`.

        Returns:
            SeriesResult | None: Closed rational function wrapped in
            `SeriesResult`, or `None` if no verified palindromic rational form
            is found.
        """
        from .utils.utils import resum_hilbert_series

        g_var = (
            self.grading_var
            if grading_var is None
            else _resolve_grading_var(self.expr, grading_var)
        )
        eff_order = order if order is not None else self.order
        return resum_hilbert_series(
            self,
            grading_var=g_var,
            order=eff_order,
            max_denom_power=max_denom_power,
            strict=strict,
            warn=warn,
        )

    def rewrite_in_fugacities(
        self,
        fugacity_map: Any,
        fugacities: Any = None,
        target_fugacities: Any = None,
        slansky: bool = False,
    ) -> SeriesResult:
        """Rewrite the series in a new fugacity map or fundamental-weight basis.

        Args:
            fugacity_map (dict | str): Substitution dictionary mapping old
                fugacities to new expressions, an `identify_algebra` match
                dictionary, or a target Lie algebra name (e.g. `"A2"`,
                `"E6"`).
            fugacities (Sequence[sp.Symbol | str] | None, optional): Source
                fugacities when `fugacity_map` is an algebra string. Defaults
                to `None` (auto-detected).
            target_fugacities (Sequence[sp.Symbol | str] | None, optional):
                Target fundamental-weight fugacities when `fugacity_map` is an
                algebra string. Defaults to `None`.
            slansky (bool, optional): If `True`, matches against the Slansky
                fundamental-weight ordering when `fugacity_map` is an algebra
                string. Defaults to `False`.

        Returns:
            SeriesResult: Rewritten series.
        """
        from .utils.utils import rewrite_in_fugacities

        return rewrite_in_fugacities(
            self,
            fugacity_map,
            fugacities=fugacities,
            target_fugacities=target_fugacities,
            slansky=slansky,
        )

    @property
    def decompositions(self) -> dict[int, Any] | list | None:
        """Return character decompositions indexed by t-order if computed.

        Returns:
            dict[int, Any] | list | None: Character decompositions per
                t-order, or `None` if not yet decomposed.
        """
        return self._decompositions

    def decompose(
        self,
        algebra: str | Any = None,
        fugacities: Any = None,
        grading_var: str | sp.Symbol | None = None,
        slansky: bool = False,
        as_list: bool = False,
        order: int | float | None = None,
        max_t: int | float | None = None,
        max_order: int | float | None = None,
    ) -> SeriesResult | list:
        """Decompose each t^k coefficient into characters of `algebra`.

        Args:
            algebra (str | RootSpace | dict | None, optional): Target Lie
                algebra (e.g. `"A2"`, `"E6"`), an `AlgebraMatch` dictionary,
                or `None` (defaulting to `self.algebra` or automatic
                identification). Defaults to `None`.
            fugacities (Sequence[sp.Symbol | str] | None, optional): Character
                fugacities. Defaults to `None` (auto-detected).
            grading_var (str | sp.Symbol | None, optional): Grading variable.
                Defaults to `self.grading_var`.
            slansky (bool, optional): If `True`, uses Slansky Dynkin label
                ordering. Defaults to `False`.
            as_list (bool, optional): If `True`, returns the raw list of
                decomposition dictionaries per order. If `False`, returns a
                symbolic `SeriesResult` written in terms of `chi[...]`
                symbols. Defaults to `False`.
            order (int | float | None, optional): Optional truncation degree
                in `grading_var`. Defaults to `None`.
            max_t (int | float | None, optional): Alias for `order`. Defaults
                to `None`.
            max_order (int | float | None, optional): Alias for `order`.
                Defaults to `None`.

        Returns:
            SeriesResult | list: Symbolic character series or order-by-order
            decomposition list.

        Raises:
            ValueError: If `algebra` is not specified and cannot be inferred.
        """
        from ..liealgebras.properties import canonicalize_algebra
        from ..liealgebras.root_space import RootSpace
        from ..liealgebras.tensor_products import RepSum
        from .utils.hwg import _flatten_tuple
        from .utils.utils import (
            _algebra_total_rank,
            decompose_series_characters,
        )

        g_var = (
            self.grading_var
            if grading_var is None
            else _resolve_grading_var(self.expr, grading_var)
        )
        eff_ord = (
            order
            if order is not None
            else (max_t if max_t is not None else max_order)
        )
        work_sr = self.truncate(eff_ord) if eff_ord is not None else self

        if isinstance(algebra, dict) and (
            "manifest_algebra" in algebra
            or "config" in algebra
            or "algebra" in algebra
        ):
            if hasattr(algebra, "_require_invertible_torus_map"):
                algebra._require_invertible_torus_map()
            alg_str = (
                algebra.get("manifest_algebra")
                or algebra.get("config")
                or algebra.get("algebra")
            )
            if work_sr.algebra is None and not (
                work_sr.fugacities
                and all(s.name.startswith("y") for s in work_sr.fugacities)
            ):
                with contextlib.suppress(ValueError, TypeError, KeyError):
                    work_sr = work_sr.rewrite_in_fugacities(algebra)
            algebra = alg_str
        elif algebra is None:
            if work_sr.algebra is not None:
                algebra = work_sr.algebra
            else:
                id_match = work_sr.identify_algebra(depth=3)
                if isinstance(id_match, dict) and (
                    "manifest_algebra" in id_match
                    or "config" in id_match
                    or "algebra" in id_match
                ):
                    with contextlib.suppress(ValueError, TypeError, KeyError):
                        work_sr = work_sr.rewrite_in_fugacities(id_match)
                    algebra = (
                        id_match.get("manifest_algebra")
                        or id_match.get("config")
                        or id_match.get("algebra")
                    )
                else:
                    raise ValueError(
                        "Could not automatically identify the target Lie "
                        "algebra; please pass 'algebra' explicitly."
                    )
        else:
            # If topological fugacities haven't been rewritten into
            # fundamental-weight coordinates yet, try automatic mapping first
            already_y = bool(
                work_sr.algebra is not None
                or (
                    work_sr.fugacities
                    and all(s.name.startswith("y") for s in work_sr.fugacities)
                )
            )
            if not already_y and fugacities is None:
                with contextlib.suppress(ValueError, TypeError, KeyError):
                    work_sr = work_sr.rewrite_in_fugacities(
                        algebra, fugacities=fugacities, slansky=slansky
                    )

        if as_list:
            return decompose_series_characters(
                work_sr,
                fugacities=fugacities,
                algebra=algebra,
                grading_var=g_var,
                slansky=slansky,
            )

        deg_pairs = decompose_series_characters(
            work_sr,
            fugacities=fugacities,
            algebra=algebra,
            grading_var=g_var,
            slansky=slansky,
            _return_deg_pairs=True,
        )
        if not isinstance(deg_pairs, list):
            return deg_pairs

        alg_rank = _algebra_total_rank(algebra)
        rs_obj = RootSpace(algebra) if isinstance(algebra, str) else algebra
        canon_alg = (
            canonicalize_algebra(algebra)
            if isinstance(algebra, str)
            else rs_obj.algebra
        )
        alg_factors = [a.strip() for a in canon_alg.split("+") if a.strip()]
        factor_ranks = [
            1 if fac == "U1" else 0 if fac == "A0" else RootSpace(fac).rank
            for fac in alg_factors
        ]
        zero_hw = (0,) * alg_rank

        decomp_dict: dict[Any, RepSum] = {}
        sym_series = sp.Integer(0)
        chi_syms: list[sp.Symbol] = []
        for k_deg, order_item in deg_pairs:
            k_key = (
                int(k_deg)
                if isinstance(k_deg, (int, sp.Integer))
                or (isinstance(k_deg, sp.Rational) and k_deg.q == 1)
                else k_deg
            )
            if isinstance(order_item, dict):
                decomp_dict[k_key] = (
                    order_item
                    if isinstance(order_item, RepSum)
                    else RepSum(rs_obj, order_item, slansky=slansky)
                )
                term_k = sp.Integer(0)
                for weight, mult in order_item.items():
                    if mult == 0:
                        continue
                    w_flat = _flatten_tuple(weight)
                    if all(x == 0 for x in w_flat):
                        term_k += mult
                    else:
                        prod_sym = sp.Integer(1)
                        idx = 0
                        for fac_alg, fac_r in zip(
                            alg_factors, factor_ranks, strict=False
                        ):
                            if fac_r == 0:
                                continue
                            w_sub = w_flat[idx : idx + fac_r]
                            idx += fac_r
                            label = ",".join(str(x) for x in w_sub)
                            c_sym = sp.Symbol(f"chi({fac_alg},[{label}])")
                            if c_sym not in chi_syms:
                                chi_syms.append(c_sym)
                            prod_sym *= c_sym
                        term_k += mult * prod_sym
                sym_series += term_k * (g_var**k_key)
            elif order_item != 0:
                m_val = (
                    int(order_item)
                    if isinstance(order_item, (int, sp.Integer))
                    else order_item
                )
                decomp_dict[k_key] = RepSum(
                    rs_obj, {zero_hw: m_val}, slansky=slansky
                )
                sym_series += order_item * (g_var**k_key)
            else:
                decomp_dict[k_key] = RepSum(rs_obj, {}, slansky=slansky)

        return self._clone(
            sym_series,
            fugacities=tuple(chi_syms),
            decompositions=decomp_dict,
            algebra=canon_alg,
            order=work_sr.order,
            slansky=bool(slansky),
        )

    decompose_characters = decompose
    character_decomposition = decompose
    decompose_series_characters = decompose

    def to_hwg(
        self,
        algebra: str | Any = None,
        hw_fugacities: Any = "m",
        fugacities: Any = None,
        grading_var: str | sp.Symbol | None = None,
        slansky: bool | None = None,
        order: int | float | None = None,
        max_t: int | float | None = None,
        max_order: int | float | None = None,
    ) -> SeriesResult:
        """Convert the series into a Highest Weight Generating (HWG) function.

        Args:
            algebra (str | RootSpace | dict | None, optional): Lie algebra
                (or `AlgebraMatch`) used to decompose the series if it has not
                already been decomposed. Defaults to `None` (using
                `self.algebra` if available).
            hw_fugacities (str | Sequence[sp.Symbol | str], optional): Highest
                weight fugacity prefix (e.g. `"m"` -> m_1, ..., m_r) or
                explicit symbol list. Defaults to `"m"`.
            fugacities (Sequence[sp.Symbol | str] | None, optional): Character
                fugacities for decomposition. Defaults to `None`
                (auto-detected).
            grading_var (str | sp.Symbol | None, optional): Grading variable.
                Defaults to `self.grading_var`.
            slansky (bool | None, optional): If `True`, uses Slansky Dynkin
                label ordering. Defaults to `None` (inheriting `self.slansky`).
            order (int | float | None, optional): Optional truncation degree
                in `grading_var`. Defaults to `None`.
            max_t (int | float | None, optional): Alias for `order`. Defaults
                to `None`.
            max_order (int | float | None, optional): Alias for `order`.
                Defaults to `None`.

        Returns:
            SeriesResult: Highest Weight Generating polynomial in `t` and
            mu_i.
        """
        from .utils.hwg import highest_weight_generating_function

        g_var = (
            self.grading_var
            if grading_var is None
            else _resolve_grading_var(self.expr, grading_var)
        )
        eff_ord = (
            order
            if order is not None
            else (max_t if max_t is not None else max_order)
        )
        work_sr = self.truncate(eff_ord) if eff_ord is not None else self
        eff_alg = algebra if algebra is not None else work_sr.algebra
        eff_slansky = work_sr.slansky if slansky is None else bool(slansky)
        use_precomp = (
            work_sr._decompositions is not None
            and algebra is None
            and eff_ord is None
            and eff_slansky == work_sr.slansky
        )
        source = work_sr._decompositions if use_precomp else work_sr
        return highest_weight_generating_function(
            source,
            hw_fugacities=hw_fugacities,
            grading_var=g_var,
            algebra=eff_alg,
            fugacities=fugacities,
            slansky=eff_slansky,
        )

    def to_hs(
        self,
        algebra: str | Any = None,
        hw_fugacities: Any = "m",
        fugacities: Any = None,
        grading_var: str | sp.Symbol | None = None,
        order: int | float | None = None,
        max_t: int | float | None = None,
        max_order: int | float | None = None,
        as_list: bool = False,
        slansky: bool | None = None,
    ) -> SeriesResult | list:
        """Invert an HWG `SeriesResult` back to a refined Hilbert series.

        Args:
            algebra (str | RootSpace | dict | None, optional): Target Lie
                algebra specification. Defaults to `self.algebra`.
            hw_fugacities (str | Sequence[sp.Symbol | str], optional): Highest
                weight fugacity prefix or symbol list. Defaults to `"m"`.
            fugacities (str | Sequence[sp.Symbol | str] | None, optional):
                Target character fugacities. Defaults to `None`.
            grading_var (str | sp.Symbol | None, optional): Grading variable.
                Defaults to `self.grading_var`.
            order (int | float | None, optional): Expansion truncation order.
                Defaults to `self.order` or `10`.
            max_t (int | float | None, optional): Alias for `order`. Defaults
                to `None`.
            max_order (int | float | None, optional): Alias for `order`.
                Defaults to `None`.
            as_list (bool, optional): If `True`, returns the coefficient list.
                Defaults to `False`.
            slansky (bool | None, optional): Whether highest-weight exponents
                use Slansky Dynkin ordering. Defaults to `None` (inheriting
                `self.slansky`).

        Returns:
            SeriesResult | list: Reconstructed refined Hilbert series.

        Raises:
            ValueError: If `algebra` is not specified and not stored on `self`.
        """
        from .utils.hwg import hwg_to_hs

        eff_alg = algebra if algebra is not None else self.algebra
        if isinstance(eff_alg, dict):
            eff_alg = (
                eff_alg.get("manifest_algebra")
                or eff_alg.get("config")
                or eff_alg.get("algebra")
            )
        if eff_alg is None:
            raise ValueError(
                "Please specify 'algebra' to reconstruct the Hilbert series "
                "from an HWG."
            )
        eff_ord = (
            order
            if order is not None
            else (
                max_t
                if max_t is not None
                else (
                    max_order
                    if max_order is not None
                    else (self.order if self.order is not None else 10)
                )
            )
        )
        return hwg_to_hs(
            self,
            eff_alg,
            hw_fugacities=hw_fugacities,
            fugacities=fugacities,
            grading_var=grading_var,
            order=eff_ord,
            as_list=as_list,
            slansky=slansky,
        )

    def identify_algebra(
        self,
        source_fugacities: Any = None,
        target_fugacities: Any = None,
        depth: int = 3,
        nodes: Any = None,
        allow_inverses: bool = False,
        return_all: bool = False,
        verbose: bool = False,
        power: int | float | None = None,
        use_pl: bool = False,
        orthosymplectic: bool = False,
        warn: bool = True,
    ) -> Any:
        """Identify the global symmetry algebra from the spin-1 character.

        Args:
            source_fugacities (Sequence[sp.Symbol | str] | None, optional):
                Source fugacity variables. Defaults to `None` (auto-detected).
            target_fugacities (Sequence[sp.Symbol | str] | None, optional):
                Target fundamental-weight fugacities. Defaults to `None`.
            depth (int, optional): Search depth (1 to 4). Defaults to `3`.
            nodes (int | Quiver | None, optional): Quiver or node count used to
                bound flavor rank. Defaults to `None`.
            allow_inverses (bool, optional): Whether to include inverse
                monomials in Depth 4 searches. Defaults to `False`.
            return_all (bool, optional): Whether to return all matching
                embeddings. Defaults to `False`.
            verbose (bool, optional): Whether to print search diagnostics.
                Defaults to `False`.
            power (int | float | None, optional): Explicit t-degree from
                which to extract the adjoint character. When `None`, uses
                `2` if `self.double_charge` is `True` and `1`
                otherwise.
            use_pl (bool, optional): If `True` and `self` is a Hilbert series,
                extracts the spin-1 generator character from the Plethystic
                Logarithm `self.pl()` so symmetric bilinears of spin-1/2 free
                hypermultiplets are removed. Defaults to `False`.
            orthosymplectic (bool, optional): If `True`, treats the spin-1
                coefficient as a Z_2-graded orthosymplectic character
                `d_+ + d_- * w` or hybrid `chi_+(x) + w * chi_-(x)` (`w^2 = 1`)
                and identifies `algebra` and `manifest_algebra` via Z_2
                root-system involutions. Auto-enabled when `nodes` contains
                `SO` or `USp` nodes or when the character is linear in `w`.
                Defaults to `False`.
            warn (bool, optional): Whether to emit an `MqtoolsWarning` when
                returning a Depth 4 unrefined match. Defaults to `True`.

        Returns:
            AlgebraMatch | list[AlgebraMatch] | None: Identified algebra match
            dictionary (or list of matches when `return_all=True`, or `None`
            when unmatched).
        """
        from mqtools.liealgebras.characters import (
            _cartan_constant_term,
            _is_orthosymplectic_quiver,
            identify_algebra,
        )

        from .utils.utils import (
            _is_valid_free_hyper_char,
            _strip_and_count_free_hypers,
            omega_z2_replace,
        )

        is_osp = bool(orthosymplectic) or _is_orthosymplectic_quiver(nodes)
        z2_cands = [
            s
            for s in (
                getattr(self.expr, "free_symbols", set())
                | set(self.fugacities or ())
            )
            if s != self.grading_var
            and s.name in ("w", "omega")
            and not any(
                isinstance(a, sp.Pow)
                and a.base == s
                and a.exp.is_Number
                and a.exp < 0
                for a in self.expr.atoms(sp.Pow)
            )
            and (
                is_osp
                or s in getattr(self.expr, "free_symbols", set())
                or (
                    self.fugacities
                    and len(self.fugacities) == 1
                    and self.fugacities[0] == s
                )
            )
        ]
        z2_omega_sym = (
            sorted(z2_cands, key=lambda s: (s.name != "w", s.name))[0]
            if z2_cands
            else None
        )
        has_free_hypers = False
        free_hyper_char = sp.Integer(0)
        n_free: int | sp.Expr = 0
        half_deg: int | sp.Rational | None = None
        is_pl_free = False
        hs_int: SeriesResult | None = None
        deg: int | float | sp.Rational = (
            power if power is not None else (2 if self.double_charge else 1)
        )
        series_for_orth = self

        is_graded_series = self.expr.has(self.grading_var) or (
            self.order is not None and self.order > 0 and self.expr == 1
        )
        if is_graded_series:
            dc_explicit = getattr(self, "_double_charge_explicit", False)
            if power is None and not self.double_charge and not dc_explicit:
                c_deg = self[deg]
                c_deg_chk = (
                    omega_z2_replace(c_deg, z2_omega_sym).expr
                    if z2_omega_sym is not None
                    else c_deg
                )
                is_scalar_c = (
                    not is_osp
                    and isinstance(c_deg, (int, float))
                    and not hasattr(c_deg, "free_symbols")
                )
                n_series_fugs = (
                    len(self.fugacities)
                    if self.fugacities
                    else len(
                        _resolve_symbol_list(self.expr, None, self.grading_var)
                    )
                )
                can_be_abelian_u1 = (
                    is_scalar_c
                    and int(c_deg) == c_deg
                    and 0 < int(c_deg) <= n_series_fugs
                )
                if (
                    c_deg_chk == 0
                    or (is_scalar_c and not can_be_abelian_u1)
                    or _cartan_constant_term(c_deg_chk) <= 0
                ):
                    alt_deg = 1 if deg == 2 else 2
                    c_alt_chk = (
                        omega_z2_replace(self[alt_deg], z2_omega_sym).expr
                        if z2_omega_sym is not None
                        else self[alt_deg]
                    )
                    if (
                        c_alt_chk != 0
                        and _cartan_constant_term(c_alt_chk) > 0
                    ):
                        from mqtools.utils import _emit_user_warning

                        _emit_user_warning(
                            "No spin-1 currents found at t^1; falling back to "
                            "t^2 assuming doubled R-charge grading (pass "
                            "double_charge=True or power=2 explicitly to "
                            "silence this warning).",
                            warn=warn,
                            stacklevel=2,
                        )
                        deg = alt_deg

            eff_double = self.double_charge or (
                not dc_explicit and power is None and deg == 2
            )
            spin1_deg = sp.Integer(2) if eff_double else sp.Integer(1)
            half_deg = (
                (sp.Integer(1) if eff_double else sp.Rational(1, 2))
                if deg == spin1_deg
                else None
            )
            work_self = self
            if (
                half_deg is not None
                and self[0] in (0, 1)
                and self[half_deg] != 0
                and _is_valid_free_hyper_char(self[half_deg], self.grading_var)
            ):
                (
                    hs_int,
                    n_free,
                    half_deg,
                    free_hyper_char,
                    is_pl_free,
                ) = _strip_and_count_free_hypers(self, half_deg=half_deg)
                has_free_hypers = True
                work_self = hs_int
                series_for_orth = hs_int

            if z2_omega_sym is not None:
                series_for_orth = omega_z2_replace(work_self, z2_omega_sym)
                work_self = series_for_orth
            elif is_osp:
                series_for_orth = omega_z2_replace(work_self)
                work_self = series_for_orth
            else:
                series_for_orth = work_self

            if use_pl and work_self[0] != 0:
                pl_tmp = work_self.pl(
                    order=max(int(sp.ceiling(deg)), 2), warn=warn
                )
                if z2_omega_sym is not None:
                    pl_tmp = omega_z2_replace(pl_tmp, z2_omega_sym)
                elif is_osp:
                    pl_tmp = omega_z2_replace(pl_tmp)
                adj_poly = pl_tmp[deg]
            elif power is not None:
                adj_poly = work_self[power]
            else:
                adj_poly = work_self[deg]
            target_expr = sp.sympify(adj_poly)
        else:
            target_expr = self.expr

        if source_fugacities is not None:
            lookup_expr = (
                series_for_orth.expr if is_graded_series else target_expr
            )
            src_fugs = _resolve_symbol_list(
                lookup_expr, source_fugacities, self.grading_var
            )
        elif has_free_hypers:
            src_fugs = _resolve_symbol_list(
                series_for_orth.expr, None, self.grading_var
            )
            if not src_fugs:
                src_fugs = _resolve_symbol_list(
                    target_expr, None, self.grading_var
                )
        elif series_for_orth.fugacities:
            src_fugs = list(series_for_orth.fugacities)
        elif self.fugacities:
            src_fugs = list(self.fugacities)
        else:
            src_fugs = _resolve_symbol_list(target_expr, None, self.grading_var)
            if (
                not src_fugs
                and is_graded_series
                and getattr(target_expr, "is_Integer", False)
                and int(target_expr) > 0
            ):
                src_fugs = _resolve_symbol_list(
                    series_for_orth.expr, None, self.grading_var
                )

        full_tuple = (
            (series_for_orth.expr, self.grading_var, deg)
            if is_graded_series
            else None
        )
        res = identify_algebra(
            target_expr,
            source_fugacities=src_fugs,
            target_fugacities=target_fugacities,
            depth=depth,
            nodes=nodes,
            allow_inverses=allow_inverses,
            return_all=return_all,
            verbose=verbose,
            orthosymplectic=orthosymplectic,
            _full_series=full_tuple,
            warn=warn,
        )
        if (res is None or res == []) and source_fugacities is None:
            adj_fugs = _resolve_symbol_list(target_expr, None, self.grading_var)
            if adj_fugs and len(adj_fugs) < len(src_fugs):
                res = identify_algebra(
                    target_expr,
                    source_fugacities=adj_fugs,
                    target_fugacities=target_fugacities,
                    depth=depth,
                    nodes=nodes,
                    allow_inverses=allow_inverses,
                    return_all=return_all,
                    verbose=verbose,
                    orthosymplectic=orthosymplectic,
                    _full_series=full_tuple,
                    warn=warn,
                )

        if isinstance(res, dict):
            res._series = self
        elif isinstance(res, list):
            for m_item in res:
                if isinstance(m_item, dict):
                    m_item._series = self

        if has_free_hypers:
            if isinstance(res, dict):
                res["has_free_hypers"] = True
                res["free_hyper_character"] = free_hyper_char
                res["free_hyper_count"] = n_free
                res["free_hyper_degree"] = half_deg
                if hs_int is not None and not is_pl_free:
                    res._interacting_series = hs_int
            elif isinstance(res, list):
                for m_item in res:
                    if isinstance(m_item, dict):
                        m_item["has_free_hypers"] = True
                        m_item["free_hyper_character"] = free_hyper_char
                        m_item["free_hyper_count"] = n_free
                        m_item["free_hyper_degree"] = half_deg
                        if hs_int is not None and not is_pl_free:
                            m_item._interacting_series = hs_int
        return res

    def integrate(
        self,
        group: str,
        fugacities: Any = None,
        *,
        vector_factor: bool = False,
        vector_power: int | float | None = None,
        representation: str = "fundamental",
        conjugacy_classes: list[tuple[int, list[Any]]] | None = None,
        irrep_chi: list[Any] | None = None,
        grading_var: str | sp.Symbol | None = None,
        slansky: bool = False,
    ) -> SeriesResult:
        """Project the series onto invariants of a group G.

        Supports Molien--Weyl contour integration over continuous Lie groups
        (`"U1"`, `"SU2"`, `"A2"`, `"C2"`, `"SO(4)"`), root-of-unity
        averaging over abelian discrete groups (`"Z2"`, `"Z3"`,
        `"Z2 x Z2"`), and Molien averaging over non-abelian finite subgroups
        Gamma subset G_F (`"BDn"`/`"Dic_n"`, `"2T"`, `"2O"`, `"2I"`, `"Sn"`,
        `"Altn"`, or user-supplied `conjugacy_classes`).

        Args:
            group (str): Group or Lie algebra identifier.
            fugacities (Any, optional): Target fugacity symbol(s), string
                names, or node indices to integrate over. Defaults to `None`
                (auto-detected).
            vector_factor (bool, optional): If `True`, multiplies the
                integrand by the N=4 vector multiplet / F-term
                constraint (1 - t^p)^{rank(G)} prod_{alpha in Phi}
                (1 - t^p z^alpha). Defaults to `False`.
            vector_power (int | float | None, optional): Explicit exponent p
                of t^p in `vector_factor`. When `None`, auto-detected as
                `2` if `self.double_charge` is `True` and `1`
                otherwise.
            representation (str, optional): Embedding mode for non-abelian
                discrete groups: `"fundamental"` or `"torus"`. Defaults to
                `"fundamental"`.
            conjugacy_classes (list[tuple[int, list[Any]]] | None, optional):
                Explicit list of `(class_size, eigenvalues)` tuples for finite
                group Molien averaging. Defaults to `None`.
            irrep_chi (list[Any] | None, optional): Character values
                chi_irrep(g_C) per conjugacy class for projecting
                onto a non-trivial Gamma-isotypic component. Defaults to
                `None`.
            grading_var (str | sp.Symbol | None, optional): Grading variable.
                Defaults to `self.grading_var`.
            slansky (bool, optional): If `True`, uses Slansky root coordinates
                for continuous Lie group Haar measures. Defaults to `False`.

        Returns:
            SeriesResult: Gauged / invariant series.
        """
        from .utils.integration import integrate_series

        return integrate_series(
            self,
            group=group,
            fugacities=fugacities,
            vector_factor=vector_factor,
            vector_power=vector_power,
            representation=representation,
            conjugacy_classes=conjugacy_classes,
            irrep_chi=irrep_chi,
            grading_var=grading_var,
            slansky=slansky,
        )

    # ------------------------------------------------------------------
    # Formatting & Export
    # ------------------------------------------------------------------

    def to_latex(self, grading_var: str | sp.Symbol | None = None) -> str:
        """Convert the series to a LaTeX string in ascending powers of `t`.

        Args:
            grading_var (str | sp.Symbol | None, optional): Grading variable.
                Defaults to `self.grading_var`.

        Returns:
            str: LaTeX representation of the series.
        """
        from .utils.utils import to_latex

        g_var = (
            self.grading_var
            if grading_var is None
            else _resolve_grading_var(self.expr, grading_var)
        )
        return to_latex(self.expr, grading_var=g_var)

    def to_mathematica(self, grading_var: str | sp.Symbol | None = None) -> str:
        """Convert the series to Mathematica syntax in ascending powers of `t`.

        Args:
            grading_var (str | sp.Symbol | None, optional): Grading variable.
                Defaults to `self.grading_var`.

        Returns:
            str: Mathematica expression string.
        """
        from .utils.utils import to_mathematica

        g_var = (
            self.grading_var
            if grading_var is None
            else _resolve_grading_var(self.expr, grading_var)
        )
        return to_mathematica(self.expr, grading_var=g_var)

    def __str__(self) -> str:
        """Return string representation in ascending powers of `t`.

        Returns:
            str: String representation in ascending powers of `t`.
        """
        return _format_ascending_str(self.expr, self.grading_var)

    def __repr__(self) -> str:
        """Return unambiguous ascending-power representation.

        Returns:
            str: Ascending-power string representation.
        """
        return _format_ascending_str(self.expr, self.grading_var)

    def _repr_latex_(self) -> str:
        """Return math-mode LaTeX representation for Jupyter display.

        Returns:
            str: Math-mode LaTeX representation.
        """
        return f"${self.to_latex()}$"

    def to_dict(self) -> dict[str, Any]:
        """Serialize this `SeriesResult` into a JSON-compatible dictionary.

        Unrefined polynomial series with non-negative integer or half-integer
        exponents are stored as integer coefficient lists under
        `"coefficients"`, whereas refined multivariate character series and
        rational functions store their symbolic expression string under
        `"expr"` alongside fugacity metadata.

        Returns:
            dict[str, Any]: Dictionary representation of the series.
        """
        out: dict[str, Any] = {}
        terms = _extract_ascending_terms(self.expr, self.grading_var)
        can_use_int_coeffs = False
        coeffs_int: list[int] = []
        if terms is not None and not self.fugacities:
            can_use_int_coeffs = True
            step_half = not self.double_charge
            max_idx = 0
            idx_map: dict[int, int] = {}
            for deg, c_val in terms:
                if deg < 0 or not c_val.is_Integer:
                    can_use_int_coeffs = False
                    break
                if step_half:
                    two_deg = sp.sympify(2 * deg)
                    if not two_deg.is_Integer:
                        can_use_int_coeffs = False
                        break
                    k_idx = int(two_deg)
                else:
                    deg_sym = sp.sympify(deg)
                    if not deg_sym.is_Integer:
                        can_use_int_coeffs = False
                        break
                    k_idx = int(deg_sym)
                idx_map[k_idx] = int(c_val)
                if k_idx > max_idx:
                    max_idx = k_idx
            if can_use_int_coeffs:
                if self.order is not None:
                    ord_idx = (
                        int(round(2 * float(self.order)))
                        if step_half
                        else int(round(float(self.order)))
                    )
                    max_idx = max(max_idx, ord_idx)
                coeffs_int = [idx_map.get(i, 0) for i in range(max_idx + 1)]

        if can_use_int_coeffs:
            out["coefficients"] = coeffs_int
        else:
            out["expr"] = str(self.expr)
        if self.order is not None:
            out["order"] = (
                int(self.order)
                if isinstance(self.order, float) and self.order.is_integer()
                else self.order
            )
        if str(self.grading_var) != "t":
            out["grading_var"] = str(self.grading_var)
        if self.fugacities:
            out["fugacities"] = [str(s) for s in self.fugacities]
        if self.node_fugacities:
            out["node_fugacities"] = {
                str(k): [str(s) for s in v]
                for k, v in self.node_fugacities.items()
            }
        if self.branch is not None:
            out["branch"] = self.branch
        if self.double_charge:
            out["double_charge"] = True
        if self.algebra is not None:
            out["algebra"] = self.algebra
        if self.slansky:
            out["slansky"] = True
        if self._decompositions is not None:
            from .utils.hwg import _flatten_tuple

            if isinstance(self._decompositions, dict):
                ser_dec: dict[str, Any] = {}
                for k_d, v_d in self._decompositions.items():
                    if isinstance(v_d, dict):
                        ser_dec[str(k_d)] = {
                            ",".join(str(x) for x in _flatten_tuple(wk)): int(
                                mv
                            )
                            for wk, mv in v_d.items()
                        }
                    else:
                        ser_dec[str(k_d)] = v_d
                out["decompositions"] = ser_dec
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any], **kwargs: Any) -> SeriesResult:
        """Construct a `SeriesResult` from a serialized dictionary.

        Args:
            data (dict[str, Any]): Dictionary produced by `SeriesResult.to_dict`
                or containing `"coefficients"` / `"expr"`.
            **kwargs (Any): Additional keyword overrides forwarded to
                `SeriesResult`.

        Returns:
            SeriesResult: Reconstructed `SeriesResult` instance.
        """
        return cls(data, **kwargs)

    def save(
        self,
        path: Any,
        format: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Save this `SeriesResult` to `.mqdb`, `.json`, or `.pkl` on disk.

        Args:
            path (str | Path): Destination file path.
            format (str | None, optional): Explicit format selector
                (`"mqdb"`, `"json"`, or `"pickle"`). Inferred from `path`
                extension when `None`. Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.save`.

        Returns:
            Path: Resolved output path written to disk.
        """
        from ..io import save as _save

        return _save(self, path, format=format, **kwargs)

    def to_json(self, path: Any = None, *, indent: int = 2) -> str:
        """Export this `SeriesResult` to a JSON string or file.

        Args:
            path (str | Path | None, optional): Output JSON file path. When
                `None`, returns the serialized JSON string without writing to
                disk. Defaults to `None`.
            indent (int, optional): JSON indentation width. Defaults to `2`.

        Returns:
            str: Serialized JSON string (or saved file path string when `path`
            is provided).
        """
        import json
        from pathlib import Path

        text = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            out_p = Path(path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(text + "\n", encoding="utf-8")
            return str(out_p)
        return text

    def to_pickle(self, path: Any, *, compress: bool = False) -> Any:
        """Serialize this `SeriesResult` to a Python pickle file.

        Args:
            path (str | Path): Destination `.pkl` or `.pkl.gz` file path.
            compress (bool, optional): If `True`, compresses the pickle stream
                with `gzip`. Defaults to `False`.

        Returns:
            Path: Resolved output file path.
        """
        from ..io import to_pickle as _to_pickle

        return _to_pickle(self, path, compress=compress)


def unrefine(
    hs: SeriesResult | sp.Expr, *nodes_or_fugacities: Any, **subs: Any
) -> SeriesResult:
    """Specialize all or selected global symmetry fugacities in `hs` to `1`.

    Args:
        hs (SeriesResult | sp.Expr): Input series or symbolic expression.
        *nodes_or_fugacities: Optional node indices or fugacity identifiers to
            unrefine.
        **subs: Explicit keyword specializations.

    Returns:
        SeriesResult: Unrefined or partially unrefined `SeriesResult`.
    """
    sr = hs if isinstance(hs, SeriesResult) else SeriesResult(hs)
    return sr.unrefine(*nodes_or_fugacities, **subs)


__all__ = [
    "SeriesResult",
    "_decompose_rational_ascending",
    "_extract_ascending_terms",
    "_format_ascending_str",
    "_resolve_grading_var",
    "_resolve_symbol_list",
    "_taylor_expand_rational",
    "unrefine",
]
