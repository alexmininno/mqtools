"""Continuous Molien--Weyl and discrete finite-group gauging for series.

Implements `integrate_series` (accessible on `SeriesResult` via
`hs.integrate(...)`), projecting graded character series onto invariants of:

1. Continuous Lie groups and algebras via the Weyl integration formula and unit
   circle residue extraction.
2. Abelian discrete symmetries Z_{n_1} x ... x Z_{n_k} via roots-of-unity
   averaging.
3. Non-abelian finite subgroups Gamma subset G_F (including the binary
   polyhedral subgroups BD_n, 2T, 2O, 2I subset SU(2) and custom conjugacy
   class tables) via Molien's theorem.
"""

from __future__ import annotations

import cmath
import itertools
import math
import re
from collections import Counter
from operator import add, neg
from typing import Any

import sympy as sp

from mqtools.hilbert_series.branches.higgs.utils import ResPoly
from mqtools.hilbert_series.result import (
    SeriesResult,
    _extract_ascending_terms,
    _resolve_grading_var,
    _resolve_symbol_list,
)
from mqtools.liealgebras.characters import star_product
from mqtools.liealgebras.properties import (
    canonicalize_algebra,
    dynkin_bourbaki_to_slansky,
)
from mqtools.liealgebras.root_space import RootSpace


def _parse_abelian_discrete(group_str: str) -> list[int] | None:
    """Parse an abelian discrete group specification into cyclic orders.

    Recognizes `"Zn"`, `"Z_n"`, and direct products delimited by `"x"`,
    `"*"`, or `"+"` (e.g. `"Z2"`, `"Z3"`, `"Z2 x Z2"`).

    Args:
        group_str (str): Group specification string.

    Returns:
        list[int] | None: List of cyclic group orders [n_1, ..., n_k], or
        `None` if `group_str` is not an abelian cyclic product.

    Raises:
        ValueError: If a parsed cyclic group order is less than 1.
    """
    parts = [p.strip() for p in re.split(r"(?:\s+x\s+|\*|\+)", group_str)]
    orders: list[int] = []
    for part in parts:
        m = re.fullmatch(r"[Zz]_?(\d+)", part)
        if not m:
            return None
        n_val = int(m.group(1))
        if n_val < 1:
            raise ValueError(f"Cyclic group order must be >= 1, got {part}.")
        orders.append(n_val)
    return orders if orders else None


def _get_binary_polyhedral_classes(
    group_str: str,
) -> list[tuple[int, list[complex]]] | None:
    """Return conjugacy classes `(|C|, [lambda_1, ...])` for finite Gamma.

    Supports:
    - Binary dihedral / dicyclic groups `"BDn"`, `"BD_n"`, `"Dic_n"` of order
      `4n` (`n >= 1`). Note that `"Dn"` is always parsed as the continuous Lie
      algebra `so(2n)`, never as a finite group.
    - Binary tetrahedral group `"2T"` / `"BT"` (order 24, E_6).
    - Binary octahedral group `"2O"` / `"BO"` (order 48, E_7).
    - Binary icosahedral group `"2I"` / `"BI"` (order 120, E_8).
    - Symmetric permutation groups `"Sn"` / `"Sym_n"` (order `n!`, `n >= 1`)
      and alternating permutation groups `"Altn"` (order `n! / 2`, `n >= 1`).

    Args:
        group_str (str): Finite group identifier.

    Returns:
        list[tuple[int, list[complex]]] | None: Conjugacy classes as
        `(size, eigenvalues)` tuples, or `None` if not a built-in finite
        group.

    Raises:
        ValueError: If a binary dihedral or permutation index `n < 1` is
            specified.
    """
    s = group_str.strip()
    m_bd = re.fullmatch(r"(?:BD|bd|Dic|dic)_?(\d+)", s)
    if m_bd:
        n = int(m_bd.group(1))
        if n < 1:
            raise ValueError(f"Binary dihedral index n must be >= 1, got {n}.")
        classes: list[tuple[int, list[complex]]] = [
            (1, [1.0 + 0.0j, 1.0 + 0.0j]),
            (1, [-1.0 + 0.0j, -1.0 + 0.0j]),
        ]
        for k in range(1, n):
            theta = cmath.pi * k / n
            classes.append((2, [cmath.exp(1j * theta), cmath.exp(-1j * theta)]))
        if n == 1:
            classes.append((1, [1j, -1j]))
            classes.append((1, [-1j, 1j]))
        else:
            classes.append((n, [1j, -1j]))
            classes.append((n, [1j, -1j]))
        return classes

    s_up = s.upper()
    if s_up in ("2T", "BT"):
        w6 = cmath.exp(1j * cmath.pi / 3.0)
        w3 = cmath.exp(2j * cmath.pi / 3.0)
        return [
            (1, [1.0 + 0.0j, 1.0 + 0.0j]),
            (1, [-1.0 + 0.0j, -1.0 + 0.0j]),
            (6, [1j, -1j]),
            (4, [w6, w6.conjugate()]),
            (4, [w6, w6.conjugate()]),
            (4, [w3, w3.conjugate()]),
            (4, [w3, w3.conjugate()]),
        ]

    if s_up in ("2O", "BO"):
        w6 = cmath.exp(1j * cmath.pi / 3.0)
        w3 = cmath.exp(2j * cmath.pi / 3.0)
        w8 = cmath.exp(1j * cmath.pi / 4.0)
        w8_3 = cmath.exp(3j * cmath.pi / 4.0)
        return [
            (1, [1.0 + 0.0j, 1.0 + 0.0j]),
            (1, [-1.0 + 0.0j, -1.0 + 0.0j]),
            (6, [1j, -1j]),
            (12, [1j, -1j]),
            (8, [w6, w6.conjugate()]),
            (8, [w3, w3.conjugate()]),
            (6, [w8, w8.conjugate()]),
            (6, [w8_3, w8_3.conjugate()]),
        ]

    if s_up in ("2I", "BI"):
        w6 = cmath.exp(1j * cmath.pi / 3.0)
        w3 = cmath.exp(2j * cmath.pi / 3.0)
        w10_1 = cmath.exp(1j * cmath.pi / 5.0)
        w10_3 = cmath.exp(3j * cmath.pi / 5.0)
        w5_1 = cmath.exp(2j * cmath.pi / 5.0)
        w5_2 = cmath.exp(4j * cmath.pi / 5.0)
        return [
            (1, [1.0 + 0.0j, 1.0 + 0.0j]),
            (1, [-1.0 + 0.0j, -1.0 + 0.0j]),
            (30, [1j, -1j]),
            (20, [w6, w6.conjugate()]),
            (20, [w3, w3.conjugate()]),
            (12, [w10_1, w10_1.conjugate()]),
            (12, [w10_3, w10_3.conjugate()]),
            (12, [w5_1, w5_1.conjugate()]),
            (12, [w5_2, w5_2.conjugate()]),
        ]

    m_sym = re.fullmatch(r"(?:S|s|Sym|sym)_?\(?(\d+)\)?", s)
    m_alt = re.fullmatch(r"(?:Alt|alt)_?\(?(\d+)\)?", s)
    if m_sym or m_alt:
        n = int((m_sym or m_alt).group(1))
        if n < 1:
            raise ValueError(f"Permutation group degree must be >= 1, got {n}.")
        is_alt = m_alt is not None

        def _partitions(rem: int, max_val: int) -> list[tuple[int, ...]]:
            """Generate integer partitions of `rem` with parts `<= max_val`.

            Args:
                rem (int): Remaining integer sum to partition.
                max_val (int): Maximum allowed part size.

            Returns:
                list[tuple[int, ...]]: Non-increasing partition tuples.
            """
            if rem == 0:
                return [()]
            out: list[tuple[int, ...]] = []
            for first in range(min(rem, max_val), 0, -1):
                for rest in _partitions(rem - first, first):
                    out.append((first, *rest))
            return out

        parts = sorted(_partitions(n, n), key=lambda p: (max(p), -len(p), p))
        n_fact = math.factorial(n)
        perm_classes: list[tuple[int, list[complex]]] = []
        for part in parts:
            if is_alt and (n - len(part)) % 2 != 0:
                continue
            counts = Counter(part)
            denom = 1
            for cyc_len, mult in counts.items():
                denom *= (cyc_len**mult) * math.factorial(mult)
            c_size = n_fact // denom
            eigs: list[complex] = []
            for cyc_len in part:
                for r in range(cyc_len):
                    eigs.append(cmath.exp(2j * cmath.pi * r / cyc_len))
            perm_classes.append((c_size, eigs))
        return perm_classes

    return None


def _parse_single_lie_factor(token: str) -> list[str]:
    """Normalize a single physics group or Cartan token into canonical factors.

    Args:
        token (str): Group or algebra token (e.g. `"SU(3)"`, `"SO(4)"`,
            `"USp(4)"`, `"U(2)"`, `"A2"`).

    Returns:
        list[str]: Canonical Cartan factor strings (e.g. `["A1", "A1"]` for
        `"SO(4)"`).

    Raises:
        ValueError: If a symplectic group has odd fundamental dimension or an
            orthogonal group has dimension less than 2.
    """
    t = token.strip()
    if t.upper() in ("U1", "U(1)", "SO(2)", "SO2", "D1"):
        return ["U1"]

    m_u = re.fullmatch(r"[Uu]\((\d+)\)|[Uu](\d+)", t)
    if m_u:
        n = int(m_u.group(1) or m_u.group(2))
        if n < 1:
            raise ValueError(f"Unitary group dimension must be >= 1: {t}")
        if n == 1:
            return ["U1"]
        return [f"A{n - 1}", "U1"]

    m_su = re.fullmatch(r"(?:SU|su|SL|sl)\(?(\d+)\)?", t)
    if m_su:
        n = int(m_su.group(1))
        if n < 1:
            raise ValueError(
                f"Special unitary group dimension must be >= 1: {t}"
            )
        if n == 1:
            return ["A0"]
        return [f"A{n - 1}"]

    m_usp = re.fullmatch(r"(?:USp|usp|USP|Sp|sp)\(?(\d+)\)?", t)
    if m_usp:
        n = int(m_usp.group(1))
        if n % 2 != 0:
            raise ValueError(
                f"Symplectic group {t} requires an even fundamental dimension "
                f"2r (or use Cartan notation 'C{n}')."
            )
        return [canonicalize_algebra(f"C{n // 2}")]

    m_so = re.fullmatch(r"(?:SO|so)\(?(\d+)\)?", t)
    if m_so:
        n = int(m_so.group(1))
        if n < 2:
            raise ValueError(f"Invalid orthogonal group dimension: {t}")
        if n == 2:
            return ["U1"]
        if n == 3:
            return ["A1"]
        if n == 4:
            return ["A1", "A1"]
        if n % 2 == 1:
            return [canonicalize_algebra(f"B{(n - 1) // 2}")]
        return [canonicalize_algebra(f"D{n // 2}")]

    if t.upper() == "D2":
        return ["A1", "A1"]

    return [canonicalize_algebra(t)]


def _parse_continuous_factors(group_str: str) -> list[str]:
    """Parse a composite Lie group/algebra string into canonical factors.

    Args:
        group_str (str): Group or algebra spec (e.g. `"SU(2) + U(1)"`).

    Returns:
        list[str]: Canonical factor list.
    """
    raw_parts = [
        p.strip()
        for p in re.split(r"(?:\+|\s+x\s+|\*)", group_str)
        if p.strip()
    ]
    factors: list[str] = []
    for p in raw_parts:
        factors.extend(_parse_single_lie_factor(p))
    return factors


def _clean_numeric(val: Any, tol: float = 1e-9) -> sp.Expr | int:
    """Round near-integer complex or float values to exact SymPy scalars.

    Args:
        val (Any): Numeric or symbolic scalar value to simplify.
        tol (float): Absolute tolerance for imaginary parts and integer
            rounding. Defaults to 1e-9.

    Returns:
        sp.Expr | int: Exact integer, rational approximation, or simplified
        SymPy expression.
    """
    if isinstance(val, (int, sp.Integer)):
        return int(val)
    if isinstance(val, complex) and abs(val.imag) < tol:
        real_v = val.real
        if abs(real_v - round(real_v)) < tol:
            return int(round(real_v))
        return sp.Rational(real_v).limit_denominator(10**9)
    if isinstance(val, (float, sp.Float)):
        fval = float(val)
        if abs(fval - round(fval)) < tol:
            return int(round(fval))
        return sp.Rational(fval).limit_denominator(10**9)

    def _snap_closed_scalar(expr_val: sp.Basic) -> int | sp.Rational | None:
        """Snap a symbol-free numeric SymPy scalar to `int` or `sp.Rational`.

        Args:
            expr_val (sp.Basic): Candidate SymPy expression with no free
                symbols.

        Returns:
            int | sp.Rational | None: Exact rounded scalar if real within `tol`,
            otherwise `None`.
        """
        if expr_val.free_symbols:
            return None
        try:
            cval = complex(expr_val.evalf())
        except (TypeError, ValueError, AttributeError):
            # Non-numeric or unevaluated symbolic expressions cannot be cast
            # to a complex float and are returned unchanged as symbolic terms.
            return None
        if abs(cval.imag) < tol:
            if abs(cval.real - round(cval.real)) < tol:
                return int(round(cval.real))
            return sp.Rational(cval.real).limit_denominator(10**9)
        return None

    val_sym = sp.sympify(val)
    if isinstance(val_sym, sp.Basic):
        snapped = _snap_closed_scalar(val_sym)
        if snapped is not None:
            return snapped

    val_s = sp.simplify(val_sym)
    if isinstance(val_s, sp.Basic):
        snapped_s = _snap_closed_scalar(val_s)
        if snapped_s is not None:
            return snapped_s
    return val_s


def _extract_constant_term_laurent(
    poly_expr: sp.Expr, target_vars: list[sp.Symbol]
) -> sp.Expr:
    """Extract the constant term (z^0) of a Laurent polynomial.

    Uses `ResPoly` when coefficients are purely numerical and falls back
    to symbolic power inspection when spectators (unrelated fugacities) are
    present.

    Args:
        poly_expr (sp.Expr): Laurent polynomial in `target_vars`.
        target_vars (list[sp.Symbol]): Integration variables `z`.

    Returns:
        sp.Expr: Coefficient of prod_i z_i^0.
    """
    expanded = sp.expand(poly_expr)
    if expanded == 0:
        return sp.Integer(0)

    target_set = set(target_vars)
    spectators = expanded.free_symbols - target_set
    if not spectators:
        var_to_idx = {v: i for i, v in enumerate(target_vars)}
        n_vars = len(target_vars)
        data_dict: dict[tuple[int, ...], complex] = {}
        for term in sp.Add.make_args(expanded):
            coeff, mono = term.as_coeff_Mul()
            exps = [0] * n_vars
            for factor in sp.Mul.make_args(mono):
                if isinstance(factor, sp.Pow):
                    base, exp = factor.as_base_exp()
                    if base in var_to_idx:
                        exps[var_to_idx[base]] = int(exp)
                elif factor in var_to_idx:
                    exps[var_to_idx[factor]] = 1
            key = tuple(exps)
            data_dict[key] = data_dict.get(key, 0.0) + complex(coeff)
        rp = ResPoly(data_dict, target_vars)
        return _clean_numeric(rp.get_constant_term())

    # Spectator variables present: keep terms where all target_vars have 0 power
    const_terms: list[sp.Expr] = []
    for term in sp.Add.make_args(expanded):
        powers = term.as_powers_dict()
        if all(int(powers.get(v, 0)) == 0 for v in target_vars):
            const_terms.append(term)
    return sp.Add(*const_terms) if const_terms else sp.Integer(0)


def integrate_series(
    series: SeriesResult | sp.Expr,
    group: str | None = None,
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
    """Project a graded series onto invariants of a group G.

    Implements three physical gauging mechanisms:

    1. **Continuous Lie Groups / Algebras**: Evaluates the Molien--Weyl contour
       integral over the maximal torus T_G:

           HS_gauged(t) = oint_{|z_i|=1} prod_{i=1..rank(G)}
                          (dz_i / (2 pi i z_i)) mu_G(z) V_G(t, z) HS(t; z)

       where mu_G(z) = prod_{alpha in Phi^+} (1 - z^alpha) is the reduced Haar
       measure and V_G(t, z) = (1 - t^p)^{rank(G)} prod_{alpha in Phi}
       (1 - t^p z^alpha) is included when `vector_factor=True`.
    2. **Abelian Discrete Groups** (Z_{n_1} x ... x Z_{n_k}): Averages the
       series over roots of unity omega_j = exp(2 pi i m_j / n_j).
    3. **Non-Abelian Finite Subgroups** (Gamma subset G_F): Evaluates the
       discrete Molien sum over the conjugacy classes C subset Gamma:

           HS_gauged(t) = (1 / |Gamma|) sum_{C subset Gamma} |C|
                          * bar(chi_irrep(g_C)) HS(t, g_C)

    Args:
        series (SeriesResult | sp.Expr): Input graded Hilbert series.
        group (str | None, optional): Group or Lie algebra name (e.g. `"SU2"`,
            `"A2"`, `"U1"`, `"Z2"`, `"Z2 x Z2"`, `"BD2"`, `"2T"`,
            `"2O"`, `"2I"`). Optional when `conjugacy_classes` is
            explicitly provided.
        fugacities (Any, optional): Target fugacity symbol(s), string names, or
            quiver node indices. Defaults to `None` (auto-detected).
        vector_factor (bool, optional): If `True`, multiplies the integrand by
            the 3d N=4 vector multiplet / F-term factor prior to
            Haar integration. Defaults to `False`.
        vector_power (int | float | None, optional): Power p of t^p in the
            vector multiplet factor. When `None`, defaults to `2` if
            `series.double_charge` is `True` and `1` otherwise.
        representation (str, optional): Eigenvalue substitution mode for finite
            subgroups: `"fundamental"` or `"torus"`. Defaults to
            `"fundamental"`.
        conjugacy_classes (list[tuple[int, list[Any]]] | None, optional):
            List of `(class_size, eigenvalues)` tuples for finite-group Molien
            averaging. Defaults to `None`.
        irrep_chi (list[Any] | None, optional): Character values
            chi_irrep(g_C) for each conjugacy class when projecting
            onto a non-trivial Gamma-isotypic component. Defaults to
            `None`.
        grading_var (str | sp.Symbol | None, optional): Grading variable `t`.
            Defaults to `None` (auto-detected from `series`).
        slansky (bool, optional): If `True`, uses Slansky root coordinates for
            continuous Lie group Haar measures. Defaults to `False`.

    Returns:
        SeriesResult: Invariant / gauged Hilbert series.

    Raises:
        ValueError: If neither `group` nor `conjugacy_classes` is provided,
            if `conjugacy_classes` or `irrep_chi` is malformed, or if the
            supplied fugacity count does not match the group rank.
    """
    from ..result import _taylor_expand_rational

    if hasattr(series, "to_sympy") and not isinstance(
        series, (SeriesResult, sp.Expr)
    ):
        f_arg = None if isinstance(fugacities, int) else fugacities
        sr = series.to_sympy(
            fugacities=f_arg,
            grading_var=grading_var if grading_var is not None else "t",
        )
    else:
        sr = (
            series if isinstance(series, SeriesResult) else SeriesResult(series)
        )
    g_var = _resolve_grading_var(sr, grading_var)
    was_rational_t = (
        sr.expr.has(g_var) and _extract_ascending_terms(sr.expr, g_var) is None
    )

    def _get_expanded_terms() -> list[tuple[Any, sp.Expr]]:
        """Extract ascending `g_var` terms, Taylor-expanding rational inputs.

        Returns:
            list[tuple[Any, sp.Expr]]: Sorted `(degree, coeff)` pairs.
        """
        t_list = _extract_ascending_terms(sr.expr, g_var)
        if t_list is None:
            if sr.expr.has(g_var):
                eff_o = sr.order if sr.order is not None else 10
                exp_e = _taylor_expand_rational(sr.expr, g_var, order=eff_o)
                t_list = _extract_ascending_terms(exp_e, g_var)
            if t_list is None:
                t_list = [(0, sr.expr)]
        return t_list

    # Resolve integer node index in fugacities if present on SeriesResult
    if isinstance(fugacities, int) and fugacities in sr.node_fugacities:
        fugacities = list(sr.node_fugacities[fugacities])
    elif isinstance(fugacities, (list, tuple)) and all(
        isinstance(x, int) and x in sr.node_fugacities for x in fugacities
    ):
        expanded_fugs: list[sp.Symbol] = []
        for x in fugacities:
            expanded_fugs.extend(sr.node_fugacities[x])
        fugacities = expanded_fugs

    # ------------------------------------------------------------------
    # Case 3: Non-Abelian Finite Subgroups (conjugacy_classes or built-in)
    # ------------------------------------------------------------------
    fin_classes = conjugacy_classes
    if fin_classes is None and group is not None:
        fin_classes = _get_binary_polyhedral_classes(group)

    if fin_classes is not None:
        if not fin_classes:
            raise ValueError("conjugacy_classes cannot be empty.")
        n_eigs = len(fin_classes[0][1])
        if n_eigs < 1:
            raise ValueError("Each conjugacy class must provide eigenvalues.")

        # Determine target fugacities (either N-1 torus vars or N fund vars)
        free_non_t = _resolve_symbol_list(sr, None, g_var)
        if fugacities is None:
            if len(free_non_t) in (n_eigs - 1, n_eigs) or (
                n_eigs == 2 and len(free_non_t) == 1
            ):
                target_vars = free_non_t
            else:
                raise ValueError(
                    f"Cannot auto-detect fugacities for finite subgroup of "
                    f"SU({n_eigs}) from free symbols {free_non_t}. Pass "
                    f"'fugacities' explicitly."
                )
        else:
            target_vars = _resolve_symbol_list(sr, fugacities, g_var)

        if irrep_chi is not None and len(irrep_chi) != len(fin_classes):
            raise ValueError(
                f"Length of irrep_chi ({len(irrep_chi)}) must match number of "
                f"conjugacy classes ({len(fin_classes)})."
            )

        total_order_group = sum(int(sz) for sz, _ in fin_classes)
        terms = _get_expanded_terms()

        rep_mode = representation.strip().lower()
        if rep_mode not in ("fundamental", "torus"):
            raise ValueError(
                f"Unsupported representation={representation!r}; expected "
                "'fundamental' or 'torus'."
            )
        new_series_expr = sp.Integer(0)

        for deg, coeff in terms:
            if coeff == 0:
                continue
            acc_coeff = sp.Integer(0)
            for c_idx, (c_size, eigs) in enumerate(fin_classes):
                chi_val = (
                    sp.conjugate(sp.sympify(irrep_chi[c_idx]))
                    if irrep_chi is not None
                    else 1
                )
                sub_map: dict[sp.Symbol, Any] = {}
                if len(target_vars) == n_eigs:
                    for v, lam in zip(target_vars, eigs, strict=False):
                        sub_map[v] = lam
                elif len(target_vars) == n_eigs - 1:
                    if rep_mode == "torus":
                        # Simple-root torus basis: z_k = lambda_k / lambda_{k+1}
                        for k_i, v in enumerate(target_vars):
                            sub_map[v] = eigs[k_i] / eigs[k_i + 1]
                    else:
                        # Fundamental-weight (Dynkin) basis:
                        # z_k = prod_{j=1}^k lambda_j
                        prod_val: Any = 1
                        for k_i, v in enumerate(target_vars):
                            prod_val = prod_val * eigs[k_i]
                            sub_map[v] = prod_val
                else:
                    raise ValueError(
                        f"Expected {n_eigs - 1} (Cartan) or {n_eigs} "
                        f"(fundamental) fugacities, got {len(target_vars)}: "
                        f"{target_vars}."
                    )

                evaluated = coeff.subs(sub_map)
                acc_coeff += c_size * chi_val * evaluated

            avg_coeff = _clean_numeric(acc_coeff / total_order_group)
            if avg_coeff != 0:
                new_series_expr += avg_coeff * (g_var**deg)

        eff_clone_ord = (
            10 if (was_rational_t and sr.order is None) else sr.order
        )
        return sr._clone(new_series_expr, order=eff_clone_ord)

    if group is None:
        raise ValueError(
            "Either 'group' or 'conjugacy_classes' must be provided to "
            "integrate()."
        )

    # ------------------------------------------------------------------
    # Case 2: Abelian Discrete Groups (Zn or Zn1 x Zn2 x ...)
    # ------------------------------------------------------------------
    cyclic_orders = _parse_abelian_discrete(group)
    if cyclic_orders is not None:
        k_factors = len(cyclic_orders)
        rep_mode_ab = representation.strip().lower()
        if fugacities is None:
            free_non_t = _resolve_symbol_list(sr, None, g_var)
            if len(free_non_t) == k_factors:
                target_vars = free_non_t
            elif k_factors == 1:
                w_matches = [
                    s for s in free_non_t if s.name in ("w", "omega", "eta")
                ]
                if len(w_matches) == 1:
                    target_vars = w_matches
                elif rep_mode_ab == "fundamental" and len(free_non_t) == 2:
                    target_vars = free_non_t
                else:
                    raise ValueError(
                        f"Cannot uniquely auto-detect 1 discrete fugacity from "
                        f"{free_non_t}. Pass 'fugacities' explicitly."
                    )
            else:
                raise ValueError(
                    f"Expected {k_factors} discrete fugacities for '{group}', "
                    f"but found {free_non_t}. Pass 'fugacities' explicitly."
                )
        else:
            exp_rk_ab = (
                None
                if (k_factors == 1 and rep_mode_ab == "fundamental")
                else k_factors
            )
            target_vars = _resolve_symbol_list(
                sr, fugacities, g_var, expected_rank=exp_rk_ab
            )

        is_su2_fund_ab = (
            k_factors == 1
            and rep_mode_ab == "fundamental"
            and len(target_vars) == 2
        )
        if len(target_vars) != k_factors and not is_su2_fund_ab:
            raise ValueError(
                f"Group '{group}' has {k_factors} cyclic factors, but "
                f"{len(target_vars)} fugacities were supplied: {target_vars}."
            )

        total_group_size = 1
        root_grids: list[list[Any]] = []
        for n_ord in cyclic_orders:
            total_group_size *= n_ord
            if n_ord == 1:
                root_grids.append([1])
            elif n_ord == 2:
                root_grids.append([1, -1])
            elif n_ord == 4:
                root_grids.append([1, sp.I, -1, -sp.I])
            else:
                root_grids.append(
                    [cmath.exp(2j * cmath.pi * j / n_ord) for j in range(n_ord)]
                )

        if irrep_chi is not None and len(irrep_chi) != total_group_size:
            raise ValueError(
                f"Length of irrep_chi ({len(irrep_chi)}) must match abelian "
                f"group order ({total_group_size})."
            )

        terms = _get_expanded_terms()

        new_series_expr = sp.Integer(0)
        for deg, coeff in terms:
            if coeff == 0:
                continue
            acc = sp.Integer(0)
            for elem_idx, root_tuple in enumerate(
                itertools.product(*root_grids)
            ):
                chi_ab = (
                    sp.conjugate(sp.sympify(irrep_chi[elem_idx]))
                    if irrep_chi is not None
                    else 1
                )
                if is_su2_fund_ab:
                    w_val = root_tuple[0]
                    w_inv = (
                        -sp.I
                        if w_val == sp.I
                        else sp.I
                        if w_val == -sp.I
                        else w_val.conjugate()
                        if isinstance(w_val, complex)
                        else 1 / w_val
                    )
                    sub_map = {target_vars[0]: w_val, target_vars[1]: w_inv}
                else:
                    sub_map = dict(zip(target_vars, root_tuple, strict=False))
                acc += chi_ab * coeff.subs(sub_map)
            avg_c = _clean_numeric(acc / total_group_size)
            if avg_c != 0:
                new_series_expr += avg_c * (g_var**deg)

        eff_clone_ord = (
            10 if (was_rational_t and sr.order is None) else sr.order
        )
        return sr._clone(new_series_expr, order=eff_clone_ord)

    # ------------------------------------------------------------------
    # Case 1: Continuous Lie Groups / Algebras (Molien--Weyl Integral)
    # ------------------------------------------------------------------
    factors = _parse_continuous_factors(group)
    factor_ranks: list[int] = []
    for f_alg in factors:
        if f_alg == "U1":
            factor_ranks.append(1)
        elif f_alg == "A0":
            factor_ranks.append(0)
        else:
            factor_ranks.append(RootSpace(f_alg).rank)

    total_rank = sum(factor_ranks)
    target_vars = _resolve_symbol_list(
        sr, fugacities, g_var, expected_rank=total_rank
    )
    if len(target_vars) != total_rank:
        raise ValueError(
            f"Continuous group '{group}' has total rank {total_rank}, but "
            f"{len(target_vars)} fugacities were provided: {target_vars}."
        )

    var_to_idx = {v: i for i, v in enumerate(target_vars)}
    name_to_idx = {v.name: i for i, v in enumerate(target_vars)}
    n_targets = len(target_vars)

    # Build sparse Haar measure and (if requested) N=4 vector multiplet factor
    haar_map: dict[tuple[int, ...], int] = {(0,) * n_targets: 1}
    all_root_exps: list[tuple[int, ...]] = []
    var_offset = 0
    for f_alg, r_f in zip(factors, factor_ranks, strict=False):
        sub_vars = target_vars[var_offset : var_offset + r_f]
        var_offset += r_f
        if f_alg in ("U1", "A0") or r_f == 0:
            continue
        rs = RootSpace(f_alg)
        pos_roots = rs.get_positive_roots_dynkin()
        if slansky:
            pos_roots = [
                tuple(dynkin_bourbaki_to_slansky(f_alg, tuple(r)))
                for r in pos_roots
            ]
        pos_monos = star_product(pos_roots, sub_vars)
        for m_pos in pos_monos:
            p_dict = m_pos.as_powers_dict()
            r_exp = [0] * n_targets
            for sym_b, exp_v in p_dict.items():
                if sym_b in var_to_idx:
                    r_exp[var_to_idx[sym_b]] += int(exp_v)
            r_tup = tuple(r_exp)
            neg_tup = tuple(-x for x in r_tup)
            all_root_exps.append(r_tup)
            all_root_exps.append(neg_tup)
            next_haar = dict(haar_map)
            for k_h, v_h in haar_map.items():
                k2 = tuple(map(add, k_h, r_tup))
                nv = next_haar.get(k2, 0) - v_h
                if nv == 0:
                    next_haar.pop(k2, None)
                else:
                    next_haar[k2] = nv
            haar_map = next_haar

    max_order = (
        10 if (was_rational_t and sr.order is None) else sr.order
    )

    def _decompose_targets(
        poly_expr: sp.Expr,
    ) -> dict[tuple[int, ...], sp.Expr]:
        """Map target-fugacity exponent tuples to spectator coefficients.

        Args:
            poly_expr (sp.Expr): Laurent polynomial in `target_vars`.

        Returns:
            dict[tuple[int, ...], sp.Expr]: Mapping from exponent tuples to
                spectator-variable coefficients.
        """
        expanded = sp.expand(poly_expr)
        if expanded == 0:
            return {}
        out_map: dict[tuple[int, ...], sp.Expr] = {}
        for term in sp.Add.make_args(expanded):
            coeff, rest = term.as_coeff_Mul()
            exps = [0] * n_targets
            rem_factors: list[sp.Expr] = []
            for factor in sp.Mul.make_args(rest):
                if factor == 1:
                    continue
                if isinstance(factor, sp.Pow):
                    base, exp = factor.as_base_exp()
                    idx = var_to_idx.get(
                        base,
                        name_to_idx.get(base.name)
                        if isinstance(base, sp.Symbol)
                        else None,
                    )
                    if idx is not None and exp.is_Integer:
                        exps[idx] += int(exp)
                    else:
                        rem_factors.append(factor)
                elif isinstance(factor, sp.Symbol):
                    idx = var_to_idx.get(factor, name_to_idx.get(factor.name))
                    if idx is not None:
                        exps[idx] += 1
                    else:
                        rem_factors.append(factor)
                else:
                    rem_factors.append(factor)
            spec_term = coeff * sp.Mul(*rem_factors) if rem_factors else coeff
            key = tuple(exps)
            new_c = out_map.get(key, sp.Integer(0)) + spec_term
            if new_c == 0:
                out_map.pop(key, None)
            else:
                out_map[key] = new_c
        return out_map

    series_raw_terms = _get_expanded_terms()
    series_decomposed: list[tuple[Any, dict[tuple[int, ...], sp.Expr]]] = []
    for s_deg, s_coeff in series_raw_terms:
        if max_order is not None and float(s_deg) > float(max_order) + 1e-9:
            continue
        s_map = _decompose_targets(s_coeff)
        if s_map:
            series_decomposed.append((s_deg, s_map))

    vec_decomposed: list[tuple[Any, dict[tuple[int, ...], int]]] = []
    p_exp: sp.Expr = sp.Integer(1)
    if not vector_factor:
        vec_decomposed.append((sp.Integer(0), {(0,) * n_targets: 1}))
    else:
        p_exp = (
            sp.Rational(str(vector_power))
            if isinstance(vector_power, float)
            else sp.sympify(vector_power)
            if vector_power is not None
            else (sp.Integer(2) if sr.double_charge else sp.Integer(1))
        )
        max_k_steps = (
            int(math.floor(float(max_order) / float(p_exp) + 1e-9))
            if max_order is not None
            else total_rank + len(all_root_exps)
        )
        vec_maps: list[dict[tuple[int, ...], int]] = [
            {} for _ in range(max_k_steps + 1)
        ]
        zero_r = (0,) * n_targets
        vec_maps[0] = {zero_r: 1}
        for r_tup in ([zero_r] * total_rank) + all_root_exps:
            for k_s in range(max_k_steps, 0, -1):
                src_m = vec_maps[k_s - 1]
                if not src_m:
                    continue
                dst_m = vec_maps[k_s]
                for k_e, v_e in src_m.items():
                    k2 = tuple(map(add, k_e, r_tup))
                    nv = dst_m.get(k2, 0) - v_e
                    if nv == 0:
                        dst_m.pop(k2, None)
                    else:
                        dst_m[k2] = nv
        for k_s, v_map in enumerate(vec_maps):
            if v_map:
                deg_k = k_s * p_exp
                if getattr(deg_k, "is_Integer", False):
                    deg_k = int(deg_k)
                vec_decomposed.append((deg_k, v_map))

    neg_haar_map = {tuple(map(neg, k)): v for k, v in haar_map.items()}
    inv_by_deg: dict[Any, sp.Expr] = {}
    for s_deg, s_map in series_decomposed:
        for v_deg, v_map in vec_decomposed:
            tot_deg = s_deg + v_deg
            if (
                max_order is not None
                and float(tot_deg) > float(max_order) + 1e-9
            ):
                continue
            pair_sum = sp.Integer(0)
            for s_exp, s_val in s_map.items():
                for v_exp, v_val in v_map.items():
                    h_val = neg_haar_map.get(tuple(map(add, s_exp, v_exp)))
                    if h_val is not None:
                        pair_sum += (h_val * v_val) * s_val
            if pair_sum != 0:
                inv_by_deg[tot_deg] = (
                    inv_by_deg.get(tot_deg, sp.Integer(0)) + pair_sum
                )

    new_series_expr = sp.Integer(0)
    for deg in sorted(inv_by_deg.keys(), key=lambda d: float(d)):
        c_inv = _clean_numeric(sp.expand(inv_by_deg[deg]))
        if c_inv != 0:
            new_series_expr += c_inv * (g_var**deg)

    clone_kwargs: dict[str, Any] = {"order": max_order}
    if (
        vector_factor
        and p_exp == 2
        and not getattr(sr, "_double_charge_explicit", False)
    ):
        clone_kwargs["double_charge"] = True
    return sr._clone(new_series_expr, **clone_kwargs)


__all__ = ["integrate_series"]
