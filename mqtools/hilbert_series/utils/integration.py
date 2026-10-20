r"""Continuous Molien--Weyl and discrete finite-group gauging for series.

Implements :func:`integrate_series` (accessible on ``SeriesResult`` via
``hs.integrate(...)``), projecting graded character series onto invariants of:

1. Continuous Lie groups and algebras via the Weyl integration formula and unit
   circle residue extraction.
2. Abelian discrete symmetries $\mathbb{Z}_{n_1} \times \dots \times
   \mathbb{Z}_{n_k}$ via roots-of-unity averaging.
3. Non-abelian finite subgroups $\Gamma \subset G_F$ (including the binary
   polyhedral subgroups $\mathbb{BD}_n, 2T, 2O, 2I \subset \mathrm{SU}(2)$ and
   custom conjugacy class tables) via Molien's theorem.
"""

from __future__ import annotations

import cmath
import itertools
import re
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
    r"""Parse an abelian discrete group specification into cyclic orders.

    Recognizes ``"Zn"``, ``"Z_n"``, and direct products delimited by ``"x"``,
    ``"*"``, or ``"+"`` (e.g. ``"Z2"``, ``"Z3"``, ``"Z2 x Z2"``).

    Args:
        group_str (str): Group specification string.

    Returns:
        list[int] | None: List of cyclic group orders $[n_1, \dots, n_k]$, or
        ``None`` if ``group_str`` is not an abelian cyclic product.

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
    r"""Return conjugacy classes $(|C|, [\lambda_1, \lambda_2])$ for $\Gamma$.

    Supports:
    - Binary dihedral / dicyclic groups ``"BDn"``, ``"BD_n"``, ``"Dn"``,
      ``"D_n"``, ``"Dic_n"`` of order $4n$ ($n \ge 2$). Note that ``"D2"`` and
      ``"D3"`` are only treated as binary dihedral when prefixed with ``"BD"``
      or ``"Dic"``, or when ``conjugacy_classes`` context is finite; for
      unambiguous Lie algebra vs. finite group parsing, ``"BDn"`` is always
      binary dihedral, and ``"Dn"`` is Lie algebra $\mathfrak{so}_{2n}$
      unless prefixed with ``"BD"`` or ``"Dic"``.
    - Binary tetrahedral group ``"2T"`` / ``"BT"`` (order $24$, $E_6$).
    - Binary octahedral group ``"2O"`` / ``"BO"`` (order $48$, $E_7$).
    - Binary icosahedral group ``"2I"`` / ``"BI"`` (order $120$, $E_8$).

    Args:
        group_str (str): Finite group identifier.

    Returns:
        list[tuple[int, list[complex]]] | None: Conjugacy classes as
        ``(size, [eig1, eig2])`` tuples, or ``None`` if not a built-in binary
        polyhedral group.

    Raises:
        ValueError: If a binary dihedral index $n < 1$ is specified.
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

    return None


def _parse_single_lie_factor(token: str) -> list[str]:
    r"""Normalize a single physics group or Cartan token into canonical factors.

    Args:
        token (str): Group or algebra token (e.g. ``"SU(3)"``, ``"SO(4)"``,
            ``"USp(4)"``, ``"U(2)"``, ``"A2"``).

    Returns:
        list[str]: Canonical Cartan factor strings (e.g. ``["A1", "A1"]`` for
        ``"SO(4)"``).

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
        if n == 1:
            return ["U1"]
        return [f"A{n - 1}", "U1"]

    m_su = re.fullmatch(r"(?:SU|su|SL|sl)\(?(\d+)\)?", t)
    if m_su:
        n = int(m_su.group(1))
        if n <= 1:
            return ["U1"]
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
    r"""Parse a composite Lie group/algebra string into canonical factors.

    Args:
        group_str (str): Group or algebra spec (e.g. ``"SU(2) + U(1)"``).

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
    r"""Round near-integer complex or float values to exact SymPy scalars.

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
        return sp.Rational(str(round(real_v, 8))).limit_denominator(10000)
    if isinstance(val, (float, sp.Float)):
        fval = float(val)
        if abs(fval - round(fval)) < tol:
            return int(round(fval))
        return sp.Rational(str(round(fval, 8))).limit_denominator(10000)

    val_s = sp.simplify(sp.sympify(val))
    try:
        cval = complex(val_s.evalf())
        if abs(cval.imag) < tol and not val_s.free_symbols:
            if abs(cval.real - round(cval.real)) < tol:
                return int(round(cval.real))
            return sp.Rational(str(round(cval.real, 8))).limit_denominator(
                10000
            )
    except (TypeError, ValueError, AttributeError):
        pass
    return val_s


def _extract_constant_term_laurent(
    poly_expr: sp.Expr, target_vars: list[sp.Symbol]
) -> sp.Expr:
    r"""Extract the constant term $(\vec{z}^0)$ of a Laurent polynomial.

    Uses :class:`ResPoly` when coefficients are purely numerical and falls back
    to symbolic power inspection when spectators (unrelated fugacities) are
    present.

    Args:
        poly_expr (sp.Expr): Laurent polynomial in ``target_vars``.
        target_vars (list[sp.Symbol]): Integration variables $\vec{z}$.

    Returns:
        sp.Expr: Coefficient of $\prod_i z_i^0$.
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
    r"""Project a graded series onto invariants of a group $G$.

    Implements three physical gauging mechanisms:

    1. **Continuous Lie Groups / Algebras**: Evaluates the Molien--Weyl contour
       integral over the maximal torus $T_G$:

       .. math::
           \mathrm{HS}_{\text{gauged}}(t) = \oint_{|z_i|=1}
           \prod_{i=1}^{\mathrm{rk}(G)} \frac{dz_i}{2\pi i z_i} \,
           \mu_G(\vec{z}) \, \mathcal{V}_G(t, \vec{z}) \,
           \mathrm{HS}(t; \vec{z}) \, ,

       where $\mu_G(\vec{z}) = \prod_{\alpha \in \Phi^+} (1 - \vec{z}^\alpha)$
       is the reduced Haar measure and $\mathcal{V}_G(t, \vec{z}) =
       (1 - t^p)^{\mathrm{rk}(G)} \prod_{\alpha \in \Phi} (1 - t^p
       \vec{z}^\alpha)$ is included when ``vector_factor=True``.
    2. **Abelian Discrete Groups** ($\mathbb{Z}_{n_1} \times \dots \times
       \mathbb{Z}_{n_k}$): Averages the series over roots of unity
       $\omega_j = e^{2\pi i m_j / n_j}$.
    3. **Non-Abelian Finite Subgroups** ($\Gamma \subset G_F$): Evaluates the
       discrete Molien sum over the conjugacy classes $C \subset \Gamma$:

       .. math::
           \mathrm{HS}_{\text{gauged}}(t) = \frac{1}{|\Gamma|}
           \sum_{C \subset \Gamma} |C| \, \overline{\chi_{\text{irrep}}(g_C)} \,
           \mathrm{HS}(t, g_C) \, .

    Args:
        series (SeriesResult | sp.Expr): Input graded Hilbert series.
        group (str | None, optional): Group or Lie algebra name (e.g. ``"SU2"``,
            ``"A2"``, ``"U1"``, ``"Z2"``, ``"Z2 x Z2"``, ``"BD2"``, ``"2T"``,
            ``"2O"``, ``"2I"``). Optional when ``conjugacy_classes`` is
            explicitly provided.
        fugacities (Any, optional): Target fugacity symbol(s), string names, or
            quiver node indices. Defaults to ``None`` (auto-detected).
        vector_factor (bool, optional): If ``True``, multiplies the integrand by
            the 3d $\mathcal{N}=4$ vector multiplet / F-term factor prior to
            Haar integration. Defaults to ``False``.
        vector_power (int | float | None, optional): Power $p$ of $t^p$ in the
            vector multiplet factor. When ``None``, defaults to ``2`` if
            ``series.double_charge`` is ``True`` and ``1`` otherwise.
        representation (str, optional): Eigenvalue substitution mode for finite
            subgroups: ``"fundamental"`` or ``"torus"``. Defaults to
            ``"fundamental"``.
        conjugacy_classes (list[tuple[int, list[Any]]] | None, optional):
            List of ``(class_size, eigenvalues)`` tuples for finite-group Molien
            averaging. Defaults to ``None``.
        irrep_chi (list[Any] | None, optional): Character values
            $\chi_{\text{irrep}}(g_C)$ for each conjugacy class when projecting
            onto a non-trivial $\Gamma$-isotypic component. Defaults to
            ``None``.
        grading_var (str | sp.Symbol | None, optional): Grading variable $t$.
            Defaults to ``None`` (auto-detected from ``series``).
        slansky (bool, optional): If ``True``, uses Slansky root coordinates for
            continuous Lie group Haar measures. Defaults to ``False``.

    Returns:
        SeriesResult: Invariant / gauged Hilbert series.

    Raises:
        ValueError: If neither ``group`` nor ``conjugacy_classes`` is provided,
            if ``conjugacy_classes`` or ``irrep_chi`` is malformed, or if the
            supplied fugacity count does not match the group rank.
    """
    sr = series if isinstance(series, SeriesResult) else SeriesResult(series)
    g_var = _resolve_grading_var(sr, grading_var)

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
        terms = _extract_ascending_terms(sr.expr, g_var)
        if terms is None:
            terms = [(0, sr.expr)]

        rep_mode = representation.strip().lower()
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
                        for k_i, v in enumerate(target_vars):
                            sub_map[v] = eigs[k_i] / eigs[k_i + 1]
                    else:
                        # Dynkin simple-root basis: z_k = prod_{j=1}^k lambda_j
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

        return sr._clone(new_series_expr)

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
            target_vars = _resolve_symbol_list(
                sr, fugacities, g_var, expected_rank=k_factors
            )

        if len(target_vars) != k_factors:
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

        terms = _extract_ascending_terms(sr.expr, g_var)
        if terms is None:
            terms = [(0, sr.expr)]

        new_series_expr = sp.Integer(0)
        for deg, coeff in terms:
            if coeff == 0:
                continue
            acc = sp.Integer(0)
            for root_tuple in itertools.product(*root_grids):
                sub_map = dict(zip(target_vars, root_tuple, strict=False))
                acc += coeff.subs(sub_map)
            avg_c = _clean_numeric(acc / total_group_size)
            if avg_c != 0:
                new_series_expr += avg_c * (g_var**deg)

        return sr._clone(new_series_expr)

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

    # Build Haar measure and (if requested) N=4 vector multiplet factor
    haar_poly = sp.Integer(1)
    all_root_monomials: list[sp.Expr] = []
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
        neg_roots = [tuple(-x for x in r) for r in pos_roots]
        pos_monos = star_product(pos_roots, sub_vars)
        neg_monos = star_product(neg_roots, sub_vars)
        for m_pos in pos_monos:
            haar_poly *= 1 - m_pos
        all_root_monomials.extend(pos_monos)
        all_root_monomials.extend(neg_monos)

    haar_poly = sp.expand(haar_poly)

    work_expr = sr.expr
    if vector_factor:
        p_exp = (
            sp.Rational(str(vector_power))
            if isinstance(vector_power, float)
            else sp.sympify(vector_power)
            if vector_power is not None
            else (sp.Integer(2) if sr.double_charge else sp.Integer(1))
        )
        t_pow_term = g_var**p_exp
        vec_poly = (1 - t_pow_term) ** total_rank
        for root_mono in all_root_monomials:
            vec_poly *= 1 - t_pow_term * root_mono
        work_expr = sp.expand(work_expr * sp.expand(vec_poly))

    terms = _extract_ascending_terms(work_expr, g_var)
    if terms is None:
        terms = [(0, work_expr)]

    max_order = sr.order
    new_series_expr = sp.Integer(0)
    for deg, coeff in terms:
        if max_order is not None and float(deg) > float(max_order) + 1e-9:
            continue
        if coeff == 0:
            continue
        integrand_k = sp.expand(coeff * haar_poly)
        c_inv = _extract_constant_term_laurent(integrand_k, target_vars)
        if c_inv != 0:
            new_series_expr += c_inv * (g_var**deg)

    return sr._clone(new_series_expr)


__all__ = ["integrate_series"]
