"""Hall--Littlewood polynomials, Slodowy slices, and star-quiver gluing.

Implements pole-free Kostant--Weyl character straightening and Macdonald
Gelfand--Tsetlin horizontal-strip dynamic programming for Hall--Littlewood
polynomials `P_lambda^G(x; t)`, modified dual Hall--Littlewood polynomials
`Q_hat_{sigma, G}^n(x; t)`, nilpotent-cone Slodowy slice Hilbert series
`S_{N, rho}^G` with background magnetic fluxes across classical and
exceptional Lie algebras `A_r`--`E_8`, generalized `T_rho^sigma(G)` Coulomb
branch Hilbert series, 3d mirror star-quiver gluing, and 4d Class S
Hall--Littlewood indices.
"""

from __future__ import annotations

import collections
import functools
import math
import numbers
import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_decomp

from ....liealgebras.nilpotent_orbits import (
    NilpotentOrbit,
    get_nilpotent_orbit,
)
from ....liealgebras.properties import (
    canonicalize_algebra,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
)
from ....liealgebras.representations import Representation, weyl_dimension
from ....liealgebras.root_space import RootSpace
from ...result import SeriesResult
from ...utils.plethystics import PolySeries


__all__ = [
    "class_s_hl_index",
    "dual_hall_littlewood_polynomial",
    "hall_littlewood_polynomial",
    "hilbert_series_star_quiver",
    "slodowy_slice_hs",
    "t_rho_sigma_coulomb_hs",
]


class _AlgebraSpec(NamedTuple):
    """Internal canonical description of a classical or exceptional algebra.

    Attributes:
        kind (str): `"U"` for unitary `U(N)`, or `"simple"` for semisimple
            Cartan algebras (including `"D2"`).
        u_rank (int): Matrix rank `N` for `U(N)`, else `0`.
        classical_family (str | None): `"U"`, `"A"`, `"B"`, `"C"`, `"D"`, or
            `None` for exceptional `G2`, `F4`, `E6`, `E7`, `E8`.
        classical_rank (int): Classical rank (`N` for `U(N)`, `r` for
            `A_r`, `B_r`, `C_r`, `D_r`, `0` for exceptional).
        rs_bourbaki (RootSpace): Bourbaki-ordered `RootSpace` (`A_{N-1}` for
            `U(N)` with `N >= 2`, `A0` for `U(1)`).
        slansky (bool): Effective Slansky numbering flag.
    """

    kind: str
    u_rank: int
    classical_family: str | None
    classical_rank: int
    rs_bourbaki: RootSpace
    slansky: bool


def _validate_hl_order(order: int | float) -> tuple[int, int | float]:
    """Validate conformal-dimension truncation `order` onto the `2x` lattice.

    Args:
        order (int | float): Maximum conformal dimension `Delta <= order`
            (must be a non-negative integer or half-integer).

    Returns:
        tuple[int, int | float]: Pair `(order_2x, clean_order)` where
        `order_2x = int(round(2 * order))`.

    Raises:
        TypeError: If `order` is a boolean or non-real value.
        ValueError: If `order < 0`, non-finite, or `2 * order` is not an
            integer.
    """
    if isinstance(order, bool) or not isinstance(order, numbers.Real):
        raise TypeError(
            f"order must be a non-negative int or half-integer float, "
            f"got {type(order).__name__}."
        )
    f_ord = float(order)
    if math.isnan(f_ord) or math.isinf(f_ord) or f_ord < 0.0:
        raise ValueError(f"order must be finite and >= 0, got {order!r}.")
    scaled = 2.0 * f_ord
    order_2x = int(round(scaled))
    if abs(scaled - order_2x) > 1e-9:
        raise ValueError(
            f"order must be an integer or half-integer, got {order!r}."
        )
    clean_ord: int | float = (
        order_2x // 2 if order_2x % 2 == 0 else order_2x / 2.0
    )
    return order_2x, clean_ord


def _validate_max_weyl_terms(max_weyl_terms: int) -> int:
    """Validate the `max_weyl_terms` complexity guard parameter.

    Args:
        max_weyl_terms (int): Positive integer cap on expanded Kostant--Weyl
            numerator terms.

    Returns:
        int: Validated positive integer threshold.

    Raises:
        TypeError: If `max_weyl_terms` is a boolean or non-integer.
        ValueError: If `max_weyl_terms <= 0`.
    """
    if isinstance(max_weyl_terms, bool) or not isinstance(
        max_weyl_terms, numbers.Integral
    ):
        raise TypeError(
            "max_weyl_terms must be a positive integer, "
            f"got {type(max_weyl_terms).__name__}."
        )
    val = int(max_weyl_terms)
    if val <= 0:
        raise ValueError(f"max_weyl_terms must be > 0, got {val}.")
    return val


def _parse_exact_half_int(val: Any, context: str) -> Fraction:
    """Coerce an integer or half-integer weight entry into an exact `Fraction`.

    Args:
        val (Any): Weight or magnetic flux entry (`int`, `Fraction`,
            `sp.Rational`, or half-integer `float`).
        context (str): Parameter name for error diagnostics.

    Returns:
        Fraction: Exact fraction with denominator `1` or `2`.

    Raises:
        TypeError: If `val` is a boolean or non-numeric object.
        ValueError: If `val` is not an integer or half-integer.
    """
    if isinstance(val, bool):
        raise TypeError(f"{context} entries cannot be bool.")
    if isinstance(val, (int, np.integer)):
        return Fraction(int(val), 1)
    if isinstance(val, Fraction):
        if val.denominator in (1, 2):
            return val
        raise ValueError(
            f"{context} entry {val!r} must be an integer or half-integer."
        )
    if isinstance(val, sp.Rational):
        frac = Fraction(int(val.p), int(val.q))
        if frac.denominator in (1, 2):
            return frac
        raise ValueError(
            f"{context} entry {val!r} must be an integer or half-integer."
        )
    if isinstance(val, numbers.Real):
        f_val = float(val)
        if math.isnan(f_val) or math.isinf(f_val):
            raise ValueError(f"{context} entry {val!r} must be finite.")
        twice = int(round(2.0 * f_val))
        if abs(2.0 * f_val - twice) <= 1e-9:
            return Fraction(twice, 2)
        raise ValueError(
            f"{context} entry {val!r} must be an integer or half-integer."
        )
    raise TypeError(
        f"{context} entries must be integers or half-integers, got {val!r}."
    )


def _parse_exact_rational(val: Any, context: str) -> Fraction:
    """Coerce a numeric weight coordinate into an exact `Fraction`.

    Args:
        val (Any): Rational or floating-point coordinate entry.
        context (str): Parameter name for error messages.

    Returns:
        Fraction: Exact rational coordinate.

    Raises:
        TypeError: If `val` is boolean or non-numeric.
        ValueError: If `val` is non-finite.
    """
    if isinstance(val, bool):
        raise TypeError(f"{context} entries cannot be bool.")
    if isinstance(val, (int, np.integer)):
        return Fraction(int(val), 1)
    if isinstance(val, Fraction):
        return val
    if isinstance(val, sp.Rational):
        return Fraction(int(val.p), int(val.q))
    if isinstance(val, numbers.Real):
        f_val = float(val)
        if math.isnan(f_val) or math.isinf(f_val):
            raise ValueError(f"{context} entry {val!r} must be finite.")
        return Fraction(f_val).limit_denominator(10_000)
    raise TypeError(f"{context} entries must be real numbers, got {val!r}.")


def _resolve_algebra_spec(
    algebra: str | RootSpace, slansky: bool | None
) -> _AlgebraSpec:
    """Normalize an algebra identifier or `RootSpace` to `_AlgebraSpec`.

    Preserves low-rank classical distinctions (`U(N)`, `B1`/`SO(3)`,
    `C1`/`USp(2)`, `D2`/`SO(4)`) required for orthogonal weight coordinates.

    Args:
        algebra (str | RootSpace): Classical or exceptional Lie algebra
            identifier (`"U(N)"`, `"SU(N)"`, `"SO(M)"`, `"USp(2N)"`, or
            Cartan label `"A_r"`--`"E8"`) or `RootSpace` instance.
        slansky (bool | None): Slansky numbering override (`None` inherits
            from `algebra` if `RootSpace`, else `False`).

    Returns:
        _AlgebraSpec: Canonical internal algebra specification.

    Raises:
        TypeError: If `algebra` is neither `str` nor `RootSpace`.
        ValueError: If `algebra` is trivial, composite (other than `U(N)` or
            `D2`/`SO(4)`), or unrecognized.
    """
    if isinstance(algebra, RootSpace):
        eff_sl = algebra.slansky if slansky is None else bool(slansky)
        alg_id = algebra.algebra
        if alg_id == "U1":
            return _AlgebraSpec("U", 1, "U", 1, RootSpace("A0"), eff_sl)
        m_au = re.fullmatch(r"A(\d+) \+ U1", alg_id)
        if m_au:
            n_u = int(m_au.group(1)) + 1
            return _AlgebraSpec(
                "U", n_u, "U", n_u, RootSpace(f"A{n_u - 1}"), eff_sl
            )
        if alg_id == "A0" or " + " in alg_id:
            raise ValueError(
                f"Expected a simple Lie algebra, D2/SO(4), or U(N), "
                f"got {alg_id!r}."
            )
        rs_b = algebra if not algebra.slansky else RootSpace(alg_id, False)
        fam = alg_id[0] if alg_id[0] in ("A", "B", "C", "D") else None
        c_rk = rs_b.rank if fam is not None else 0
        return _AlgebraSpec("simple", 0, fam, c_rk, rs_b, eff_sl)

    if not isinstance(algebra, str):
        raise TypeError(
            f"algebra must be a str or RootSpace, got {type(algebra).__name__}."
        )
    eff_sl = bool(slansky) if slansky is not None else False
    s = algebra.strip()
    m_u = re.fullmatch(r"U\s*(?:\(\s*(\d+)\s*\)|_?(\d+))", s, re.IGNORECASE)
    if m_u:
        n_u = int(m_u.group(1) or m_u.group(2))
        if n_u < 1:
            raise ValueError(f"U(N) requires N >= 1, got {algebra!r}.")
        rs_u = RootSpace("A0" if n_u == 1 else f"A{n_u - 1}")
        return _AlgebraSpec("U", n_u, "U", n_u, rs_u, eff_sl)
    if re.fullmatch(r"(?:(?:SO|Spin|O)\s*\(\s*2\s*\)|D_?1)", s, re.IGNORECASE):
        return _AlgebraSpec("U", 1, "U", 1, RootSpace("A0"), eff_sl)
    if re.fullmatch(r"(?:(?:SO|Spin|O)\s*\(\s*3\s*\)|B_?1)", s, re.IGNORECASE):
        return _AlgebraSpec("simple", 0, "B", 1, RootSpace("A1"), eff_sl)
    if re.fullmatch(r"(?:(?:USp|Sp)\s*\(\s*2\s*\)|C_?1)", s, re.IGNORECASE):
        return _AlgebraSpec("simple", 0, "C", 1, RootSpace("A1"), eff_sl)

    canon = canonicalize_algebra(s)
    if canon == "U1":
        return _AlgebraSpec("U", 1, "U", 1, RootSpace("A0"), eff_sl)
    if canon == "A0" or " + " in canon:
        raise ValueError(
            f"Expected a simple Lie algebra, D2/SO(4), or U(N), "
            f"got {algebra!r}."
        )
    rs_b = RootSpace(canon, slansky=False)
    fam = canon[0] if canon[0] in ("A", "B", "C", "D") else None
    c_rk = rs_b.rank if fam is not None else 0
    return _AlgebraSpec("simple", 0, fam, c_rk, rs_b, eff_sl)


def _coerce_weight_to_bourbaki_dynkin(
    spec: _AlgebraSpec,
    weight: Sequence[Any],
    basis: str,
    *,
    context: str = "weight",
) -> tuple[tuple[int, ...], int, tuple[int, ...] | None, int]:
    """Convert an orthogonal or Dynkin weight into Bourbaki Dynkin labels.

    Args:
        spec (_AlgebraSpec): Canonical algebra specification.
        weight (Sequence[Any]): Dominant weight or magnetic flux vector.
        basis (str): Coordinate basis (`"orthogonal"` or `"dynkin"`).
        context (str, optional): Parameter label for error messages. Defaults
            to `"weight"`.

    Returns:
        tuple[tuple[int, ...], int, tuple[int, ...] | None, int]: Tuple
        `(dynkin_bourbaki, u_shift_mN, unitary_partition, d_orth_sign)` where
        `d_orth_sign` is `-1` when an orthogonal `D_r` weight has `n_r < 0`,
        else `+1`.

    Raises:
        TypeError: If `weight` is not a sequence or `basis` is not a string.
        ValueError: If `basis` is unrecognized or `weight` violates length,
            integrality, or dominant-chamber constraints.
    """
    if not isinstance(basis, str):
        raise TypeError(f"basis must be a str, got {type(basis).__name__}.")
    b_norm = basis.strip().lower()
    if b_norm not in ("orthogonal", "dynkin"):
        raise ValueError(
            f"basis must be 'orthogonal' or 'dynkin', got {basis!r}."
        )
    if isinstance(weight, (str, bytes)) or not isinstance(weight, Sequence):
        raise TypeError(f"{context} must be a sequence of numeric coordinates.")

    if b_norm == "dynkin":
        fracs = [_parse_exact_half_int(x, context) for x in weight]
        if any(f.denominator != 1 for f in fracs):
            raise ValueError(f"Dynkin {context} entries must be integers.")
        ints = [int(f.numerator) for f in fracs]
        if spec.kind == "U":
            n_u = spec.u_rank
            if n_u == 1:
                if len(ints) != 1:
                    raise ValueError(
                        f"U(1) {context} requires length 1, got {len(ints)}."
                    )
                return (), ints[0], (0,), 1
            if len(ints) not in (n_u - 1, n_u):
                raise ValueError(
                    f"U({n_u}) Dynkin {context} requires length {n_u - 1} or "
                    f"{n_u}, got {len(ints)}."
                )
            dyn_u = ints[: n_u - 1]
            if any(x < 0 for x in dyn_u):
                raise ValueError(
                    f"Dominant Dynkin {context} entries must be >= 0."
                )
            shift_u = ints[n_u - 1] if len(ints) == n_u else 0
            lam_u = tuple(sum(dyn_u[j:]) for j in range(n_u - 1)) + (0,)
            return tuple(dyn_u), shift_u, lam_u, 1

        rk = spec.rs_bourbaki.rank
        if len(ints) != rk:
            raise ValueError(
                f"{spec.rs_bourbaki.algebra} Dynkin {context} requires length "
                f"{rk}, got {len(ints)}."
            )
        if any(x < 0 for x in ints):
            raise ValueError(
                f"Dominant Dynkin {context} requires non-negative integers, "
                f"got {ints!r}."
            )
        dyn_t = tuple(ints)
        if spec.slansky and spec.rs_bourbaki.algebra != "D2":
            dyn_t = dynkin_slansky_to_bourbaki(spec.rs_bourbaki.algebra, dyn_t)
        lam_a = (
            tuple(sum(dyn_t[j:]) for j in range(rk)) + (0,)
            if spec.classical_family == "A"
            else None
        )
        d_sgn = (
            -1
            if (spec.classical_family == "D" and dyn_t[-2] > dyn_t[-1])
            else 1
        )
        return dyn_t, 0, lam_a, d_sgn

    # Orthogonal basis
    if spec.classical_family is None:
        raise ValueError(
            f"Orthogonal basis is not defined for exceptional algebra "
            f"{spec.rs_bourbaki.algebra!r}; pass basis='dynkin'."
        )
    fam = spec.classical_family
    rk = spec.classical_rank

    if fam == "U":
        if len(weight) != rk:
            raise ValueError(
                f"U({rk}) orthogonal {context} requires length {rk}, "
                f"got {len(weight)}."
            )
        fracs_u = [_parse_exact_half_int(x, context) for x in weight]
        if any(f.denominator != 1 for f in fracs_u):
            raise ValueError(f"U({rk}) orthogonal {context} must be integers.")
        m_u = [int(f.numerator) for f in fracs_u]
        for i in range(rk - 1):
            if m_u[i] < m_u[i + 1]:
                raise ValueError(
                    f"Dominant U({rk}) orthogonal {context} must be "
                    f"non-increasing, got {m_u!r}."
                )
        sh = m_u[-1]
        lam = tuple(x - sh for x in m_u)
        dyn = tuple(m_u[i] - m_u[i + 1] for i in range(rk - 1))
        return dyn, sh, lam, 1

    if fam == "A":
        n_a = rk + 1
        if len(weight) != n_a:
            raise ValueError(
                f"SU({n_a}) orthogonal {context} requires length {n_a}, "
                f"got {len(weight)}."
            )
        q_a = [_parse_exact_rational(x, context) for x in weight]
        diffs = [q_a[i] - q_a[i + 1] for i in range(rk)]
        if any(d.denominator != 1 or d.numerator < 0 for d in diffs):
            raise ValueError(
                f"Dominant SU({n_a}) orthogonal {context} requires "
                f"non-negative integer differences, got {list(weight)!r}."
            )
        dyn = tuple(int(d.numerator) for d in diffs)
        sh = (
            int(q_a[-1].numerator)
            if all(x.denominator == 1 for x in q_a)
            else 0
        )
        lam = tuple(sum(dyn[j:]) for j in range(rk)) + (0,)
        return dyn, sh, lam, 1

    if len(weight) != rk:
        raise ValueError(
            f"{fam}{rk} orthogonal {context} requires length {rk}, "
            f"got {len(weight)}."
        )
    fracs = [_parse_exact_half_int(x, context) for x in weight]
    denoms = {f.denominator for f in fracs}
    if len(denoms) > 1:
        raise ValueError(
            f"{fam}{rk} orthogonal {context} entries must be either all "
            f"integers or all half-integers, got {list(weight)!r}."
        )
    if fam == "C" and 2 in denoms:
        raise ValueError(
            f"C{rk} orthogonal {context} entries must be integers, "
            f"got {list(weight)!r}."
        )
    if fam in ("B", "C"):
        for i in range(rk - 1):
            if fracs[i] < fracs[i + 1]:
                raise ValueError(
                    f"Dominant {fam}{rk} orthogonal {context} must satisfy "
                    f"n_1 >= ... >= n_{rk} >= 0."
                )
        if fracs[-1] < 0:
            raise ValueError(
                f"Dominant {fam}{rk} orthogonal {context} requires n_{rk} >= 0."
            )
        last_a = int(2 * fracs[-1]) if fam == "B" else int(fracs[-1])
        dyn = tuple(int(fracs[i] - fracs[i + 1]) for i in range(rk - 1)) + (
            last_a,
        )
        return dyn, 0, None, 1

    # Family D_r (r >= 2)
    for i in range(rk - 2):
        if fracs[i] < fracs[i + 1]:
            raise ValueError(
                f"Dominant D{rk} orthogonal {context} must satisfy "
                f"n_1 >= ... >= n_{rk - 1} >= |n_{rk}|."
            )
    if fracs[rk - 2] < abs(fracs[rk - 1]):
        raise ValueError(
            f"Dominant D{rk} orthogonal {context} requires "
            f"n_{rk - 1} >= |n_{rk}|, got {list(weight)!r}."
        )
    pref = tuple(int(fracs[i] - fracs[i + 1]) for i in range(rk - 2))
    a_m1 = int(fracs[rk - 2] - fracs[rk - 1])
    a_m = int(fracs[rk - 2] + fracs[rk - 1])
    return pref + (a_m1, a_m), 0, None, (-1 if fracs[rk - 1] < 0 else 1)


def _coerce_grading_symbol(grading_var: Any) -> sp.Symbol:
    """Coerce `grading_var` into a positive SymPy `Symbol`.

    Args:
        grading_var (Any): Grading variable string or `sp.Symbol`.

    Returns:
        sp.Symbol: Grading symbol (defaulting to positive `t`).

    Raises:
        TypeError: If `grading_var` is neither `str` nor `sp.Symbol`.
        ValueError: If `grading_var` is an empty string.
    """
    if isinstance(grading_var, sp.Symbol):
        return grading_var
    if isinstance(grading_var, str):
        name = grading_var.strip()
        if not name:
            raise ValueError("grading_var cannot be an empty string.")
        return sp.Symbol(name, positive=True)
    raise TypeError(
        f"grading_var must be a str or sympy.Symbol, "
        f"got {type(grading_var).__name__}."
    )


def _resolve_fugacity_list(
    fugacities: Any,
    count: int,
    prefix: str,
    g_sym: sp.Symbol,
    *,
    alt_count: int | None = None,
) -> list[sp.Expr]:
    """Resolve user `fugacities` into an ordered list of SymPy expressions.

    Args:
        fugacities (Any): `None`, string prefix, sequence of symbols or
            expressions, or index-to-symbol mapping.
        count (int): Primary expected number of fugacity variables.
        prefix (str): Default symbol prefix (`"x"` or `"z"`).
        g_sym (sp.Symbol): Grading variable symbol (avoided on default naming).
        alt_count (int | None, optional): Optional secondary valid length (such
            as `N` orthogonal variables on `SU(N)`). Defaults to `None`.

    Returns:
        list[sp.Expr]: Resolved symbolic fugacity expressions.

    Raises:
        TypeError: If `fugacities` has an unsupported container type.
        ValueError: If the sequence length or mapping index is out of range.
    """
    eff_pref = f"_{prefix}" if g_sym.name.startswith(prefix) else prefix
    defaults: list[sp.Expr] = [
        sp.Symbol(f"{eff_pref}{i + 1}", positive=True) for i in range(count)
    ]
    if fugacities is None:
        return defaults
    if isinstance(fugacities, str):
        p_str = fugacities.strip()
        if not p_str:
            raise ValueError("fugacities prefix cannot be empty.")
        if count == 1 and p_str != g_sym.name:
            return [sp.Symbol(p_str, positive=True)]
        return [
            sp.Symbol(f"{p_str}{i + 1}", positive=True) for i in range(count)
        ]
    if isinstance(fugacities, Mapping):
        out = list(defaults)
        for k, v in fugacities.items():
            if isinstance(k, bool) or not isinstance(k, numbers.Integral):
                raise TypeError(
                    f"Fugacity mapping keys must be integer indices, got {k!r}."
                )
            idx = int(k)
            if idx < 0 or idx >= count:
                raise ValueError(
                    f"Fugacity index {idx} out of range for {count} variables."
                )
            out[idx] = (
                sp.Symbol(v, positive=True)
                if isinstance(v, str)
                else sp.sympify(v)
            )
        return out
    if isinstance(fugacities, Sequence):
        valid_lens = (count,) if alt_count is None else (count, int(alt_count))
        if len(fugacities) not in valid_lens:
            exp_msg = (
                f"{count}" if alt_count is None else f"{count} or {alt_count}"
            )
            raise ValueError(
                f"Expected {exp_msg} fugacities, got {len(fugacities)}."
            )
        return [
            sp.Symbol(v, positive=True) if isinstance(v, str) else sp.sympify(v)
            for v in fugacities
        ]
    raise TypeError(
        "fugacities must be None, str, Sequence, or Mapping[int, Any], "
        f"got {type(fugacities).__name__}."
    )


@functools.lru_cache(maxsize=256)
def _subdiagram_casimir_degrees(
    algebra: str, active_mask: tuple[bool, ...]
) -> tuple[int, ...]:
    """Compute Casimir degrees of a Dynkin subdiagram via Kostant heights.

    For any semisimple subdiagram `J` of `algebra`, counts positive roots
    supported in `J` by simple-root height `N_h` and returns `d_i = 1 + e_i`
    from the conjugate partition of `(N_1, N_2, ...)`.

    Args:
        algebra (str): Canonical Bourbaki Cartan identifier.
        active_mask (tuple[bool, ...]): Active simple-root mask of length `r`.

    Returns:
        tuple[int, ...]: Sorted Casimir degrees `(d_1, ..., d_k)` of `W_J`.
    """
    k = sum(1 for flag in active_mask if flag)
    if k == 0 or algebra in ("A0", "U1"):
        return ()
    rs = RootSpace(algebra, slansky=False)
    pos_s = rs.get_positive_roots_simple()
    by_height: dict[int, int] = {}
    for rt in pos_s:
        if all(
            rt[i] == 0 for i, active in enumerate(active_mask) if not active
        ):
            h = sum(rt)
            by_height[h] = by_height.get(h, 0) + 1
    degs = [
        1 + sum(1 for nh in by_height.values() if nh >= idx)
        for idx in range(1, k + 1)
    ]
    return tuple(sorted(degs))


def _algebra_casimir_degrees(spec: _AlgebraSpec) -> tuple[int, ...]:
    """Return full Casimir degrees `(d_1, ..., d_r)` of `spec`.

    Args:
        spec (_AlgebraSpec): Canonical algebra specification.

    Returns:
        tuple[int, ...]: Sorted Casimir degrees (`(1, ..., N)` for `U(N)`).
    """
    if spec.kind == "U":
        return tuple(range(1, spec.u_rank + 1))
    rk = spec.rs_bourbaki.rank
    return _subdiagram_casimir_degrees(spec.rs_bourbaki.algebra, (True,) * rk)


def _stabilizer_poincare_coeffs(
    algebra: str, dynkin_b: tuple[int, ...], max_t_deg: int
) -> list[int]:
    """Compute truncated stabilizer Poincare polynomial `W_n(t)`.

    Evaluates `W_n(t) = prod_{i=1}^k (1 + t + ... + t^{d_i(W_n) - 1})` up to
    `t`-degree `max_t_deg` from the Dynkin subdiagram `{j : dynkin_b[j] == 0}`.

    Args:
        algebra (str): Canonical Bourbaki Cartan identifier.
        dynkin_b (tuple[int, ...]): Dominant Bourbaki Dynkin labels.
        max_t_deg (int): Maximum `t`-degree to retain.

    Returns:
        list[int]: Coefficients `[c_0, ..., c_{max_t_deg}]` with `c_0 == 1`.
    """
    coeffs = [1] + [0] * max_t_deg
    if not dynkin_b or max_t_deg <= 0:
        return coeffs
    mask = tuple(x == 0 for x in dynkin_b)
    degs = _subdiagram_casimir_degrees(algebra, mask)
    for d in degs:
        if d <= 1:
            continue
        nxt = [0] * (max_t_deg + 1)
        for i_t, c_val in enumerate(coeffs):
            if c_val == 0:
                continue
            hi = min(d, max_t_deg + 1 - i_t)
            for j_t in range(hi):
                nxt[i_t + j_t] += c_val
        coeffs = nxt
    return coeffs


def _resolve_sigma_levi_mask(
    spec: _AlgebraSpec,
    sigma: Any,
    dynkin_b: tuple[int, ...],
    d_orth_sign: int = 1,
) -> tuple[bool, ...]:
    """Resolve `sigma` into a Bourbaki simple-root mask for Levi `L(sigma)`.

    Args:
        spec (_AlgebraSpec): Canonical algebra specification.
        sigma (Any): `None`, Bala--Carter label, `NilpotentOrbit`, or integer
            partition defining the Levi subgroup `L(sigma)` in `Q_hat`.
        dynkin_b (tuple[int, ...]): Bourbaki Dynkin weight `[n]`.
        d_orth_sign (int, optional): Sign of orthogonal `n_r` on `D_r`.
            Defaults to `1`.

    Returns:
        tuple[bool, ...]: Boolean mask of active simple roots of `L(sigma)`.

    Raises:
        TypeError: If `sigma` has an invalid type or non-integer entries.
        ValueError: If `sigma` is incompatible with `spec` or `dynkin_b` is
            not `W_{L(sigma)}`-invariant.
    """
    r = len(dynkin_b)
    if sigma is None:
        return (False,) * r
    if isinstance(sigma, str) and sigma.strip() == "0":
        return (False,) * r
    if isinstance(sigma, NilpotentOrbit) and sigma.label == "0":
        return (False,) * r

    if isinstance(sigma, (str, NilpotentOrbit)):
        if isinstance(sigma, NilpotentOrbit):
            orb_s = sigma
        else:
            alg_for_orb = (
                f"B{spec.classical_rank}"
                if spec.classical_family == "B"
                else f"C{spec.classical_rank}"
                if spec.classical_family == "C"
                else spec.rs_bourbaki.algebra
            )
            orb_s = get_nilpotent_orbit(alg_for_orb, sigma)
        if orb_s.label == "0":
            return (False,) * r
        if orb_s.partition is not None:
            return _resolve_sigma_levi_mask(
                spec, orb_s.partition, dynkin_b, d_orth_sign
            )
        dual_orb = orb_s.spaltenstein_dual()
        if not dual_orb.is_even:
            raise ValueError(
                f"Dual orbit {dual_orb.label!r} of sigma={orb_s.label!r} in "
                f"{spec.rs_bourbaki.algebra} is not Richardson-even."
            )
        mask_exc = tuple(x == 0 for x in dual_orb.weighted_dynkin)
    elif isinstance(sigma, Sequence) and not isinstance(sigma, (str, bytes)):
        if not sigma:
            raise ValueError("sigma partition cannot be empty.")
        raw_parts: list[int] = []
        for item in sigma:
            if isinstance(item, bool) or not isinstance(item, numbers.Integral):
                raise TypeError(
                    f"sigma entries must be positive integers, got {item!r}."
                )
            iv = int(item)
            if iv <= 0:
                raise ValueError(f"sigma parts must be >= 1, got {iv}.")
            raw_parts.append(iv)
        parts = sorted(raw_parts, reverse=True)
        tot = sum(parts)
        fam = spec.classical_family
        if fam is None:
            raise ValueError(
                f"Partition sigma is only valid on classical algebras; pass a "
                f"Bala--Carter label for {spec.rs_bourbaki.algebra!r}."
            )
        if fam in ("U", "A"):
            n_a = spec.u_rank if spec.kind == "U" else spec.classical_rank + 1
            if tot != n_a:
                raise ValueError(f"sigma partition sum {tot} must equal {n_a}.")
            if all(p == 1 for p in parts) or r == 0:
                return (False,) * r
            cuts: set[int] = set()
            acc = 0
            for p in parts[:-1]:
                acc += p
                cuts.add(acc - 1)
            mask_exc = tuple(i not in cuts for i in range(r))
        else:
            rk = spec.classical_rank
            valid_tots = (2 * rk,) if fam == "D" else (2 * rk, 2 * rk + 1)
            if tot not in valid_tots:
                raise ValueError(
                    f"sigma partition sum {tot} incompatible with {fam}{rk} "
                    f"(expected {valid_tots})."
                )
            if all(p == 1 for p in parts):
                return (False,) * r
            counts = collections.Counter(parts)
            l_blocks: list[int] = []
            for k_sz in sorted(counts, reverse=True):
                l_blocks.extend([k_sz] * (counts[k_sz] // 2))
            sum_l = sum(l_blocks)
            q = rk - sum_l
            m_list = [False] * rk
            acc = 0
            for blk in l_blocks:
                for j in range(acc, acc + blk - 1):
                    m_list[j] = True
                acc += blk
            if fam in ("B", "C"):
                for j in range(rk - q, rk):
                    m_list[j] = True
            else:
                if q >= 2:
                    for j in range(rk - q, rk):
                        m_list[j] = True
                elif (
                    q == 0
                    and l_blocks
                    and l_blocks[-1] >= 2
                    and d_orth_sign < 0
                    and dynkin_b[rk - 1] == 0
                ):
                    m_list[rk - 2] = False
                    m_list[rk - 1] = True
            mask_exc = tuple(m_list)
    else:
        raise TypeError(
            "sigma must be None, str, Sequence[int], or NilpotentOrbit, "
            f"got {type(sigma).__name__}."
        )

    bad_nodes = [
        j for j, act in enumerate(mask_exc) if act and dynkin_b[j] != 0
    ]
    if bad_nodes:
        raise ValueError(
            f"Weight {list(dynkin_b)} is not W_{{L(sigma)}}-invariant "
            f"(non-zero Dynkin labels at Levi indices {bad_nodes})."
        )
    return mask_exc


@functools.lru_cache(maxsize=128)
def _expand_kostant_f_poly(
    algebra: str,
    sigma_mask: tuple[bool, ...],
    max_t_deg: int,
    max_weyl_terms: int,
) -> tuple[dict[tuple[int, ...], tuple[tuple[int, int], ...]], int]:
    """Pre-expand `F_{sigma, G}(x; t)` in Bourbaki Dynkin coordinates.

    Expands `prod_{alpha in Delta_sigma} (1 - x^{-alpha})(1 - t x^{alpha}) *
    prod_{gamma in Delta_+(G)} (1 - t x^{-gamma})` as `sum_beta c_beta(t)
    x^{-beta}` truncated to `t`-degree `<= max_t_deg`.

    Args:
        algebra (str): Canonical Bourbaki Cartan identifier.
        sigma_mask (tuple[bool, ...]): Active simple-root mask of `L(sigma)`.
        max_t_deg (int): Maximum `t`-degree (`tau^2` units) to retain.
        max_weyl_terms (int): Maximum allowed `(beta)` dictionary entries.

    Returns:
        tuple[dict[tuple[int, ...], tuple[tuple[int, int], ...]], int]: Pair
        `(f_terms, weyl_levi_order)` where `f_terms[beta]` is a tuple of
        `(t_deg, coeff)` pairs and `weyl_levi_order = |W_{L(sigma)}|`.

    Raises:
        ValueError: If the expanded dictionary exceeds `max_weyl_terms`.
    """
    rs = RootSpace(algebra, slansky=False)
    r = rs.rank
    if r == 0 or max_t_deg < 0:
        return {}, 1
    pos_s = rs.get_positive_roots_simple()
    pos_d = rs.get_positive_roots_dynkin()

    delta_sigma: list[tuple[int, ...]] = []
    if any(sigma_mask):
        for rs_v, rd_v in zip(pos_s, pos_d, strict=True):
            if all(
                rs_v[i] == 0
                for i, active in enumerate(sigma_mask)
                if not active
            ):
                delta_sigma.append(rd_v)
    levi_degs = _subdiagram_casimir_degrees(algebra, sigma_mask)
    w_levi = math.prod(levi_degs) if levi_degs else 1

    poly: dict[tuple[int, ...], dict[int, int]] = {(0,) * r: {0: 1}}
    for alpha in delta_sigma:
        nxt: dict[tuple[int, ...], dict[int, int]] = {}
        for beta, tmap in poly.items():
            c0 = nxt.setdefault(beta, {})
            for td, cv in tmap.items():
                c0[td] = c0.get(td, 0) + cv
                if td + 1 <= max_t_deg:
                    c0[td + 1] = c0.get(td + 1, 0) + cv
            bp = tuple(beta[i] + alpha[i] for i in range(r))
            cp = nxt.setdefault(bp, {})
            for td, cv in tmap.items():
                cp[td] = cp.get(td, 0) - cv
            bm = tuple(beta[i] - alpha[i] for i in range(r))
            cm = nxt.setdefault(bm, {})
            for td, cv in tmap.items():
                if td + 1 <= max_t_deg:
                    cm[td + 1] = cm.get(td + 1, 0) - cv
        poly = {
            b: {td: c for td, c in tm.items() if c != 0}
            for b, tm in nxt.items()
        }
        poly = {b: tm for b, tm in poly.items() if tm}
        if len(poly) > max_weyl_terms:
            raise ValueError(
                f"Kostant--Weyl expansion on {algebra} exceeded "
                f"max_weyl_terms={max_weyl_terms} ({len(poly)} terms)."
            )

    for gamma in pos_d:
        nxt_g: dict[tuple[int, ...], dict[int, int]] = {}
        for beta, tmap in poly.items():
            c0 = nxt_g.setdefault(beta, {})
            for td, cv in tmap.items():
                c0[td] = c0.get(td, 0) + cv
            bp = tuple(beta[i] + gamma[i] for i in range(r))
            cp = nxt_g.setdefault(bp, {})
            for td, cv in tmap.items():
                if td + 1 <= max_t_deg:
                    cp[td + 1] = cp.get(td + 1, 0) - cv
        poly = {
            b: {td: c for td, c in tm.items() if c != 0}
            for b, tm in nxt_g.items()
        }
        poly = {b: tm for b, tm in poly.items() if tm}
        if len(poly) > max_weyl_terms:
            raise ValueError(
                f"Kostant--Weyl expansion on {algebra} exceeded "
                f"max_weyl_terms={max_weyl_terms} ({len(poly)} terms)."
            )

    frozen = {b: tuple(sorted(tm.items())) for b, tm in poly.items()}
    return frozen, w_levi


def _straighten_bourbaki(
    v_list: list[int], cartan: np.ndarray
) -> tuple[tuple[int, ...] | None, int]:
    """Straighten `v = [n] - beta + 1` to the strictly dominant Weyl chamber.

    Applies simple Weyl reflections `v_j <- v_j - v_i * A_{i, j}` whenever
    `v_i < 0`. Returns `(None, 0)` if `v` lands on a Weyl reflection wall
    (`v_i == 0`).

    Args:
        v_list (list[int]): Shifted Dynkin vector `[n] - beta + 1`.
        cartan (np.ndarray): Bourbaki Cartan matrix `A(G)`.

    Returns:
        tuple[tuple[int, ...] | None, int]: Pair `(mu, sign)` with dominant
        highest weight `mu = w(v) - 1` and `sign = (-1)**ell(w)`, or
        `(None, 0)` on a Weyl wall.
    """
    r = len(v_list)
    steps = 0
    while True:
        neg_i = -1
        for i in range(r):
            val = v_list[i]
            if val == 0:
                return None, 0
            if val < 0 and neg_i == -1:
                neg_i = i
        if neg_i == -1:
            return tuple(x - 1 for x in v_list), (-1 if (steps & 1) else 1)
        vi = v_list[neg_i]
        row = cartan[neg_i]
        for j in range(r):
            v_list[j] -= vi * int(row[j])
        steps += 1


@functools.lru_cache(maxsize=4096)
def _irrep_bourbaki_weights(
    algebra: str, hw_b: tuple[int, ...]
) -> tuple[tuple[tuple[int, ...], int], ...]:
    """Return memoized `(weight_dynkin, multiplicity)` pairs in Bourbaki basis.

    Args:
        algebra (str): Canonical Bourbaki Cartan identifier (including `"D2"`).
        hw_b (tuple[int, ...]): Dominant Bourbaki highest weight.

    Returns:
        tuple[tuple[tuple[int, ...], int], ...]: All weights and Freudenthal
        multiplicities of the irreducible representation.
    """
    if not hw_b or all(x == 0 for x in hw_b):
        return ((hw_b, 1),)
    rs = RootSpace(algebra, slansky=False)
    rep = Representation(rs, hw_b, slansky=False)
    return tuple(rep.weights.items())


@functools.lru_cache(maxsize=4096)
def _irrep_bourbaki_dim(algebra: str, hw_b: tuple[int, ...]) -> int:
    """Return memoized Weyl dimension of `hw_b` in Bourbaki numbering.

    Args:
        algebra (str): Canonical Bourbaki Cartan identifier (including `"D2"`).
        hw_b (tuple[int, ...]): Dominant Bourbaki highest weight.

    Returns:
        int: Dimension of the irreducible representation.
    """
    if not hw_b or all(x == 0 for x in hw_b):
        return 1
    if algebra == "D2":
        return (hw_b[0] + 1) * (hw_b[1] + 1)
    rs = RootSpace(algebra, slansky=False)
    return int(weyl_dimension(rs, hw_b, slansky=False))


def _dynkin_weight_to_orth_exponents(
    family: str, rank: int, wt_b: tuple[int, ...]
) -> tuple[Fraction, ...]:
    """Convert a Bourbaki Dynkin weight to orthogonal `e_i` Cartan exponents.

    For `A_r`, returns the `r` exponents on `(x_1, ..., x_r)` after enforcing
    `x_{r+1} = (x_1 ... x_r)**(-1)` (`e^{omega_k} = x_1 ... x_k`, all integer
    exponents). For `B_r`, `C_r`, and `D_r`, returns exact integer or
    half-integer `Fraction` exponents on `(x_1, ..., x_r)`.

    Args:
        family (str): Classical family (`"A"`, `"B"`, `"C"`, or `"D"`).
        rank (int): Classical Cartan rank `r`.
        wt_b (tuple[int, ...]): Bourbaki Dynkin weight labels of length `r`.

    Returns:
        tuple[Fraction, ...]: Orthogonal Cartan exponents `(q_1, ..., q_r)`.
    """
    if family in ("A", "C"):
        acc = 0
        rev_exps: list[Fraction] = []
        for idx in range(rank - 1, -1, -1):
            acc += wt_b[idx]
            rev_exps.append(Fraction(acc, 1))
        rev_exps.reverse()
        return tuple(rev_exps)
    if family == "B":
        half_last = Fraction(wt_b[rank - 1], 2)
        acc = 0
        rev_b: list[Fraction] = [half_last]
        for idx in range(rank - 2, -1, -1):
            acc += wt_b[idx]
            rev_b.append(Fraction(acc, 1) + half_last)
        rev_b.reverse()
        return tuple(rev_b)
    # Family D_r (r >= 2)
    s_plus = Fraction(wt_b[rank - 2] + wt_b[rank - 1], 2)
    s_minus = Fraction(wt_b[rank - 1] - wt_b[rank - 2], 2)
    out_d: list[Fraction] = [Fraction(0, 1)] * rank
    out_d[rank - 1] = s_minus
    out_d[rank - 2] = s_plus
    acc = 0
    for idx in range(rank - 3, -1, -1):
        acc += wt_b[idx]
        out_d[idx] = Fraction(acc, 1) + s_plus
    return tuple(out_d)


def _bourbaki_dynkin_to_full_orth_weight(
    spec: _AlgebraSpec, dyn_b: tuple[int, ...], u_shift: int = 0
) -> tuple[Fraction, ...]:
    """Convert Bourbaki Dynkin labels `(dyn_b, u_shift)` to orthogonal weights.

    For `U(N)`, returns `(m_1, ..., m_N)` with `m_N = u_shift`. For `SU(N)`
    (`family == "A"`), returns the traceless `N`-tuple `(m_1, ..., m_N)` with
    `sum(m_i) == 0`. For `B_r`, `C_r`, and `D_r`, delegates to
    `_dynkin_weight_to_orth_exponents`.

    Args:
        spec (_AlgebraSpec): Resolved classical algebra specification.
        dyn_b (tuple[int, ...]): Bourbaki Dynkin weight labels.
        u_shift (int, optional): `U(N)` shift `m_N`. Defaults to `0`.

    Returns:
        tuple[Fraction, ...]: Full orthogonal coweight tuple.
    """
    fam = spec.classical_family
    rk = spec.classical_rank
    if fam == "U":
        if rk == 1:
            return (Fraction(int(u_shift), 1),)
        q_u = _dynkin_weight_to_orth_exponents("A", rk - 1, dyn_b)
        sh_f = Fraction(int(u_shift), 1)
        return tuple(q_i + sh_f for q_i in (*q_u, Fraction(0, 1)))
    if fam == "A":
        n_a = rk + 1
        q_a = _dynkin_weight_to_orth_exponents("A", rk, dyn_b)
        mean_q = sum(q_a, Fraction(0, 1)) / n_a
        return tuple(q_i - mean_q for q_i in (*q_a, Fraction(0, 1)))
    assert fam is not None
    return _dynkin_weight_to_orth_exponents(fam, rk, dyn_b)


def _max_kostant_t_deg(
    algebra: str,
    sigma_mask: tuple[bool, ...],
    omega_rho: Sequence[int],
    min_tau_base: int,
    cap_2x: int,
) -> int:
    """Compute tight upper `t`-degree bound for `F_{sigma, G}` truncation.

    Accounts for zero or negative `2 - gamma(h_rho)` root shifts when
    `omega_rho` is non-zero and `t^0` / `t^1` Levi shifts when `sigma_mask` is
    non-empty, reducing to `(cap_2x - min_tau_base) // 2` when `omega_rho == 0`
    and `sigma_mask` is all `False`.

    Args:
        algebra (str): Canonical Bourbaki Cartan identifier.
        sigma_mask (tuple[bool, ...]): Active simple-root mask of `L(sigma)`.
        omega_rho (Sequence[int]): Fundamental-coweight JM vector `A^{-1} d`.
        min_tau_base (int): Base `tau` floor `base_tau - <dyn_star, omega_rho>`.
        cap_2x (int): Target `2 * Delta` (`tau`) truncation degree.

    Returns:
        int: Maximum `td` whose minimum `tau` degree is `<= cap_2x`, or `-1`
        if no term can land at `<= cap_2x`.
    """
    has_sigma = any(sigma_mask)
    if not has_sigma:
        if min_tau_base > cap_2x:
            return -1
        return (cap_2x - min_tau_base) // 2

    rs = RootSpace(algebra, slansky=False)
    r = rs.rank
    pos_s = rs.get_positive_roots_simple()
    pos_d = rs.get_positive_roots_dynkin()
    conj_perm = [
        tuple(
            Representation(
                rs,
                tuple(1 if j == i else 0 for j in range(r)),
                slansky=False,
            ).conjugate_weight
        ).index(1)
        for i in range(r)
    ]
    omega_star = [int(omega_rho[conj_perm[i]]) for i in range(r)]

    s_levi = 0
    n_sig = 0
    for rs_v, rd_v in zip(pos_s, pos_d, strict=True):
        if all(rs_v[i] == 0 for i, act in enumerate(sigma_mask) if not act):
            n_sig += 1
            g_val = sum(rd_v[i] * int(omega_rho[i]) for i in range(r))
            g_star = sum(rd_v[i] * omega_star[i] for i in range(r))
            s_levi += max(g_val, g_star)

    eff_floor = min_tau_base - s_levi
    if eff_floor > cap_2x:
        return -1
    return (cap_2x - eff_floor) // 2 + 2 * n_sig


def _psi_horizontal_strip(
    lam: tuple[int, ...], mu: tuple[int, ...], max_t_deg: int
) -> dict[int, int]:
    """Compute Macdonald horizontal-strip factor `psi_{lam / mu}(t)`.

    Evaluates `prod_{i : lam'_i == mu'_i, lam'_{i+1} > mu'_{i+1}}
    (1 - t^{m_i(mu)})` in `O(len(mu))` by scanning only distinct positive part
    sizes present in `mu`.

    Args:
        lam (tuple[int, ...]): Outer non-increasing partition.
        mu (tuple[int, ...]): Inner interlacing non-increasing partition.
        max_t_deg (int): Maximum `t`-degree to retain.

    Returns:
        dict[int, int]: Sparse polynomial `{t_deg: coeff}`.
    """
    poly: dict[int, int] = {0: 1}
    for part_i in sorted({x for x in mu if x > 0}):
        lp_i = sum(1 for x in lam if x >= part_i)
        mp_i = sum(1 for x in mu if x >= part_i)
        if lp_i == mp_i:
            lp_next = sum(1 for x in lam if x > part_i)
            mp_next = sum(1 for x in mu if x > part_i)
            if lp_next > mp_next:
                m_i = mp_i - mp_next
                if m_i <= max_t_deg:
                    nxt = dict(poly)
                    for td, c_val in poly.items():
                        if td + m_i <= max_t_deg:
                            nxt[td + m_i] = nxt.get(td + m_i, 0) - c_val
                    poly = {k: v for k, v in nxt.items() if v != 0}
    return poly


def _macdonald_gt_monomials(
    lam: tuple[int, ...],
    var_monomials: tuple[tuple[int, tuple[int, ...]], ...],
    max_tau_deg: int,
) -> dict[int, dict[tuple[int, ...], int]]:
    """Evaluate `P_lam(a_1, ..., a_N; tau^2)` on pure monomial inputs `a_k`.

    Uses Macdonald's Gelfand--Tsetlin horizontal-strip dynamic programming
    where each `a_k = tau**(p_k) * prod_j y_j**(q_{k, j})` is given by
    `(p_k, q_k)`.

    Args:
        lam (tuple[int, ...]): Non-increasing integer partition of length `N`.
        var_monomials (tuple[tuple[int, tuple[int, ...]], ...]): Sequence of
            `N` pairs `(tau_power, y_exponents)`.
        max_tau_deg (int): Maximum final `tau`-degree to retain.

    Returns:
        dict[int, dict[tuple[int, ...], int]]: Sparse series mapping `tau_deg`
        to `{y_exp_tuple: int_coeff}`.
    """
    n_vars = len(var_monomials)
    num_y = len(var_monomials[0][1]) if n_vars > 0 else 0
    zero_y = (0,) * num_y
    if n_vars == 0:
        return {0: {(): 1}} if max_tau_deg >= 0 else {}
    total_boxes = sum(lam)
    min_p = min(0, min(p for p, _ in var_monomials))
    memo: dict[
        tuple[tuple[int, ...], int], dict[int, dict[tuple[int, ...], int]]
    ] = {}

    def dp(
        cur_lam: tuple[int, ...], k: int
    ) -> dict[int, dict[tuple[int, ...], int]]:
        """Evaluate sub-partition `cur_lam` on the first `k` variables.

        Args:
            cur_lam (tuple[int, ...]): Sub-partition of length `k`.
            k (int): Active variable count `1 <= k <= N`.

        Returns:
            dict[int, dict[tuple[int, ...], int]]: Graded monomial dictionary.
        """
        key = (cur_lam, k)
        if key in memo:
            return memo[key]
        cur_sum = sum(cur_lam)
        rem_floor = (total_boxes - cur_sum) * min_p
        max_t_hl = max(0, (max_tau_deg - total_boxes * min_p) // 2)
        if k == 1:
            p0, q0 = var_monomials[0]
            b0 = cur_lam[0]
            t_deg = b0 * p0
            if t_deg + rem_floor > max_tau_deg:
                res1: dict[int, dict[tuple[int, ...], int]] = {}
            else:
                yq = tuple(b0 * x for x in q0) if num_y > 0 else zero_y
                res1 = {t_deg: {yq: 1}}
            memo[key] = res1
            return res1

        pk, qk = var_monomials[k - 1]
        out: dict[int, dict[tuple[int, ...], int]] = {}

        def gen_interlacing(idx: int, prefix: list[int]) -> None:
            """Enumerate horizontal-strip sub-partitions `mu <= cur_lam`.

            Args:
                idx (int): Current coordinate `0 <= idx < k - 1`.
                prefix (list[int]): Partial tuple `[mu_0, ..., mu_{idx-1}]`.
            """
            if idx == k - 1:
                mu_t = tuple(prefix)
                psi_p = _psi_horizontal_strip(cur_lam, mu_t, max_t_hl)
                sub_p = dp(mu_t, k - 1)
                if not sub_p:
                    return
                boxes_k = cur_sum - sum(mu_t)
                shift_tau = boxes_k * pk
                shift_y = (
                    tuple(boxes_k * x for x in qk) if num_y > 0 else zero_y
                )
                for td_psi, c_psi in psi_p.items():
                    base_tau = shift_tau + 2 * td_psi
                    for sub_tau, ymap in sub_p.items():
                        new_tau = base_tau + sub_tau
                        if new_tau + rem_floor > max_tau_deg:
                            continue
                        dest = out.setdefault(new_tau, {})
                        for y_exp, c_sub in ymap.items():
                            ny = (
                                tuple(
                                    y_exp[j] + shift_y[j] for j in range(num_y)
                                )
                                if num_y > 0
                                else zero_y
                            )
                            dest[ny] = dest.get(ny, 0) + c_psi * c_sub
                return
            for val in range(cur_lam[idx + 1], cur_lam[idx] + 1):
                prefix.append(val)
                gen_interlacing(idx + 1, prefix)
                prefix.pop()

        gen_interlacing(0, [])
        cleaned = {
            t_d: {yk: cv for yk, cv in ym.items() if cv != 0}
            for t_d, ym in out.items()
        }
        cleaned = {t_d: ym for t_d, ym in cleaned.items() if ym}
        memo[key] = cleaned
        return cleaned

    raw = dp(lam, n_vars)
    return {t_d: ym for t_d, ym in raw.items() if t_d <= max_tau_deg}


def _macdonald_gt_symbolic(
    lam: tuple[int, ...],
    var_exprs: Sequence[sp.Expr],
    max_t_deg: int,
) -> dict[int, sp.Expr]:
    """Evaluate `P_lam(a_1, ..., a_N; t)` for general symbolic expressions.

    Args:
        lam (tuple[int, ...]): Non-increasing integer partition of length `N`.
        var_exprs (Sequence[sp.Expr]): Symbolic variables `(a_1, ..., a_N)`.
        max_t_deg (int): Maximum `t`-degree to retain.

    Returns:
        dict[int, sp.Expr]: Mapping `{t_deg: coeff_expr}`.
    """
    n_vars = len(var_exprs)
    if n_vars == 0:
        return {0: sp.Integer(1)}
    memo: dict[tuple[tuple[int, ...], int], dict[int, sp.Expr]] = {}

    def dp(cur_lam: tuple[int, ...], k: int) -> dict[int, sp.Expr]:
        """Evaluate `cur_lam` on `var_exprs[:k]`.

        Args:
            cur_lam (tuple[int, ...]): Sub-partition of length `k`.
            k (int): Number of active variables.

        Returns:
            dict[int, sp.Expr]: Symbolic polynomial per `t`-degree.
        """
        key = (cur_lam, k)
        if key in memo:
            return memo[key]
        if k == 1:
            res1 = {0: sp.expand(var_exprs[0] ** cur_lam[0])}
            memo[key] = res1
            return res1
        out: dict[int, sp.Expr] = {}
        cur_sum = sum(cur_lam)
        ak = var_exprs[k - 1]

        def gen_mu(idx: int, prefix: list[int]) -> None:
            """Enumerate interlacing sub-partitions `mu` of length `k - 1`.

            Args:
                idx (int): Coordinate index.
                prefix (list[int]): Partial sub-partition prefix.
            """
            if idx == k - 1:
                mu_t = tuple(prefix)
                psi_p = _psi_horizontal_strip(cur_lam, mu_t, max_t_deg)
                sub_p = dp(mu_t, k - 1)
                ak_pow = ak ** (cur_sum - sum(mu_t))
                for td1, c1 in psi_p.items():
                    for td2, ex2 in sub_p.items():
                        if td1 + td2 <= max_t_deg:
                            tot_td = td1 + td2
                            out[tot_td] = (
                                out.get(tot_td, sp.Integer(0))
                                + c1 * ak_pow * ex2
                            )
                return
            for val in range(cur_lam[idx + 1], cur_lam[idx] + 1):
                prefix.append(val)
                gen_mu(idx + 1, prefix)
                prefix.pop()

        gen_mu(0, [])
        cleaned = {
            td: ex
            for td, ex in ((k_t, sp.expand(v)) for k_t, v in out.items())
            if ex != 0
        }
        memo[key] = cleaned
        return cleaned

    return dp(lam, n_vars)


def _snf_kernel_rows(mat_int: np.ndarray) -> np.ndarray:
    """Compute a primitive Z-saturated integer row basis of `ker_Z(mat_int)`.

    Uses unimodular Smith normal form `D = U * M * V` so the trailing
    zero-column vectors of `V` span `{v in Z^r : M v = 0}`.

    Args:
        mat_int (np.ndarray): Integer matrix of shape `(k, r)`.

    Returns:
        np.ndarray: Integer matrix `P` of shape `(nullity, r)`.
    """
    k, r = mat_int.shape
    if k == 0:
        return np.eye(r, dtype=int)
    d_mat, _, v_mat = smith_normal_decomp(sp.Matrix(mat_int.tolist()))
    nz = sum(1 for i in range(min(k, r)) if d_mat[i, i] != 0)
    if nz >= r:
        return np.zeros((0, r), dtype=int)
    return np.array(v_mat[:, nz:].T.tolist(), dtype=int)


def _centralizer_rank(centralizer: str) -> int:
    """Return the Cartan rank `r_f` of an orbit's reductive centralizer.

    Args:
        centralizer (str): Centralizer specification from `NilpotentOrbit`
            (e.g. `"-"`, `"A2+A1"`, `"A1+U1"`).

    Returns:
        int: Non-negative integer Cartan rank `r_f`.
    """
    s = centralizer.strip()
    if not s or s in ("-", "0", "A0"):
        return 0
    return RootSpace(s.replace("+", " + ")).rank


def _search_bala_carter_p(
    rs: RootSpace,
    weighted_dynkin: tuple[int, ...],
    r_f: int,
    allow_g0: bool,
) -> np.ndarray | None:
    """Backtrack for a Bala--Carter minimal Levi base `B` and kernel `P`.

    Args:
        rs (RootSpace): Bourbaki `RootSpace` of `G`.
        weighted_dynkin (tuple[int, ...]): Bourbaki weighted Dynkin diagram.
        r_f (int): Target centralizer rank.
        allow_g0 (bool): Whether grade-0 roots are included in candidates.

    Returns:
        np.ndarray | None: Validated `(r_f, r)` integer projection `P`, or
        `None` if no valid base exists in the restricted candidate pool.
    """
    r = rs.rank
    r_levi = r - r_f
    cartan = rs.cartan_matrix
    sym_mat = cartan @ np.diag(rs.D_int)
    d_vec = np.array(weighted_dynkin, dtype=int)
    pos_simple = rs.get_positive_roots_simple()
    all_roots = set(pos_simple) | {tuple(-x for x in rt) for rt in pos_simple}

    allowed = (2, 0) if allow_g0 else (2,)
    cands = [
        (0 if int(np.dot(rt, d_vec)) == 2 else 1, sum(rt), rt)
        for rt in pos_simple
        if int(np.dot(rt, d_vec)) in allowed
    ]
    cands.sort()
    if len(cands) < r_levi:
        return None

    cand_vecs = [np.array(c[2], dtype=int) for c in cands]
    cand_grades = [2 if c[0] == 0 else 0 for c in cands]
    m = len(cand_vecs)
    norm2 = [int(v @ sym_mat @ v) for v in cand_vecs]
    sub_cartan = np.zeros((m, m), dtype=int)
    compat: list[set[int]] = [set() for _ in range(m)]
    for a in range(m):
        va = cand_vecs[a]
        sub_cartan[a, a] = 2
        for b in range(a + 1, m):
            vb = cand_vecs[b]
            ip = 2 * int(va @ sym_mat @ vb)
            if (
                ip <= 0
                and ip % norm2[b] == 0
                and ip % norm2[a] == 0
                and tuple((va - vb).tolist()) not in all_roots
            ):
                sub_cartan[a, b] = ip // norm2[b]
                sub_cartan[b, a] = ip // norm2[a]
                compat[a].add(b)
                compat[b].add(a)

    alpha_pair = np.zeros((r, m), dtype=int)
    for a in range(m):
        sc = sym_mat @ cand_vecs[a]
        for i in range(r):
            alpha_pair[i, a] = (2 * int(sc[i])) // norm2[a]

    chosen: list[int] = []

    def verify_base(idxs: list[int]) -> np.ndarray | None:
        """Check `sl(2)` reconstruction and `chi_{R_n}(y^P)` non-negativity.

        Args:
            idxs (list[int]): Candidate root indices of size `r - r_f`.

        Returns:
            np.ndarray | None: Primitive projection `P` if valid, else `None`.
        """
        ab_mat = sub_cartan[np.ix_(idxs, idxs)]
        gb_vec = np.array([cand_grades[i] for i in idxs], dtype=float)
        try:
            u_vec = np.linalg.solve(ab_mat, gb_vec)
        except np.linalg.LinAlgError:
            return None
        if np.any(u_vec <= 1e-9):
            return None
        if not np.allclose(alpha_pair[:, idxs] @ u_vec, d_vec, atol=1e-7):
            return None
        b_dyn = np.array([cand_vecs[i] for i in idxs], dtype=int) @ cartan
        p_mat = _snf_kernel_rows(b_dyn)
        if p_mat.shape != (r_f, r):
            return None

        zero_w = (0,) * r_f
        by_grade: dict[int, dict[tuple[int, ...], int]] = {0: {zero_w: r}}
        for rt in pos_simple:
            rt_v = np.array(rt, dtype=int)
            gr = int(np.dot(rt_v, d_vec))
            yw = tuple((p_mat @ (rt_v @ cartan)).tolist())
            nyw = tuple(-x for x in yw)
            d_pos = by_grade.setdefault(gr, {})
            d_pos[yw] = d_pos.get(yw, 0) + 1
            d_neg = by_grade.setdefault(-gr, {})
            d_neg[nyw] = d_neg.get(nyw, 0) + 1
        max_g = max(by_grade)
        for gr in range(0, max_g + 1):
            gn = by_grade.get(gr, {})
            gn2 = by_grade.get(gr + 2, {})
            for w_key in set(gn) | set(gn2):
                diff_c = gn.get(w_key, 0) - gn2.get(w_key, 0)
                if diff_c < 0:
                    return None
                if gr == 0 and w_key == zero_w and diff_c != r_f:
                    return None
        return p_mat

    def backtrack(avail: list[int]) -> np.ndarray | None:
        """Recursively extend `chosen` with mutually compatible simple roots.

        Args:
            avail (list[int]): Remaining compatible candidate root indices.

        Returns:
            np.ndarray | None: First validated projection matrix `P`.
        """
        need = r_levi - len(chosen)
        if need == 0:
            return verify_base(chosen)
        if len(avail) < need:
            return None
        for pos_i, idx in enumerate(avail):
            if not chosen and cand_grades[idx] != 2:
                continue
            chosen.append(idx)
            nxt = [x for x in avail[pos_i + 1 :] if x in compat[idx]]
            res = backtrack(nxt)
            if res is not None:
                return res
            chosen.pop()
        return None

    return backtrack(list(range(m)))


@functools.lru_cache(maxsize=256)
def _bala_carter_projection(
    algebra: str,
    label: str,
    weighted_dynkin: tuple[int, ...],
    centralizer: str,
) -> np.ndarray:
    """Return the primitive `(r_f, r)` Bala--Carter commutant projection `P`.

    Maps Bourbaki fundamental-weight fugacities via `x_i -> tau**(omega_i(rho))
    * prod_{a=1}^{r_f} y_a**(P_{a, i})` by extracting the minimal Bala--Carter
    Levi root subset `B` of `Phi_+^{[0]} cup Phi_+^{[2]}` and computing the
    saturated integer basis of `ker_Z(B @ A(G))`.

    Args:
        algebra (str): Canonical Bourbaki Cartan identifier.
        label (str): Nilpotent orbit label.
        weighted_dynkin (tuple[int, ...]): Bourbaki weighted Dynkin diagram.
        centralizer (str): Reductive centralizer specification.

    Returns:
        np.ndarray: Integer matrix `P` of shape `(r_f, r)`.

    Raises:
        ValueError: If no valid Bala--Carter Levi base can be constructed.
    """
    rs = RootSpace(algebra, slansky=False)
    r = rs.rank
    r_f = _centralizer_rank(centralizer)
    if r_f == 0:
        return np.zeros((0, r), dtype=int)
    if label == "0" or all(x == 0 for x in weighted_dynkin):
        return np.eye(r, dtype=int)

    p_mat: np.ndarray | None = None
    if "(a" not in label and "(b" not in label and not label.startswith("["):
        p_mat = _search_bala_carter_p(rs, weighted_dynkin, r_f, False)
    if p_mat is None:
        p_mat = _search_bala_carter_p(rs, weighted_dynkin, r_f, True)
    if p_mat is None:
        raise ValueError(
            f"Failed to construct Bala--Carter projection for orbit {label!r} "
            f"of {algebra}."
        )
    return p_mat


def _normalize_spinor_choice(spinor: str | int | None) -> str | None:
    """Validate and normalize a very-even `D_{2m}` spinor branch label.

    Args:
        spinor (str | int | None): `None`, `"I"`, `"II"`, `1`, or `2`.

    Returns:
        str | None: `"I"`, `"II"`, or `None`.

    Raises:
        TypeError: If `spinor` is a boolean or unsupported type.
        ValueError: If `spinor` is not a recognized spinor branch selector.
    """
    if spinor is None:
        return None
    if isinstance(spinor, bool):
        raise TypeError("spinor cannot be bool.")
    if isinstance(spinor, numbers.Integral):
        iv = int(spinor)
        if iv == 1:
            return "I"
        if iv == 2:
            return "II"
        raise ValueError(f"Integer spinor must be 1 or 2, got {iv}.")
    if isinstance(spinor, str):
        su = spinor.strip().upper()
        if su in ("I", "1"):
            return "I"
        if su in ("II", "2"):
            return "II"
        raise ValueError(f"spinor must be 'I' or 'II', got {spinor!r}.")
    raise TypeError(
        f"spinor must be None, str, or int, got {type(spinor).__name__}."
    )


def _classical_orthogonal_a_rho(
    family: str,
    n_dim: int,
    partition: Sequence[int],
    spinor: str | None = None,
) -> tuple[tuple[tuple[int, tuple[int, ...]], ...], int]:
    """Build classical orthogonal fugacity monomials `a_rho(tau, x_rho)`.

    Implements the `arXiv:1403.0585` Section 2.1 and Appendix C decomposition
    of the defining representation of `U(N)`, `SU(N)`, `SO(2r+1)`, `USp(2r)`,
    and `SO(2r)` into `G_rho x SU(2)` with pure integer flavor exponents. On
    very-even `D_{2m}` partitions, `spinor in (None, "II")` keeps all-positive
    `tau` pairings while `spinor == "I"` inverts `a_{2m} -> a_{2m}**(-1)`.

    Args:
        family (str): Classical family (`"U"`, `"A"`, `"B"`, `"C"`, or `"D"`).
        n_dim (int): Defining matrix dimension (`N` for `U`/`A`, `2r+1` for
            `B_r`, `2r` for `C_r`/`D_r`).
        partition (Sequence[int]): Partition `rho` of `n_dim`.
        spinor (str | None, optional): Normalized `"I"` or `"II"` on very-even
            `D_{2m}`. Defaults to `None`.

    Returns:
        tuple[tuple[tuple[int, tuple[int, ...]], ...], int]: Pair
        `(monomials, r_f)` where each entry of `monomials` is
        `(tau_power, y_exponent_tuple)`.
    """
    parts = sorted((int(p) for p in partition), reverse=True)
    if family in ("U", "A"):
        k_p = len(parts)
        r_f = max(0, k_p - 1)
        if r_f == 0:
            kers = np.zeros((0, k_p), dtype=int)
        else:
            kers = _snf_kernel_rows(np.array([parts], dtype=int))
        monos_a: list[tuple[int, tuple[int, ...]]] = []
        for idx, p_len in enumerate(parts):
            y_vec = tuple(int(kers[a, idx]) for a in range(r_f))
            for j in range(1, p_len + 1):
                monos_a.append((p_len + 1 - 2 * j, y_vec))
        return tuple(monos_a), r_f

    counts = collections.Counter(parts)
    r_f = sum(m_l // 2 for m_l in counts.values())
    zero_y = (0,) * r_f
    monos: list[tuple[int, tuple[int, ...]]] = []
    f_idx = 0
    odd_ones = 0
    for l_sz in sorted(counts, reverse=True):
        m_l = counts[l_sz]
        for _ in range(m_l // 2):
            e_pos = tuple(1 if a == f_idx else 0 for a in range(r_f))
            e_neg = tuple(-1 if a == f_idx else 0 for a in range(r_f))
            for j in range(1, (l_sz // 2) + 1):
                t_pow = l_sz + 1 - 2 * j
                monos.append((t_pow, e_pos))
                monos.append((t_pow, e_neg))
            if l_sz % 2 == 1:
                monos.append((0, e_pos))
            f_idx += 1
        if m_l % 2 == 1:
            for j in range(1, (l_sz // 2) + 1):
                monos.append((l_sz + 1 - 2 * j, zero_y))
            if l_sz % 2 == 1:
                odd_ones += 1

    if family == "B":
        odd_ones -= 1
    for _ in range(odd_ones // 2):
        monos.append((0, zero_y))

    if (
        family == "D"
        and (n_dim // 2) % 2 == 0
        and all(p % 2 == 0 for p in parts)
        and spinor == "I"
        and monos
    ):
        p_last, q_last = monos[-1]
        monos[-1] = (-p_last, tuple(-x for x in q_last))
    return tuple(monos), r_f


def _resolve_slodowy_orbit(
    spec: _AlgebraSpec,
    orbit: Any,
    spinor: str | int | None,
) -> tuple[NilpotentOrbit | None, tuple[int, ...] | None, str | None]:
    """Resolve `orbit` and very-even `D_{2m}` `spinor` choice for `spec`.

    Defaults unlabeled very-even `D_{2m}` partitions to `spinor="II"`
    (all-positive `tau` exponents) when `spinor is None`, while preserving
    explicit `"^I"` / `"^II"` labels or `spinor in ("I", 1)`.

    Args:
        spec (_AlgebraSpec): Canonical algebra specification.
        orbit (Any): Partition sequence, Bala--Carter label, or
            `NilpotentOrbit`.
        spinor (str | int | None): Optional spinor branch selector.

    Returns:
        tuple[NilpotentOrbit | None, tuple[int, ...] | None, str | None]:
        Triple `(nilpotent_orbit, partition_or_none, resolved_spinor)`.

    Raises:
        ValueError: If `orbit` or `spinor` is invalid for `spec`.
    """
    norm_sp = _normalize_spinor_choice(spinor)
    if norm_sp is not None and (
        spec.classical_family != "D" or spec.classical_rank % 2 != 0
    ):
        raise ValueError(
            "spinor branch selector is only valid on even-rank D_{2m} algebras."
        )

    if spec.kind == "U":
        if spec.u_rank == 1:
            if orbit in ("0", "[1]") or (
                isinstance(orbit, Sequence)
                and not isinstance(orbit, (str, bytes))
                and list(orbit) == [1]
            ):
                return None, (1,), None
            raise ValueError(
                f"Invalid U(1) nilpotent orbit specification: {orbit!r}."
            )
        orb_u = get_nilpotent_orbit(f"A{spec.u_rank - 1}", orbit)
        part_u = tuple(orb_u.partition) if orb_u.partition is not None else None
        return orb_u, part_u, None

    if spec.classical_family == "B" and spec.classical_rank == 1:
        orb_alg = "B1"
    elif spec.classical_family == "C" and spec.classical_rank == 1:
        orb_alg = "C1"
    else:
        orb_alg = spec.rs_bourbaki.algebra

    eff_sp = norm_sp
    if (
        eff_sp is None
        and spec.classical_family == "D"
        and spec.classical_rank % 2 == 0
    ):
        if isinstance(orbit, NilpotentOrbit):
            eff_sp = orbit.spinor
        elif isinstance(orbit, str):
            s_orb = orbit.strip()
            if (
                not (s_orb.endswith("^I") or s_orb.endswith("^II"))
                and s_orb.startswith("[")
                and s_orb.endswith("]")
            ):
                nums = [int(tok) for tok in re.findall(r"-?\d+", s_orb)]
                if nums and all(x > 0 and x % 2 == 0 for x in nums):
                    eff_sp = "II"
        elif (
            isinstance(orbit, Sequence)
            and not isinstance(orbit, (str, bytes))
            and orbit
            and all(
                not isinstance(x, bool)
                and isinstance(x, numbers.Integral)
                and int(x) > 0
                and int(x) % 2 == 0
                for x in orbit
            )
        ):
            eff_sp = "II"

    orb = get_nilpotent_orbit(orb_alg, orbit, spinor=eff_sp)
    part = tuple(orb.partition) if orb.partition is not None else None
    return orb, part, orb.spinor


def _wrap_2x_series_result(
    tau_exprs: Mapping[int, sp.Expr],
    fug_exprs: Sequence[sp.Expr],
    g_sym: sp.Symbol,
    clean_order: int | float,
    order_2x: int,
    double_charge: bool,
    *,
    branch: str | None = None,
    algebra: str | None = None,
    slansky: bool = False,
) -> SeriesResult:
    """Wrap a `2x`-lattice (`tau = t**(1/2)`) series into a `SeriesResult`.

    Maps internal degree `k` (`tau**k`) to `g_sym**k` when `double_charge` is
    `True` (with `SeriesResult.order = order_2x`) and to
    `g_sym**sp.Rational(k, 2)` when `double_charge` is `False` (with
    `SeriesResult.order = clean_order`).

    Args:
        tau_exprs (Mapping[int, sp.Expr]): Coefficients indexed by `tau`
            degree `0 <= k <= order_2x`.
        fug_exprs (Sequence[sp.Expr]): Fugacity expressions used in evaluation.
        g_sym (sp.Symbol): Grading variable symbol.
        clean_order (int | float): Conformal-dimension order `order`.
        order_2x (int): Doubled integer lattice order `2 * order`.
        double_charge (bool): Doubled exponent flag.
        branch (str | None, optional): Moduli space branch tag. Defaults to
            `None`.
        algebra (str | None, optional): Associated Cartan algebra identifier.
            Defaults to `None`.
        slansky (bool, optional): Slansky numbering metadata. Defaults to
            `False`.

    Returns:
        SeriesResult: Wrapped graded power series.
    """
    total = sp.Integer(0)
    for k_deg in sorted(tau_exprs):
        if k_deg < 0 or k_deg > order_2x:
            continue
        c_expr = tau_exprs[k_deg]
        if c_expr == 0:
            continue
        g_pow = (
            g_sym**k_deg if double_charge else g_sym ** sp.Rational(k_deg, 2)
        )
        total += c_expr * g_pow

    seen_syms: list[sp.Symbol] = []
    seen_set: set[sp.Symbol] = set()
    for f_ex in fug_exprs:
        if isinstance(f_ex, sp.Symbol) and f_ex != g_sym:
            if f_ex not in seen_set:
                seen_set.add(f_ex)
                seen_syms.append(f_ex)
        elif isinstance(f_ex, sp.Basic):
            for sym in sorted(f_ex.free_symbols, key=lambda s: s.name):
                if sym != g_sym and sym not in seen_set:
                    seen_set.add(sym)
                    seen_syms.append(sym)

    res_ord: int | float = int(order_2x) if double_charge else clean_order
    return SeriesResult(
        total,
        grading_var=g_sym,
        fugacities=seen_syms,
        order=res_ord,
        branch=branch,
        double_charge=bool(double_charge),
        algebra=algebra,
        slansky=bool(slansky),
    )


def _eval_irrep_char_expr(
    spec: _AlgebraSpec,
    hw_b: tuple[int, ...],
    basis_norm: str,
    fug_exprs: Sequence[sp.Expr],
    refined: bool,
) -> sp.Expr:
    """Evaluate `chi_{hw_b}^G` in the requested coordinate and fugacity basis.

    Args:
        spec (_AlgebraSpec): Canonical algebra specification.
        hw_b (tuple[int, ...]): Dominant Bourbaki highest weight.
        basis_norm (str): `"orthogonal"` or `"dynkin"`.
        fug_exprs (Sequence[sp.Expr]): Resolved Cartan fugacity expressions.
        refined (bool): Whether Cartan fugacities are active.

    Returns:
        sp.Expr: Expanded character polynomial or integer Weyl dimension.
    """
    alg = spec.rs_bourbaki.algebra
    if not refined:
        return sp.Integer(_irrep_bourbaki_dim(alg, hw_b))

    wts = _irrep_bourbaki_weights(alg, hw_b)
    if basis_norm == "dynkin":
        terms_d: list[sp.Expr] = []
        for wt_b, mult in wts:
            wt_eff = (
                dynkin_bourbaki_to_slansky(alg, wt_b)
                if (spec.slansky and alg != "D2")
                else wt_b
            )
            mono = sp.Integer(mult)
            for idx, exp_val in enumerate(wt_eff):
                if exp_val != 0:
                    mono *= fug_exprs[idx] ** int(exp_val)
            terms_d.append(mono)
        return sp.expand(sp.Add(*terms_d))

    fam = spec.classical_family or "A"
    rk = spec.classical_rank if spec.kind != "U" else spec.u_rank - 1
    has_full_unitary = fam in ("U", "A") and len(fug_exprs) == rk + 1
    terms_o: list[sp.Expr] = []
    for wt_b, mult in wts:
        mono = sp.Integer(mult)
        if has_full_unitary:
            n_u = rk + 1
            p_last = (
                sum((k + 1) * (hw_b[k] - wt_b[k]) for k in range(rk)) // n_u
            )
            q_exps = _dynkin_weight_to_orth_exponents("A", rk, wt_b)
            for idx in range(rk):
                p_i = int(q_exps[idx].numerator) + p_last
                if p_i != 0:
                    mono *= fug_exprs[idx] ** p_i
            if p_last != 0:
                mono *= fug_exprs[rk] ** p_last
        else:
            q_orth = _dynkin_weight_to_orth_exponents(fam, rk, wt_b)
            for idx, f_exp in enumerate(q_orth):
                if f_exp != 0:
                    exp_sym = (
                        int(f_exp.numerator)
                        if f_exp.denominator == 1
                        else sp.Rational(f_exp.numerator, f_exp.denominator)
                    )
                    mono *= fug_exprs[idx] ** exp_sym
        terms_o.append(mono)
    return sp.expand(sp.Add(*terms_o))


def _eval_hl_common(
    algebra: str | RootSpace,
    weight: Sequence[int],
    *,
    sigma: Sequence[int] | str | NilpotentOrbit | None,
    divide_stabilizer: bool,
    order: int | float,
    fugacities: Sequence[Any] | Mapping[int, Any] | None,
    refined: bool,
    basis: str,
    double_charge: bool,
    grading_var: Any,
    slansky: bool | None,
    max_weyl_terms: int,
) -> SeriesResult:
    """Shared pole-free evaluator for `P_n^G` and `Q_hat_{sigma, G}^n`.

    Args:
        algebra (str | RootSpace): Classical or exceptional Lie algebra or
            `U(N)`.
        weight (Sequence[int]): Dominant weight in `basis` coordinates.
        sigma (Sequence[int] | str | NilpotentOrbit | None): Optional Levi
            partition or orbit for `Q_hat`.
        divide_stabilizer (bool): `True` for `P_n^G = Psi_G^n / W_n(t)`,
            `False` for `Q_hat_{sigma, G}^n`.
        order (int | float): Conformal-dimension truncation `Delta <= order`.
        fugacities (Sequence[Any] | Mapping[int, Any] | None): Cartan
            fugacities.
        refined (bool): Keep Cartan fugacities (`True`) or specialize to `1`.
        basis (str): `"orthogonal"` or `"dynkin"`.
        double_charge (bool): Doubled `U(1)_R` exponent convention.
        grading_var (Any): Grading variable symbol or name.
        slansky (bool | None): Slansky Dynkin numbering override.
        max_weyl_terms (int): Complexity cap on Kostant--Weyl numerator terms.

    Returns:
        SeriesResult: Truncated Hall--Littlewood or dual Hall--Littlewood
        series.
    """
    order_2x, clean_order = _validate_hl_order(order)
    max_wt = _validate_max_weyl_terms(max_weyl_terms)
    g_sym = _coerce_grading_symbol(grading_var)
    spec = _resolve_algebra_spec(algebra, slansky)
    dyn_b, u_shift, u_lam, d_sgn = _coerce_weight_to_bourbaki_dynkin(
        spec, weight, basis, context="weight"
    )
    b_norm = basis.strip().lower()
    sigma_mask = _resolve_sigma_levi_mask(spec, sigma, dyn_b, d_sgn)
    max_t_deg = order_2x // 2

    fug_exprs: list[sp.Expr] = []
    if refined:
        if b_norm == "dynkin":
            n_f = spec.u_rank if spec.kind == "U" else spec.rs_bourbaki.rank
            fug_exprs = _resolve_fugacity_list(fugacities, n_f, "z", g_sym)
        elif spec.kind == "U":
            fug_exprs = _resolve_fugacity_list(
                fugacities, spec.u_rank, "x", g_sym
            )
        elif spec.classical_family == "A":
            rk_a = spec.classical_rank
            fug_exprs = _resolve_fugacity_list(
                fugacities, rk_a, "x", g_sym, alt_count=rk_a + 1
            )
        else:
            fug_exprs = _resolve_fugacity_list(
                fugacities, spec.classical_rank, "x", g_sym
            )

    # Unitary U(1) trivial root system
    if spec.kind == "U" and spec.u_rank == 1:
        c0 = (fug_exprs[0] ** u_shift) if refined else sp.Integer(1)
        return _wrap_2x_series_result(
            {0: sp.expand(c0)},
            fug_exprs,
            g_sym,
            clean_order,
            order_2x,
            double_charge,
        )

    # Analytic trivial-weight identity: P_[0]^G = 1, Psi_G^[0] = W_[0](t)
    if all(x == 0 for x in dyn_b) and u_shift == 0 and not any(sigma_mask):
        res_alg0 = (
            spec.rs_bourbaki.algebra
            if (b_norm == "dynkin" and spec.kind == "simple")
            else None
        )
        if divide_stabilizer:
            tau_zero = {0: sp.Integer(1)}
        else:
            wn0 = _stabilizer_poincare_coeffs(
                spec.rs_bourbaki.algebra, dyn_b, max_t_deg
            )
            tau_zero = {
                2 * k_t: sp.Integer(val)
                for k_t, val in enumerate(wn0)
                if val != 0
            }
        return _wrap_2x_series_result(
            tau_zero,
            fug_exprs,
            g_sym,
            clean_order,
            order_2x,
            double_charge,
            algebra=res_alg0,
            slansky=(spec.slansky if res_alg0 is not None else False),
        )

    # Macdonald Gelfand--Tsetlin horizontal-strip DP fast path for U(N) and
    # high-rank SU(N) (N >= 5) when sigma is trivial
    n_unitary = (
        spec.u_rank
        if spec.kind == "U"
        else (spec.classical_rank + 1 if spec.classical_family == "A" else 0)
    )
    if (
        u_lam is not None
        and not any(sigma_mask)
        and (spec.kind == "U" or n_unitary >= 5)
        and b_norm == "orthogonal"
    ):
        if not refined:
            gt_mono = _macdonald_gt_monomials(
                u_lam, ((0, ()),) * n_unitary, order_2x
            )
            p_t = [
                gt_mono.get(2 * k_t, {}).get((), 0)
                for k_t in range(max_t_deg + 1)
            ]
            if not divide_stabilizer:
                wn = _stabilizer_poincare_coeffs(
                    spec.rs_bourbaki.algebra, dyn_b, max_t_deg
                )
                q_t = [0] * (max_t_deg + 1)
                for i_t, pv in enumerate(p_t):
                    if pv != 0:
                        for j_t in range(max_t_deg + 1 - i_t):
                            q_t[i_t + j_t] += pv * wn[j_t]
                p_t = q_t
            tau_map = {
                2 * k_t: sp.Integer(val)
                for k_t, val in enumerate(p_t)
                if val != 0
            }
            return _wrap_2x_series_result(
                tau_map, [], g_sym, clean_order, order_2x, double_charge
            )

        orth_vars = (
            list(fug_exprs)
            if len(fug_exprs) == n_unitary
            else list(fug_exprs) + [sp.Mul(*fug_exprs) ** (-1)]
        )
        p_sym_map = _macdonald_gt_symbolic(u_lam, orth_vars, max_t_deg)
        det_fac = (
            sp.Mul(*orth_vars) ** u_shift
            if (u_shift != 0 and len(fug_exprs) == n_unitary)
            else sp.Integer(1)
        )
        if not divide_stabilizer:
            wn = _stabilizer_poincare_coeffs(
                spec.rs_bourbaki.algebra, dyn_b, max_t_deg
            )
            q_sym: dict[int, sp.Expr] = {}
            for i_t, p_ex in p_sym_map.items():
                for j_t in range(max_t_deg + 1 - i_t):
                    if wn[j_t] != 0:
                        q_sym[i_t + j_t] = (
                            q_sym.get(i_t + j_t, sp.Integer(0)) + wn[j_t] * p_ex
                        )
            p_sym_map = q_sym
        tau_sym = {
            2 * k_t: sp.expand(det_fac * ex)
            for k_t, ex in p_sym_map.items()
            if ex != 0
        }
        return _wrap_2x_series_result(
            tau_sym, fug_exprs, g_sym, clean_order, order_2x, double_charge
        )

    # Universal pole-free Kostant--Weyl character straightening (A_r -- E_8)
    alg_id = spec.rs_bourbaki.algebra
    cartan = spec.rs_bourbaki.cartan_matrix
    r = spec.rs_bourbaki.rank
    f_terms, w_levi = _expand_kostant_f_poly(
        alg_id, sigma_mask, max_t_deg, max_wt
    )
    irrep_by_t: list[dict[tuple[int, ...], int]] = [
        {} for _ in range(max_t_deg + 1)
    ]
    for beta, t_pairs in f_terms.items():
        v_vec = [dyn_b[i] - beta[i] + 1 for i in range(r)]
        mu, sgn = _straighten_bourbaki(v_vec, cartan)
        if mu is None:
            continue
        for td, cf in t_pairs:
            if td <= max_t_deg:
                bucket = irrep_by_t[td]
                bucket[mu] = bucket.get(mu, 0) + sgn * cf

    for td in range(max_t_deg + 1):
        irrep_by_t[td] = {
            mu: c_val // w_levi
            for mu, c_val in irrep_by_t[td].items()
            if c_val != 0
        }

    if divide_stabilizer:
        wn = _stabilizer_poincare_coeffs(alg_id, dyn_b, max_t_deg)
        p_irreps: list[dict[tuple[int, ...], int]] = [
            {} for _ in range(max_t_deg + 1)
        ]
        for k_t in range(max_t_deg + 1):
            cur = dict(irrep_by_t[k_t])
            for j_t in range(1, k_t + 1):
                w_j = wn[j_t]
                if w_j != 0:
                    for mu, prev_c in p_irreps[k_t - j_t].items():
                        cur[mu] = cur.get(mu, 0) - w_j * prev_c
            p_irreps[k_t] = {mu: cv for mu, cv in cur.items() if cv != 0}
        irrep_by_t = p_irreps

    det_u = sp.Integer(1)
    if refined and u_shift != 0:
        if spec.kind == "U" and b_norm == "dynkin":
            det_u = fug_exprs[-1] ** u_shift
        elif len(fug_exprs) == (
            spec.u_rank if spec.kind == "U" else spec.classical_rank + 1
        ):
            det_u = sp.Mul(*fug_exprs) ** u_shift

    char_cache: dict[tuple[int, ...], sp.Expr] = {}
    tau_out: dict[int, sp.Expr] = {}
    char_fugs = (
        fug_exprs[:r]
        if (spec.kind == "U" and b_norm == "dynkin")
        else fug_exprs
    )
    for k_t, bucket in enumerate(irrep_by_t):
        if not bucket:
            continue
        acc_expr = sp.Integer(0)
        for mu, mult in bucket.items():
            if mu not in char_cache:
                char_cache[mu] = _eval_irrep_char_expr(
                    spec, mu, b_norm, char_fugs, refined
                )
            acc_expr += mult * char_cache[mu]
        acc_expr = sp.expand(det_u * acc_expr)
        if acc_expr != 0:
            tau_out[2 * k_t] = acc_expr

    res_alg = alg_id if (b_norm == "dynkin" and spec.kind == "simple") else None
    return _wrap_2x_series_result(
        tau_out,
        fug_exprs,
        g_sym,
        clean_order,
        order_2x,
        double_charge,
        algebra=res_alg,
        slansky=(spec.slansky if res_alg is not None else False),
    )


def hall_littlewood_polynomial(
    algebra: str | RootSpace,
    weight: Sequence[int],
    *,
    order: int | float = 10,
    fugacities: Sequence[Any] | Mapping[int, Any] | None = None,
    refined: bool = True,
    basis: str = "orthogonal",
    double_charge: bool = False,
    grading_var: Any = "t",
    slansky: bool | None = None,
    max_weyl_terms: int = 250_000,
) -> SeriesResult:
    """Compute the normalized Hall--Littlewood polynomial `P_lambda^G(x; t)`.

    Evaluates `P_n^G(x; t) = Psi_G^n(x; t) / W_n(t)` pole-freely across `U(N)`
    and all simple Lie algebras `A_r`--`E_8` via Macdonald Gelfand--Tsetlin
    horizontal-strip dynamic programming on unitary algebras and Kostant--Weyl
    character straightening with analytic stabilizer Poincare division
    `W_n(t) = prod_i (1 - t**(d_i(W_n))) / (1 - t)` on general root systems.

    Under `double_charge=False`, the Hall--Littlewood parameter `t_HL = tau**2`
    maps to `t**1`; under `double_charge=True`, it maps to `t**2`.

    Args:
        algebra (str | RootSpace): Lie algebra or unitary group identifier
            (`"U(N)"`, `"SU(N)"`, `"SO(M)"`, `"USp(2N)"`, or `"A_r"`--`"E8"`),
            or a `RootSpace` instance.
        weight (Sequence[int]): Dominant weight in `"orthogonal"` or `"dynkin"`
            coordinates (including half-integer orthogonal spinor weights on
            `B_r` and `D_r`).
        order (int | float, optional): Conformal-dimension truncation bound
            `Delta <= order`. Defaults to `10`.
        fugacities (Sequence[Any] | Mapping[int, Any] | None, optional):
            Custom Cartan fugacity symbols or expressions. Defaults to `None`.
        refined (bool, optional): If `True`, retains Cartan fugacities; if
            `False`, specializes `x_i -> 1`. Defaults to `True`.
        basis (str, optional): Input weight and output fugacity basis
            (`"orthogonal"` or `"dynkin"`). Defaults to `"orthogonal"`.
        double_charge (bool, optional): If `True`, grades `t_HL` at `t**2`
            instead of `t**1`. Defaults to `False`.
        grading_var (Any, optional): Grading variable name or `sp.Symbol`.
            Defaults to `"t"`.
        slansky (bool | None, optional): Slansky Dynkin numbering override for
            `basis="dynkin"`. Defaults to `None`.
        max_weyl_terms (int, optional): Upper bound on expanded Kostant--Weyl
            numerator terms. Defaults to `250_000`.

    Returns:
        SeriesResult: Normalized Hall--Littlewood polynomial wrapped in a
        `SeriesResult`.
    """
    return _eval_hl_common(
        algebra,
        weight,
        sigma=None,
        divide_stabilizer=True,
        order=order,
        fugacities=fugacities,
        refined=refined,
        basis=basis,
        double_charge=double_charge,
        grading_var=grading_var,
        slansky=slansky,
        max_weyl_terms=max_weyl_terms,
    )


def dual_hall_littlewood_polynomial(
    algebra: str | RootSpace,
    weight: Sequence[int],
    *,
    sigma: Sequence[int] | str | NilpotentOrbit | None = None,
    order: int | float = 10,
    fugacities: Sequence[Any] | Mapping[int, Any] | None = None,
    refined: bool = True,
    basis: str = "orthogonal",
    double_charge: bool = False,
    grading_var: Any = "t",
    slansky: bool | None = None,
    max_weyl_terms: int = 250_000,
) -> SeriesResult:
    """Compute the modified dual Hall--Littlewood polynomial `Q_hat`.

    Evaluates `Q_hat_{sigma, G}^n(x; t)` (which reduces to the unnormalized
    dual Hall--Littlewood polynomial `Psi_G^n(x; t)` when `sigma` is `None` or
    trivial, satisfying `Psi_G^[0](x; t) = prod_i (1 - t**(d_i(G))) / (1 - t)`)
    via pole-free Kostant--Weyl character straightening across `U(N)` and
    `A_r`--`E_8`.

    Args:
        algebra (str | RootSpace): Lie algebra or unitary group identifier, or
            `RootSpace` instance.
        weight (Sequence[int]): Dominant `W_{L(sigma)}`-invariant weight in
            `"orthogonal"` or `"dynkin"` coordinates.
        sigma (Sequence[int] | str | NilpotentOrbit | None, optional):
            Partition, Bala--Carter label, or `NilpotentOrbit` specifying the
            Levi subgroup `L(sigma)`. Defaults to `None` (trivial Levi).
        order (int | float, optional): Conformal-dimension truncation bound
            `Delta <= order`. Defaults to `10`.
        fugacities (Sequence[Any] | Mapping[int, Any] | None, optional):
            Custom Cartan fugacity symbols or expressions. Defaults to `None`.
        refined (bool, optional): If `True`, retains Cartan fugacities; if
            `False`, specializes `x_i -> 1`. Defaults to `True`.
        basis (str, optional): Input weight and output fugacity basis
            (`"orthogonal"` or `"dynkin"`). Defaults to `"orthogonal"`.
        double_charge (bool, optional): If `True`, grades `t_HL` at `t**2`
            instead of `t**1`. Defaults to `False`.
        grading_var (Any, optional): Grading variable name or `sp.Symbol`.
            Defaults to `"t"`.
        slansky (bool | None, optional): Slansky Dynkin numbering override for
            `basis="dynkin"`. Defaults to `None`.
        max_weyl_terms (int, optional): Upper bound on expanded Kostant--Weyl
            numerator terms. Defaults to `250_000`.

    Returns:
        SeriesResult: Modified dual Hall--Littlewood polynomial wrapped in a
        `SeriesResult`.
    """
    return _eval_hl_common(
        algebra,
        weight,
        sigma=sigma,
        divide_stabilizer=False,
        order=order,
        fugacities=fugacities,
        refined=refined,
        basis=basis,
        double_charge=double_charge,
        grading_var=grading_var,
        slansky=slansky,
        max_weyl_terms=max_weyl_terms,
    )


def _polyseries_to_tau_exprs(
    ps: PolySeries, fug_exprs: Sequence[sp.Expr], order_2x: int
) -> dict[int, sp.Expr]:
    """Convert a `2x`-graded `PolySeries` into `{tau_deg: sp.Expr}` map.

    Args:
        ps (PolySeries): Graded polynomial power series in `tau`.
        fug_exprs (Sequence[sp.Expr]): Flavor fugacity expressions `(y_1, ...)`.
        order_2x (int): Maximum `tau`-degree to extract.

    Returns:
        dict[int, sp.Expr]: Non-zero symbolic polynomial per `tau`-degree.
    """
    out: dict[int, sp.Expr] = {}
    hi = min(order_2x, len(ps.coeffs) - 1)
    for k_deg in range(hi + 1):
        c_dict = ps.coeffs[k_deg]
        if not c_dict:
            continue
        terms: list[sp.Expr] = []
        for y_exp, val in c_dict.items():
            iv = int(round(val)) if not isinstance(val, int) else val
            if iv == 0:
                continue
            mono = sp.Integer(iv)
            for idx, p_val in enumerate(y_exp):
                if p_val != 0:
                    mono *= fug_exprs[idx] ** int(p_val)
            terms.append(mono)
        if terms:
            poly = sp.expand(sp.Add(*terms))
            if poly != 0:
                out[k_deg] = poly
    return out


def slodowy_slice_hs(
    algebra: str | RootSpace,
    orbit: Sequence[int] | str | NilpotentOrbit,
    *,
    background_flux: Sequence[int] | None = None,
    spinor: str | int | None = None,
    order: int | float = 10,
    refined: bool = True,
    fugacities: Sequence[Any] | Mapping[int, Any] | None = None,
    basis: str = "dynkin",
    double_charge: bool = False,
    grading_var: Any = "t",
    slansky: bool | None = None,
    max_weyl_terms: int = 250_000,
) -> SeriesResult:
    """Compute the Hilbert series of the nilpotent Slodowy slice `S_{N, rho}^G`.

    Evaluates the Coulomb branch Hilbert series of `T_rho[G^v]` (equivalently
    the transverse Slodowy slice `S_rho cap N_G` inside the nilpotent cone of
    `G`) uniformly across classical (`U(N)`, `A_r`, `B_r`, `C_r`, `D_r`) and
    exceptional (`G2`, `F4`, `E6`, `E7`, `E8`) Lie algebras. At zero
    `background_flux`, evaluates the complete-intersection plethystic product
    `(prod_{i=1}^r (1 - t**(d_i(G)))) * K_rho^G(y; t)`. At non-zero
    `background_flux`, evaluates `tau**(delta([n])) * (1 - t)**r *
    K_rho^G(y; t) * Psi_G^[n](a_rho(tau, y); t)` pole-freely via
    Kostant--Weyl character straightening.

    Args:
        algebra (str | RootSpace): Lie algebra `G` of the Slodowy slice
            (`"U(N)"`, `"SU(N)"`, `"SO(M)"`, `"USp(2N)"`, or `"A_r"`--`"E8"`),
            or a `RootSpace` instance.
        orbit (Sequence[int] | str | NilpotentOrbit): Nilpotent orbit `rho` of
            `G`, specified as a partition, Bala--Carter label, or
            `NilpotentOrbit`.
        background_flux (Sequence[int] | None, optional): Dominant background
            magnetic flux `[n]` for `G^v` in `basis` coordinates. Defaults to
            `None` (zero flux).
        spinor (str | int | None, optional): Spinor branch selector (`"I"`,
            `"II"`, `1`, or `2`) for very-even `D_{2m}` orbits. Unlabeled
            very-even partitions default to `"II"`. Defaults to `None`.
        order (int | float, optional): Conformal-dimension truncation bound
            `Delta <= order`. Defaults to `10`.
        refined (bool, optional): If `True`, refines by commutant `G_rho`
            fugacities; if `False`, specializes `y_a -> 1`. Defaults to `True`.
        fugacities (Sequence[Any] | Mapping[int, Any] | None, optional):
            Custom flavor fugacity symbols or expressions of length `rk(G_rho)`.
            Defaults to `None`.
        basis (str, optional): Coordinate basis (`"dynkin"` or `"orthogonal"`)
            for `background_flux`. Defaults to `"dynkin"`.
        double_charge (bool, optional): If `True`, doubles `U(1)_R` exponents
            (`tau -> t**1`, `t_HL -> t**2`). Defaults to `False`.
        grading_var (Any, optional): Grading variable name or `sp.Symbol`.
            Defaults to `"t"`.
        slansky (bool | None, optional): Slansky Dynkin numbering override for
            `background_flux` when `basis="dynkin"`. Defaults to `None`.
        max_weyl_terms (int, optional): Upper bound on expanded Kostant--Weyl
            numerator terms at non-zero flux. Defaults to `250_000`.

    Returns:
        SeriesResult: Graded Hilbert series of `S_{N, rho}^G` wrapped in a
        `SeriesResult`.

    Raises:
        ValueError: If `basis`, `order`, `max_weyl_terms`, `algebra`, `orbit`,
            or `background_flux` is invalid.
    """
    order_2x, clean_order = _validate_hl_order(order)
    max_wt = _validate_max_weyl_terms(max_weyl_terms)
    g_sym = _coerce_grading_symbol(grading_var)
    if not isinstance(basis, str) or basis.strip().lower() not in (
        "orthogonal",
        "dynkin",
    ):
        raise ValueError(
            f"basis must be 'orthogonal' or 'dynkin', got {basis!r}."
        )

    spec = _resolve_algebra_spec(algebra, slansky)
    orb, _, _ = _resolve_slodowy_orbit(spec, orbit, spinor)
    r = spec.rs_bourbaki.rank

    if background_flux is None:
        dyn_b = (0,) * r
        u_shift = 0
    else:
        dyn_b, u_shift, _, _ = _coerce_weight_to_bourbaki_dynkin(
            spec, background_flux, basis, context="background_flux"
        )

    # Abelian U(1) nilpotent cone is a single point
    if spec.kind == "U" and spec.u_rank == 1:
        fugs_u1 = (
            _resolve_fugacity_list(fugacities, 0, "x", g_sym) if refined else []
        )
        return _wrap_2x_series_result(
            {0: sp.Integer(1)},
            fugs_u1,
            g_sym,
            clean_order,
            order_2x,
            double_charge,
            branch="coulomb",
        )

    if orb is None:
        raise ValueError(f"Failed to resolve nilpotent orbit {orbit!r}.")
    alg_id = spec.rs_bourbaki.algebra
    cartan = spec.rs_bourbaki.cartan_matrix
    d_b = tuple(int(x) for x in orb.weighted_dynkin)
    p_mat = _bala_carter_projection(alg_id, orb.label, d_b, orb.centralizer)
    r_f = int(p_mat.shape[0])
    if orb.label == "0" and spec.slansky and alg_id != "D2" and r_f == r:
        perm_s = dynkin_bourbaki_to_slansky(alg_id, tuple(range(r)))
        p_mat = p_mat[list(perm_s), :]

    fug_exprs = (
        _resolve_fugacity_list(fugacities, r_f, "x", g_sym)
        if (refined and r_f > 0)
        else []
    )
    if not refined and fugacities is not None:
        _resolve_fugacity_list(fugacities, r_f, "x", g_sym)
    num_vars = len(fug_exprs)
    zero_y = (0,) * num_vars

    # Build [(tau^2 - 1) * chi_Adj(a_rho(tau, y))]_{tau > 0} in O(|Delta_+|)
    pe_coeffs: list[dict[tuple[int, ...], int]] = [
        {} for _ in range(order_2x + 1)
    ]
    if order_2x >= 2 and r > 0:
        pe_coeffs[2][zero_y] = r
    pos_s = spec.rs_bourbaki.get_positive_roots_simple()
    pos_d = spec.rs_bourbaki.get_positive_roots_dynkin()
    for rt_s, rt_d in zip(pos_s, pos_d, strict=True):
        gr = sum(rt_s[i] * d_b[i] for i in range(r))
        yw = (
            tuple((p_mat @ np.array(rt_d, dtype=int)).tolist())
            if num_vars > 0
            else ()
        )
        if 1 <= gr + 2 <= order_2x:
            pe_coeffs[gr + 2][yw] = pe_coeffs[gr + 2].get(yw, 0) + 1
        if 1 <= gr <= order_2x:
            pe_coeffs[gr][yw] = pe_coeffs[gr].get(yw, 0) - 1
        if 1 <= 2 - gr <= order_2x:
            nyw = tuple(-x for x in yw) if num_vars > 0 else ()
            pe_coeffs[2 - gr][nyw] = pe_coeffs[2 - gr].get(nyw, 0) + 1

    is_zero_flux = all(x == 0 for x in dyn_b) and u_shift == 0
    if is_zero_flux:
        for cd in _subdiagram_casimir_degrees(alg_id, (True,) * r):
            if 2 * cd <= order_2x:
                pe_coeffs[2 * cd][zero_y] = pe_coeffs[2 * cd].get(zero_y, 0) - 1
        for idx_d in range(order_2x + 1):
            pe_coeffs[idx_d] = {
                k_y: v_c for k_y, v_c in pe_coeffs[idx_d].items() if v_c != 0
            }
        total_ps = PolySeries(pe_coeffs, order=order_2x).pe(order=order_2x)
    else:
        if order_2x >= 2 and r > 0:
            pe_coeffs[2][zero_y] = pe_coeffs[2].get(zero_y, 0) - r
        for idx_d in range(order_2x + 1):
            pe_coeffs[idx_d] = {
                k_y: v_c for k_y, v_c in pe_coeffs[idx_d].items() if v_c != 0
            }
        pref_ps = PolySeries(pe_coeffs, order=order_2x).pe(order=order_2x)

        omega_rho = np.round(
            np.linalg.solve(cartan, np.array(d_b, dtype=float))
        ).astype(int)
        omega_reg = np.round(np.linalg.solve(cartan, np.full(r, 2.0))).astype(
            int
        )
        delta_n = int(np.dot(dyn_b, omega_reg))
        rep_n = Representation(spec.rs_bourbaki, dyn_b, slansky=False)
        dyn_star = tuple(rep_n.conjugate_weight)
        min_tau = delta_n - int(np.dot(dyn_star, omega_rho))
        rem_t_deg = _max_kostant_t_deg(
            alg_id, (False,) * r, omega_rho, min_tau, order_2x
        )
        if rem_t_deg < 0:
            return _wrap_2x_series_result(
                {},
                fug_exprs,
                g_sym,
                clean_order,
                order_2x,
                double_charge,
                branch="coulomb",
            )
        f_terms, _ = _expand_kostant_f_poly(
            alg_id, (False,) * r, rem_t_deg, max_wt
        )
        irrep_by_t: list[dict[tuple[int, ...], int]] = [
            {} for _ in range(rem_t_deg + 1)
        ]
        for beta, t_pairs in f_terms.items():
            v_vec = [dyn_b[i] - beta[i] + 1 for i in range(r)]
            mu, sgn = _straighten_bourbaki(v_vec, cartan)
            if mu is None:
                continue
            for td, cf in t_pairs:
                if td <= rem_t_deg:
                    bucket = irrep_by_t[td]
                    bucket[mu] = bucket.get(mu, 0) + sgn * cf

        psi_coeffs: list[dict[tuple[int, ...], int]] = [
            {} for _ in range(order_2x + 1)
        ]
        chi_cache: dict[
            tuple[int, ...], list[tuple[int, tuple[int, ...], int]]
        ] = {}
        is_null_orb = all(int(w) == 0 for w in omega_rho)
        for td, bucket in enumerate(irrep_by_t):
            for mu, c_irrep in bucket.items():
                if c_irrep == 0:
                    continue
                if mu not in chi_cache:
                    if num_vars == 0 and is_null_orb:
                        chi_cache[mu] = [
                            (0, (), _irrep_bourbaki_dim(alg_id, mu))
                        ]
                    else:
                        entries: list[tuple[int, tuple[int, ...], int]] = []
                        for wt_b, mult in _irrep_bourbaki_weights(alg_id, mu):
                            c_deg = sum(
                                wt_b[i] * int(omega_rho[i]) for i in range(r)
                            )
                            yw = (
                                tuple(
                                    (p_mat @ np.array(wt_b, dtype=int)).tolist()
                                )
                                if num_vars > 0
                                else ()
                            )
                            entries.append((c_deg, yw, mult))
                        chi_cache[mu] = entries
                for c_deg, yw, mult in chi_cache[mu]:
                    tot_deg = delta_n + 2 * td + c_deg
                    if 0 <= tot_deg <= order_2x:
                        dest = psi_coeffs[tot_deg]
                        dest[yw] = dest.get(yw, 0) + c_irrep * mult

        for idx_d in range(order_2x + 1):
            psi_coeffs[idx_d] = {
                k_y: v_c for k_y, v_c in psi_coeffs[idx_d].items() if v_c != 0
            }
        total_ps = pref_ps * PolySeries(psi_coeffs, order=order_2x)

    tau_exprs = _polyseries_to_tau_exprs(total_ps, fug_exprs, order_2x)
    res_alg = (
        alg_id
        if (orb.label == "0" and spec.kind == "simple" and refined)
        else None
    )
    return _wrap_2x_series_result(
        tau_exprs,
        fug_exprs,
        g_sym,
        clean_order,
        order_2x,
        double_charge,
        branch="coulomb",
        algebra=res_alg,
        slansky=(spec.slansky if res_alg is not None else False),
    )


def _hesselink_levis_for_dual_orbit(
    g_fam: str,
    r: int,
    target_dual_part: tuple[int, ...],
) -> list[tuple[tuple[int, ...], int, int]]:
    """Enumerate standard Levis of `G` whose Hesselink image is `sigma^v`.

    Implements Hesselink's corrected Young-transpose induction map
    `S((sigma^L)^T) = sigma^v` and Namikawa covering degree `deg(sigma^L)` on
    classical root systems `B_r`, `C_r`, and `D_r`.

    Args:
        g_fam (str): Classical root system family (`"B"`, `"C"`, or `"D"`).
        r (int): Rank of `G`.
        target_dual_part (tuple[int, ...]): Non-increasing partition of
            `sigma^v = spaltenstein_dual(sigma, G_label)` in `G`.

    Returns:
        list[tuple[tuple[int, ...], int, int]]: Matching triples
        `(l_blocks, p_val, deg)` with `l_1 >= ... >= l_m >= 1`.
    """
    from ....liealgebras.nilpotent_orbits import dual_partition

    n_dim = 2 * r + 1 if g_fam == "B" else 2 * r
    eps = 1 if g_fam == "C" else 0
    if g_fam == "B":
        p_choices = list(range(1, n_dim + 1, 2))
    elif g_fam == "C":
        p_choices = list(range(0, n_dim + 1, 2))
    else:
        p_choices = [p for p in range(0, n_dim + 1, 2) if p != 2]

    def _gen_pairs(
        rem: int, max_l: int, cur: list[int]
    ) -> list[tuple[int, ...]]:
        """Enumerate non-increasing paired block partitions summing to `rem`.

        Args:
            rem (int): Remaining integer sum to partition.
            max_l (int): Maximum allowed part size.
            cur (list[int]): Prefix of chosen parts accumulated in-place.

        Returns:
            list[tuple[int, ...]]: Non-increasing tuples summing to `rem`.
        """
        if rem == 0:
            return [tuple(cur)]
        res_p: list[tuple[int, ...]] = []
        for l_val in range(min(rem, max_l), 0, -1):
            cur.append(l_val)
            res_p.extend(_gen_pairs(rem - l_val, l_val, cur))
            cur.pop()
        return res_p

    matches: list[tuple[tuple[int, ...], int, int]] = []
    for p_val in p_choices:
        rem2 = (n_dim - p_val) // 2
        for l_blocks in _gen_pairs(rem2, rem2, []):
            parts: list[int] = []
            for l_b in l_blocks:
                parts.extend([l_b, l_b])
            if p_val > 0:
                parts.append(p_val)
            parts.sort(reverse=True)
            pi = [*list(dual_partition(parts)), 0]
            k_len = len(pi) - 1
            i_set = [
                j
                for j in range(1, k_len + 1)
                if (j % 2) != (n_dim % 2)
                and (pi[j - 1] % 2) == eps
                and pi[j - 1] >= pi[j] + 2
            ]
            for j in i_set:
                pi[j - 1] -= 1
                pi[j] += 1
            collapsed = tuple(x for x in pi if x > 0)
            if collapsed != target_dual_part:
                continue
            if (
                g_fam == "D"
                and p_val == 0
                and len(i_set) >= 1
                and all(l_b % 2 == 1 for l_b in l_blocks)
            ):
                deg = 1 << (len(i_set) - 1)
            else:
                deg = 1 << len(i_set)
            matches.append((l_blocks, p_val, deg))
    return matches


def _levi_tuple_to_bourbaki_mask(
    g_fam: str,
    r: int,
    l_blocks: tuple[int, ...],
    d_orth_sign: int = 1,
    last_dynkin_zero: bool = True,
) -> tuple[bool, ...]:
    """Convert an orthosymplectic Levi `(l_blocks, p_val)` to a root mask.

    Args:
        g_fam (str): Classical root system family (`"B"`, `"C"`, or `"D"`).
        r (int): Rank of `G`.
        l_blocks (tuple[int, ...]): Paired Levi `GL(l_a)` block sizes.
        d_orth_sign (int, optional): Orthogonal `n_r` sign on `D_r`. Defaults
            to `1`.
        last_dynkin_zero (bool, optional): Whether `dynkin_b[r - 1] == 0`.
            Defaults to `True`.

    Returns:
        tuple[bool, ...]: Active Bourbaki simple-root mask for `L(sigma^L)`.
    """
    q_rem = r - sum(l_blocks)
    m_list = [False] * r
    acc = 0
    for blk in l_blocks:
        for j in range(acc, acc + blk - 1):
            m_list[j] = True
        acc += blk
    if g_fam in ("B", "C"):
        for j in range(r - q_rem, r):
            m_list[j] = True
    else:
        if q_rem >= 2:
            for j in range(r - q_rem, r):
                m_list[j] = True
        elif (
            q_rem == 0
            and l_blocks
            and l_blocks[-1] >= 2
            and d_orth_sign < 0
            and last_dynkin_zero
        ):
            m_list[r - 2] = False
            m_list[r - 1] = True
    return tuple(m_list)


def _compute_p_sigma_classical(
    family_label: str,
    sigma_parts: tuple[int, ...],
    orth_weight_g: Sequence[Fraction | int],
) -> int:
    """Compute the exact `tau`-exponent `p_sigma(n)` for `T_rho^sigma(G_label)`.

    Implements `p_sigma(n) = sum_{a < b} sigma_b (n_a - n_b)` for unitary
    families (`"U"`, `"A"`), and the universal signed-block formula fixing
    `arXiv:1410.1548` Table 11 for orthosymplectic families (`"B"`, `"C"`,
    `"D"`).

    Args:
        family_label (str): Flavor-head family (`"U"`, `"A"`, `"B"`, `"C"`, or
            `"D"`).
        sigma_parts (tuple[int, ...]): Non-increasing partition `sigma` of
            `G_label = G^v`.
        orth_weight_g (Sequence[Fraction | int]): `W_{L(sigma)}`-invariant
            orthogonal weight of `G = G_label^v`.

    Returns:
        int: Non-negative `tau`-degree `p_sigma(n)`.

    Raises:
        ValueError: If `orth_weight_g` is not constant on Levi `L(sigma)`
            blocks or violates trailing-zero constraints.
    """
    if family_label in ("U", "A"):
        block_vals: list[Fraction] = []
        acc = 0
        for blk_sz in sigma_parts:
            chunk = [Fraction(x) for x in orth_weight_g[acc : acc + blk_sz]]
            if any(v != chunk[0] for v in chunk):
                raise ValueError(
                    f"Background flux {list(orth_weight_g)} is not constant "
                    f"on sigma={list(sigma_parts)} Levi blocks."
                )
            block_vals.append(chunk[0])
            acc += blk_sz
        total_a = Fraction(0)
        k_len = len(sigma_parts)
        for a in range(k_len):
            for b in range(a + 1, k_len):
                total_a += sigma_parts[b] * (block_vals[a] - block_vals[b])
        if total_a.denominator != 1:
            raise ValueError(
                f"Non-integral Type A p_sigma={total_a} for flux "
                f"{list(orth_weight_g)}."
            )
        return int(total_a.numerator)

    counts = collections.Counter(sigma_parts)
    signed_blocks: list[tuple[Fraction, int]] = []
    acc = 0
    for k_sz in sorted(counts, reverse=True):
        m_k = counts[k_sz]
        for _ in range(m_k // 2):
            chunk = [Fraction(x) for x in orth_weight_g[acc : acc + k_sz]]
            if any(v != chunk[0] for v in chunk):
                raise ValueError(
                    f"Background flux {list(orth_weight_g)} is not constant "
                    f"on paired block size {k_sz} of sigma={list(sigma_parts)}."
                )
            m_a = chunk[0]
            signed_blocks.append((m_a, k_sz))
            signed_blocks.append((-m_a, k_sz))
            acc += k_sz
        if m_k % 2 == 1:
            signed_blocks.append((Fraction(0), k_sz))

    for rem_v in orth_weight_g[acc:]:
        if Fraction(rem_v) != 0:
            raise ValueError(
                f"Background flux {list(orth_weight_g)} has non-zero "
                f"trailing entries outside paired blocks of "
                f"sigma={list(sigma_parts)}."
            )

    diag_sum = Fraction(0)
    for nu_a, s_a in signed_blocks:
        c_diag = (s_a + 1) // 2 if family_label == "C" else s_a // 2
        diag_sum += c_diag * abs(nu_a)

    pair_sum = Fraction(0)
    n_blk = len(signed_blocks)
    for a in range(n_blk):
        nu_a, s_a = signed_blocks[a]
        for b in range(a + 1, n_blk):
            nu_b, s_b = signed_blocks[b]
            pair_sum += min(s_a, s_b) * abs(nu_a + nu_b)
    tot = diag_sum + pair_sum / 2
    if tot.denominator != 1:
        raise ValueError(
            f"Non-integral p_sigma={tot} for sigma={list(sigma_parts)} and "
            f"flux {list(orth_weight_g)}."
        )
    return int(tot.numerator)


def _evaluate_t_rho_sigma_mirror_fallback(
    mirror_family: str,
    sigma_part: Sequence[int],
    rho_part: Sequence[int],
    ortho_form: str,
    expected_dim: int | None,
    clean_order: int | float,
    order_2x: int,
    refined: bool,
    fugacities: Sequence[Any] | Mapping[int, Any] | None,
    double_charge: bool,
    g_sym: sp.Symbol,
    warn: bool,
) -> SeriesResult:
    """Evaluate `T_rho^sigma(G_label)` at zero flux via 3d mirror `higgs_hs`.

    Args:
        mirror_family (str): Mirror constructor family (`"SO_even"`, `"USp"`,
            `"SO_odd"`, or `"USp_prime"`).
        sigma_part (Sequence[int]): Partition `sigma` (electric partition of
            the 3d mirror).
        rho_part (Sequence[int]): Partition `rho` (magnetic partition of the
            3d mirror).
        ortho_form (str): `"O+"` for Variant I or `"SO"` for Variant II.
        expected_dim (int | None): Expected Coulomb quaternionic dimension.
        clean_order (int | float): Validated conformal-dimension bound.
        order_2x (int): Twice `clean_order`.
        refined (bool): Whether to retain topological `G_rho` fugacities.
        fugacities (Sequence[Any] | Mapping[int, Any] | None): Custom
            fugacity override.
        double_charge (bool): Whether output uses `2 * Delta` grading.
        g_sym (sp.Symbol): Output grading variable symbol.
        warn (bool): Whether to forward diagnostic warnings.

    Returns:
        SeriesResult: Mirror Higgs Hilbert series wrapped on `"coulomb"`.

    Raises:
        ValueError: If the 3d mirror exhibits incomplete Higgsing
            (`q_mir.dim_hb != expected_dim`).
    """
    from ....generation.t_rho_sigma import t_rho_sigma
    from ..higgs.core import hilbert_series_higgs_branch

    q_mir = t_rho_sigma(
        rho=list(sigma_part),
        sigma=list(rho_part),
        algebra=mirror_family,
        ortho_global_form=ortho_form,
    )
    if expected_dim is not None and expected_dim > 0 and q_mir.n == 0:
        raise ValueError(
            f"3d mirror quiver for {mirror_family} (rho={list(sigma_part)}, "
            f"sigma={list(rho_part)}) is empty for expected dimension "
            f"{expected_dim}."
        )
    hb_fugs = fugacities if isinstance(fugacities, Mapping) else None
    hb_order = max(0, int(math.ceil(float(clean_order))))
    hb_res = hilbert_series_higgs_branch(
        q_mir,
        order=hb_order,
        refined=refined,
        fugacities=hb_fugs,
        double_charge=False,
        warn=warn,
    )
    assert isinstance(hb_res, SeriesResult)
    hb_t = hb_res.grading_var
    raw_fugs = list(hb_res.fugacities)
    if (
        fugacities is not None
        and not isinstance(fugacities, Mapping)
        and refined
    ):
        seq_fugs = _resolve_fugacity_list(fugacities, len(raw_fugs), "x", g_sym)
        sub_f = dict(zip(raw_fugs, seq_fugs, strict=True))
        expr_sub = hb_res.expr.xreplace(sub_f)
        out_fugs = seq_fugs
    else:
        expr_sub = hb_res.expr
        out_fugs = list(raw_fugs)

    tau_map: dict[int, sp.Expr] = {}
    if expr_sub != 0:
        for term in sp.Add.make_args(sp.expand(expr_sub)):
            coeff_e, pow_t = term.as_coeff_exponent(hb_t)
            d2_fr = _parse_exact_half_int(2 * pow_t, "mirror_higgs_exponent")
            d2 = int(d2_fr.numerator)
            if 0 <= d2 <= order_2x:
                tau_map[d2] = tau_map.get(d2, sp.Integer(0)) + coeff_e
    return _wrap_2x_series_result(
        tau_map,
        out_fugs,
        g_sym,
        clean_order,
        order_2x,
        double_charge,
        branch="coulomb",
    )


def _expand_sigma_background_flux(
    spec_lbl: _AlgebraSpec,
    spec_g: _AlgebraSpec,
    sigma_parts: tuple[int, ...] | None,
    background_flux: Sequence[Any],
    basis: str,
) -> tuple[tuple[int, ...], int, int, tuple[Fraction, ...]]:
    """Expand and validate `background_flux` on `T_rho^sigma(G_label)`.

    Supports both full-rank weights of `G = G_label^v` and block-compressed
    orthogonal fluxes (`len(sigma)` on Type `A`, or `m` paired Levi fluxes on
    Types `B`, `C`, `D`).

    Args:
        spec_lbl (_AlgebraSpec): Flavor-head `G_label` specification.
        spec_g (_AlgebraSpec): Dual HL root system `G = G_label^v` spec.
        sigma_parts (tuple[int, ...] | None): Validated `sigma` partition.
        background_flux (Sequence[Any]): Caller-supplied magnetic flux.
        basis (str): `"orthogonal"` or `"dynkin"`.

    Returns:
        tuple[tuple[int, ...], int, int, tuple[Fraction, ...]]: Tuple
        `(dyn_b, u_shift, d_orth_sign, full_orth_weight_g)`.
    """
    b_norm = basis.strip().lower()
    exp_flux: Sequence[Any] = background_flux
    if (
        b_norm == "orthogonal"
        and sigma_parts is not None
        and spec_lbl.classical_family is not None
        and isinstance(background_flux, Sequence)
        and not isinstance(background_flux, (str, bytes))
    ):
        fam_l = spec_lbl.classical_family
        if fam_l in ("U", "A"):
            n_tot = sum(sigma_parts)
            if len(background_flux) == len(sigma_parts) < n_tot:
                expanded_a: list[Any] = []
                for val_a, blk_sz in zip(
                    background_flux, sigma_parts, strict=True
                ):
                    expanded_a.extend([val_a] * blk_sz)
                exp_flux = expanded_a
        else:
            r_g = spec_g.classical_rank
            cnt = collections.Counter(sigma_parts)
            l_flux = [
                k_sz
                for k_sz in sorted(cnt, reverse=True)
                for _ in range(cnt[k_sz] // 2)
            ]
            if 0 < len(l_flux) == len(background_flux) != r_g:
                expanded_bcd: list[Any] = []
                for val_m, blk_sz in zip(background_flux, l_flux, strict=True):
                    expanded_bcd.extend([val_m] * blk_sz)
                expanded_bcd.extend([0] * (r_g - sum(l_flux)))
                exp_flux = expanded_bcd

    dyn_b, u_shift, _, d_sgn = _coerce_weight_to_bourbaki_dynkin(
        spec_g, exp_flux, b_norm, context="background_flux"
    )
    if spec_g.classical_family is not None:
        if b_norm == "orthogonal":
            orth_w = tuple(
                _parse_exact_rational(x, "background_flux") for x in exp_flux
            )
        else:
            orth_w = _bourbaki_dynkin_to_full_orth_weight(
                spec_g, dyn_b, u_shift
            )
    else:
        orth_w = ()
    return dyn_b, u_shift, d_sgn, orth_w


def _partition_dominated_by(
    part_lo: Sequence[int], part_hi: Sequence[int]
) -> bool:
    """Return `True` if partition `part_lo <= part_hi` in dominance order.

    Args:
        part_lo (Sequence[int]): Candidate lower partition `rho`.
        part_hi (Sequence[int]): Candidate upper partition `sigma^v`.

    Returns:
        bool: `True` when every prefix sum of `part_lo` is `<= part_hi`.
    """
    s_lo = 0
    s_hi = 0
    max_k = max(len(part_lo), len(part_hi))
    for idx in range(max_k):
        if idx < len(part_lo):
            s_lo += int(part_lo[idx])
        if idx < len(part_hi):
            s_hi += int(part_hi[idx])
        if s_lo > s_hi:
            return False
    return s_lo == s_hi


def t_rho_sigma_coulomb_hs(
    algebra: str | RootSpace,
    rho: Sequence[int] | str | NilpotentOrbit | None = None,
    sigma: Sequence[int] | None = None,
    *,
    background_flux: Sequence[int] | None = None,
    ortho_global_form: str | None = None,
    spinor: str | int | None = None,
    order: int | float = 10,
    refined: bool = True,
    fugacities: Sequence[Any] | Mapping[int, Any] | None = None,
    basis: str = "orthogonal",
    double_charge: bool = False,
    grading_var: Any = "t",
    warn: bool = True,
    max_weyl_terms: int = 250_000,
) -> SeriesResult:
    """Compute the Coulomb branch Hilbert series of `T_rho^sigma(G_label)`.

    Evaluates `tau**(p_sigma(n)) * (1 - t)**r * K_rho^G(y; t) *
    Q_hat_{sigma, G}^n(a_rho(tau, y); t)` across classical and exceptional
    flavor groups `G_label = G^v`, implementing the corrected
    Hesselink--Namikawa Levi solver, the universal signed-block `p_sigma(n)`,
    and automatic zero-flux delegation to mirror `hilbert_series_higgs_branch`
    across all five non-HL-representable orthosymplectic regimes.

    Args:
        algebra (str | RootSpace): Flavor-head group label `G_label = G^v`
            (`"U(N)"`, `"SU(N)"`, `"SO(2N)"`, `"SO(2N+1)"`, `"USp(2N)"`,
            `"USp'(2N)"`, or Cartan label `A_r`--`E_8`).
        rho (Sequence[int] | str | NilpotentOrbit | None, optional): Partition
            or nilpotent orbit of `G = G_label^v`. Defaults to `None`
            (trivial `[1, ..., 1]` / `"0"`).
        sigma (Sequence[int] | None, optional): Partition of `G_label = G^v`.
            Defaults to `None` (trivial `[1, ..., 1]`).
        background_flux (Sequence[int] | None, optional): Background magnetic
            flux for the unbroken flavor group in `basis` coordinates.
            Defaults to `None`.
        ortho_global_form (str | None, optional): Orthosymplectic variant
            (`"O+"` for Variant I, `"SO"` for Variant II). Defaults to `None`.
        spinor (str | int | None, optional): Spinor branch selector (`"I"` or
            `"II"`) on very-even `D_{2m}` punctures. Defaults to `None`.
        order (int | float, optional): Conformal-dimension truncation bound
            `Delta <= order`. Defaults to `10`.
        refined (bool, optional): Retain topological `G_rho` fugacities.
            Defaults to `True`.
        fugacities (Sequence[Any] | Mapping[int, Any] | None, optional):
            Custom topological fugacity symbols. Defaults to `None`.
        basis (str, optional): Coordinate basis (`"orthogonal"` or `"dynkin"`)
            for `background_flux`. Defaults to `"orthogonal"`.
        double_charge (bool, optional): Double `U(1)_R` exponents. Defaults to
            `False`.
        grading_var (Any, optional): Grading variable name or `sp.Symbol`.
            Defaults to `"t"`.
        warn (bool, optional): Emit diagnostic warnings when applicable.
            Defaults to `True`.
        max_weyl_terms (int, optional): Complexity cap on Kostant--Weyl terms.
            Defaults to `250_000`.

    Returns:
        SeriesResult: Coulomb branch Hilbert series of `T_rho^sigma(G_label)`.

    Raises:
        ValueError: If `algebra`, `rho`, `sigma`, `ortho_global_form`, or
            `background_flux` is invalid or non-HL-representable at non-zero
            flux.
    """
    order_2x, clean_order = _validate_hl_order(order)
    max_wt = _validate_max_weyl_terms(max_weyl_terms)
    g_sym = _coerce_grading_symbol(grading_var)
    if not isinstance(basis, str) or basis.strip().lower() not in (
        "orthogonal",
        "dynkin",
    ):
        raise ValueError(
            f"basis must be 'orthogonal' or 'dynkin', got {basis!r}."
        )
    b_norm = basis.strip().lower()

    norm_ogf: str | None = None
    if ortho_global_form is not None:
        if not isinstance(ortho_global_form, str):
            raise TypeError("ortho_global_form must be a str or None.")
        ogf_u = ortho_global_form.strip().upper()
        if ogf_u not in ("SO", "O+"):
            raise ValueError(
                "ortho_global_form must be None, 'SO', or 'O+', got "
                f"{ortho_global_form!r}."
            )
        norm_ogf = ogf_u
    is_var_i = norm_ogf == "O+"

    # Regime 1: G_label == "USp'(2N)"
    m_uspp = (
        re.fullmatch(
            r"(?:USp|Sp)\s*(?:'|_prime)\s*\(\s*(\d+)\s*\)",
            algebra.strip(),
            re.IGNORECASE,
        )
        if isinstance(algebra, str)
        else None
    )
    if m_uspp is not None:
        n2_p = int(m_uspp.group(1))
        if n2_p < 2 or n2_p % 2 != 0:
            raise ValueError(
                f"USp'(2N) requires an even integer 2N >= 2, got {algebra!r}."
            )
        r_p = n2_p // 2
        spec_cp = _resolve_algebra_spec(f"USp({n2_p})", None)
        eff_rho_p: Any = "0" if rho is None else rho
        orb_rp, rho_p_part, _ = _resolve_slodowy_orbit(
            spec_cp, eff_rho_p, spinor
        )
        assert rho_p_part is not None and orb_rp is not None
        if sigma is None or (isinstance(sigma, str) and sigma.strip() == "0"):
            sig_p_part = (1,) * n2_p
        else:
            orb_sp = get_nilpotent_orbit("C1" if r_p == 1 else f"C{r_p}", sigma)
            assert orb_sp.partition is not None
            sig_p_part = tuple(orb_sp.partition)
        if background_flux is None:
            dyn_p = (0,) * r_p
            orth_p: tuple[Fraction, ...] = (Fraction(0),) * r_p
        else:
            dyn_p, _, _, orth_p = _expand_sigma_background_flux(
                spec_cp, spec_cp, sig_p_part, background_flux, b_norm
            )
        if all(x == 0 for x in dyn_p):
            from ....generation.t_rho_sigma import t_usp_prime

            q_el_p = t_usp_prime(list(rho_p_part), list(sig_p_part))
            if q_el_p.n == 0 and rho_p_part != sig_p_part:
                raise ValueError(
                    f"Empty s-rule theory for USp'({n2_p}) with "
                    f"rho={list(rho_p_part)} and sigma={list(sig_p_part)}."
                )
            return _evaluate_t_rho_sigma_mirror_fallback(
                "USp_prime",
                sig_p_part,
                rho_p_part,
                "O+" if is_var_i else "SO",
                q_el_p.dim_cb,
                clean_order,
                order_2x,
                refined,
                fugacities,
                double_charge,
                g_sym,
                warn,
            )
        if sig_p_part != (1,) * n2_p:
            raise ValueError(
                f"Non-zero background_flux is not HL-representable for "
                f"T_rho^sigma(USp'({n2_p})) with non-trivial "
                f"sigma={list(sig_p_part)}."
            )
        p_uspp = sum(
            (2 * r_p + 2 - 2 * (j + 1)) * int(orth_p[j]) for j in range(r_p)
        )
        return _eval_t_rho_sigma_hl_core(
            spec_cp,
            orb_rp,
            dyn_p,
            0,
            (False,) * r_p,
            p_uspp,
            clean_order,
            order_2x,
            refined,
            fugacities,
            g_sym,
            double_charge,
            max_wt,
        )

    return _t_rho_sigma_non_usp_prime(
        algebra=algebra,
        rho=rho,
        sigma=sigma,
        background_flux=background_flux,
        norm_ogf=norm_ogf,
        is_var_i=is_var_i,
        spinor=spinor,
        clean_order=clean_order,
        order_2x=order_2x,
        refined=refined,
        fugacities=fugacities,
        b_norm=b_norm,
        double_charge=double_charge,
        g_sym=g_sym,
        warn=warn,
        max_wt=max_wt,
    )


def _t_rho_sigma_non_usp_prime(
    *,
    algebra: str | RootSpace,
    rho: Any,
    sigma: Any,
    background_flux: Sequence[Any] | None,
    norm_ogf: str | None,
    is_var_i: bool,
    spinor: str | int | None,
    clean_order: int | float,
    order_2x: int,
    refined: bool,
    fugacities: Sequence[Any] | Mapping[int, Any] | None,
    b_norm: str,
    double_charge: bool,
    g_sym: sp.Symbol,
    warn: bool,
    max_wt: int,
) -> SeriesResult:
    """Dispatch `t_rho_sigma_coulomb_hs` on non-`USp'(2N)` flavor algebras.

    Args:
        algebra (str | RootSpace): Flavor algebra specification `G` or
            `RootSpace` instance.
        rho (Any): Nilpotent orbit or partition specification `rho` of the
            Langlands dual algebra `G^v`.
        sigma (Any): Nilpotent orbit or partition specification `sigma` of `G`.
        background_flux (Sequence[Any] | None): Dominant background magnetic
            flux in `b_norm` coordinates, or `None` for zero flux.
        norm_ogf (str | None): Normalized orthosymplectic global form label, or
            `None`.
        is_var_i (bool): Whether Variant I (`"O+"`) global form is active.
        spinor (str | int | None): Spinor branch selector for very-even `D_r`
            orbits, or `None`.
        clean_order (int | float): Validated conformal-dimension truncation
            bound.
        order_2x (int): Twice the truncation bound `int(round(2 * order))`.
        refined (bool): Whether to retain commutant flavor fugacities.
        fugacities (Sequence[Any] | Mapping[int, Any] | None): Optional custom
            commutant fugacities.
        b_norm (str): Normalized coordinate basis (`"dynkin"` or
            `"orthogonal"`).
        double_charge (bool): Whether to double `U(1)_R` grading exponents.
        g_sym (sp.Symbol): Grading variable symbol.
        warn (bool): Whether to emit fallback or truncation warnings.
        max_wt (int): Upper bound on expanded Kostant--Weyl numerator terms.

    Returns:
        SeriesResult: Graded Coulomb branch Hilbert series of `T_rho^sigma(G)`.

    Raises:
        ValueError: If `ortho_global_form`, `rho`, `sigma`, or
            `background_flux` is invalid or incompatible.
    """
    spec_lbl = _resolve_algebra_spec(algebra, None)
    fam_l = spec_lbl.classical_family
    if fam_l not in ("B", "C", "D") and norm_ogf is not None:
        raise ValueError(
            "ortho_global_form is only supported for orthosymplectic "
            f"algebras, got {algebra!r}."
        )

    if fam_l == "B":
        spec_g = _resolve_algebra_spec(
            f"USp({2 * spec_lbl.classical_rank})", None
        )
    elif fam_l == "C":
        spec_g = _resolve_algebra_spec(
            f"SO({2 * spec_lbl.classical_rank + 1})", None
        )
    else:
        spec_g = spec_lbl

    eff_rho: Any = "0" if rho is None else rho
    if (
        fam_l in ("B", "C")
        and isinstance(eff_rho, Sequence)
        and not isinstance(eff_rho, (str, bytes))
        and eff_rho
        and all(
            not isinstance(x, bool)
            and isinstance(x, numbers.Integral)
            and int(x) == 1
            for x in eff_rho
        )
    ):
        rk_bc = spec_g.classical_rank
        if len(eff_rho) in (2 * rk_bc, 2 * rk_bc + 1):
            tgt_len = (
                2 * rk_bc if spec_g.classical_family == "C" else 2 * rk_bc + 1
            )
            eff_rho = (1,) * tgt_len

    orb_rho, rho_part, _ = _resolve_slodowy_orbit(spec_g, eff_rho, spinor)

    if spec_lbl.kind == "U" and spec_lbl.u_rank == 1:
        if sigma not in (None, "0") and not (
            isinstance(sigma, Sequence)
            and not isinstance(sigma, (str, bytes))
            and list(sigma) == [1]
        ):
            raise ValueError(f"Invalid U(1) sigma specification: {sigma!r}.")
        if background_flux is not None:
            _coerce_weight_to_bourbaki_dynkin(
                spec_g, background_flux, b_norm, context="background_flux"
            )
        fugs_u1 = (
            _resolve_fugacity_list(fugacities, 0, "x", g_sym) if refined else []
        )
        return _wrap_2x_series_result(
            {0: sp.Integer(1)},
            fugs_u1,
            g_sym,
            clean_order,
            order_2x,
            double_charge,
            branch="coulomb",
        )

    assert orb_rho is not None
    r_g = spec_g.rs_bourbaki.rank

    if fam_l is None:
        if (
            sigma is None
            or (isinstance(sigma, str) and sigma.strip() == "0")
            or (isinstance(sigma, NilpotentOrbit) and sigma.label == "0")
        ):
            return slodowy_slice_hs(
                spec_g.rs_bourbaki,
                orb_rho,
                background_flux=background_flux,
                order=clean_order,
                refined=refined,
                fugacities=fugacities,
                basis=b_norm,
                double_charge=double_charge,
                grading_var=g_sym,
                slansky=spec_lbl.slansky,
                max_weyl_terms=max_wt,
            )
        dyn_e = (
            (0,) * r_g
            if background_flux is None
            else _coerce_weight_to_bourbaki_dynkin(
                spec_g, background_flux, b_norm, context="background_flux"
            )[0]
        )
        if any(x != 0 for x in dyn_e):
            raise ValueError(
                "Non-zero background_flux with non-trivial exceptional sigma "
                "is not supported."
            )
        mask_e = _resolve_sigma_levi_mask(spec_g, sigma, dyn_e)
        return _eval_t_rho_sigma_hl_core(
            spec_g,
            orb_rho,
            dyn_e,
            0,
            mask_e,
            0,
            clean_order,
            order_2x,
            refined,
            fugacities,
            g_sym,
            double_charge,
            max_wt,
        )

    assert rho_part is not None
    if fam_l in ("U", "A"):
        n_a = (
            spec_lbl.u_rank
            if spec_lbl.kind == "U"
            else spec_lbl.classical_rank + 1
        )
        lbl_alg = f"A{n_a - 1}"
        dim_lbl = n_a
    else:
        rk_l = spec_lbl.classical_rank
        dim_lbl = 2 * rk_l + 1 if fam_l == "B" else 2 * rk_l
        lbl_alg = (
            "B1"
            if (fam_l == "B" and rk_l == 1)
            else "C1"
            if (fam_l == "C" and rk_l == 1)
            else spec_lbl.rs_bourbaki.algebra
        )

    if (
        sigma is None
        or (isinstance(sigma, str) and sigma.strip() == "0")
        or (isinstance(sigma, NilpotentOrbit) and sigma.label == "0")
    ):
        orb_sigma = get_nilpotent_orbit(lbl_alg, [1] * dim_lbl)
    else:
        orb_sigma = get_nilpotent_orbit(lbl_alg, sigma)
    assert orb_sigma.partition is not None
    sigma_parts = tuple(orb_sigma.partition)
    orb_sigma_v = orb_sigma.spaltenstein_dual()
    assert orb_sigma_v.partition is not None
    sigma_v_parts = tuple(orb_sigma_v.partition)

    if not _partition_dominated_by(rho_part, sigma_v_parts) or (
        rho_part == sigma_v_parts
        and orb_rho.spinor is not None
        and orb_sigma_v.spinor is not None
        and orb_rho.spinor != orb_sigma_v.spinor
    ):
        raise ValueError(
            f"Nilpotent orbit rho={list(rho_part)} does not lie in the "
            f"closure of sigma^v={list(sigma_v_parts)}."
        )

    if background_flux is None:
        dyn_b = (0,) * r_g
        u_shift = 0
        d_sgn = 1
        orth_w: tuple[Fraction, ...] = ()
    else:
        dyn_b, u_shift, d_sgn, orth_w = _expand_sigma_background_flux(
            spec_lbl, spec_g, sigma_parts, background_flux, b_norm
        )
    is_zero_flux = all(x == 0 for x in dyn_b) and u_shift == 0

    if fam_l in ("U", "A"):
        sigma_mask = _resolve_sigma_levi_mask(spec_g, sigma_parts, dyn_b, d_sgn)
        p_sig = (
            0
            if is_zero_flux
            else _compute_p_sigma_classical(fam_l, sigma_parts, orth_w)
        )
        return _eval_t_rho_sigma_hl_core(
            spec_g,
            orb_rho,
            dyn_b,
            u_shift,
            sigma_mask,
            p_sig,
            clean_order,
            order_2x,
            refined,
            fugacities,
            g_sym,
            double_charge,
            max_wt,
        )

    return _t_rho_sigma_orthosymplectic(
        fam_l=fam_l,
        spec_g=spec_g,
        orb_rho=orb_rho,
        rho_part=rho_part,
        sigma_parts=sigma_parts,
        orb_sigma_v=orb_sigma_v,
        sigma_v_parts=sigma_v_parts,
        dyn_b=dyn_b,
        d_sgn=d_sgn,
        orth_w=orth_w,
        is_zero_flux=is_zero_flux,
        is_var_i=is_var_i,
        clean_order=clean_order,
        order_2x=order_2x,
        refined=refined,
        fugacities=fugacities,
        double_charge=double_charge,
        g_sym=g_sym,
        warn=warn,
        max_wt=max_wt,
    )


def _t_rho_sigma_orthosymplectic(
    *,
    fam_l: str,
    spec_g: _AlgebraSpec,
    orb_rho: NilpotentOrbit,
    rho_part: tuple[int, ...],
    sigma_parts: tuple[int, ...],
    orb_sigma_v: NilpotentOrbit,
    sigma_v_parts: tuple[int, ...],
    dyn_b: tuple[int, ...],
    d_sgn: int,
    orth_w: tuple[Fraction, ...],
    is_zero_flux: bool,
    is_var_i: bool,
    clean_order: int | float,
    order_2x: int,
    refined: bool,
    fugacities: Sequence[Any] | Mapping[int, Any] | None,
    double_charge: bool,
    g_sym: sp.Symbol,
    warn: bool,
    max_wt: int,
) -> SeriesResult:
    """Evaluate `T_rho^sigma(G_label)` for orthosymplectic `B`, `C`, `D`.

    Args:
        fam_l (str): Classical root system family (`"B"`, `"C"`, or `"D"`).
        spec_g (_AlgebraSpec): Resolved Langlands dual Hall--Littlewood algebra
            specification.
        orb_rho (NilpotentOrbit): Resolved nilpotent orbit `rho` in `G^v`.
        rho_part (tuple[int, ...]): Partition of `rho` in `G^v`.
        sigma_parts (tuple[int, ...]): Partition of `sigma` in `G_label`.
        orb_sigma_v (NilpotentOrbit): Spaltenstein dual orbit `sigma^v` in
            `G_label`.
        sigma_v_parts (tuple[int, ...]): Partition of `sigma^v`.
        dyn_b (tuple[int, ...]): Dominant background flux in Bourbaki Dynkin
            coordinates.
        d_sgn (int): Chirality sign (`+1` or `-1`) for `D_r` branch alignment.
        orth_w (tuple[Fraction, ...]): Background flux in orthogonal
            coordinates.
        is_zero_flux (bool): Whether `background_flux` is identically zero.
        is_var_i (bool): Whether Variant I (`"O+"`) global form is active.
        clean_order (int | float): Validated conformal-dimension truncation
            bound.
        order_2x (int): Twice the truncation bound `int(round(2 * order))`.
        refined (bool): Whether to retain commutant flavor fugacities.
        fugacities (Sequence[Any] | Mapping[int, Any] | None): Optional custom
            commutant fugacities.
        double_charge (bool): Whether to double `U(1)_R` grading exponents.
        g_sym (sp.Symbol): Grading variable symbol.
        warn (bool): Whether to emit mirror-fallback warnings.
        max_wt (int): Upper bound on expanded Kostant--Weyl numerator terms.

    Returns:
        SeriesResult: Graded Coulomb branch Hilbert series of
        `T_rho^sigma(G_label)`.

    Raises:
        ValueError: If non-zero `background_flux` is incompatible with the
            Hesselink Levi fiber of `sigma` or fails `W_{L(sigma)}` invariance.
    """
    g_fam = spec_g.classical_family
    assert g_fam in ("B", "C", "D")
    r_g = spec_g.classical_rank
    n_g = 2 * r_g + 1 if g_fam == "B" else 2 * r_g

    cnt = collections.Counter(sigma_parts)
    l_flux = tuple(
        k_sz
        for k_sz in sorted(cnt, reverse=True)
        for _ in range(cnt[k_sz] // 2)
    )
    p_flux = n_g - 2 * sum(l_flux)
    flux_levi = (l_flux, p_flux)

    levis = _hesselink_levis_for_dual_orbit(g_fam, r_g, sigma_v_parts)
    levis_deg1 = [(lb, pv) for lb, pv, dg in levis if dg == 1]
    flux_matches = [dg for lb, pv, dg in levis if (lb, pv) == flux_levi]

    mirror_fam = (
        "SO_even" if fam_l == "D" else "SO_odd" if fam_l == "C" else "USp"
    )
    expected_dim = orb_sigma_v.quaternionic_dim - orb_rho.quaternionic_dim

    if is_zero_flux:
        need_fallback = (
            len(levis) == 0
            or (is_var_i and not orb_sigma_v.is_normal)
            or (is_var_i and len(levis_deg1) == 0)
            or ((not is_var_i) and not flux_matches)
        )
        if need_fallback:
            return _evaluate_t_rho_sigma_mirror_fallback(
                mirror_fam,
                sigma_parts,
                rho_part,
                "O+" if is_var_i else "SO",
                expected_dim,
                clean_order,
                order_2x,
                refined,
                fugacities,
                double_charge,
                g_sym,
                warn,
            )
        chosen_l, _ = levis_deg1[0] if is_var_i else flux_levi
    else:
        if not flux_matches:
            raise ValueError(
                f"Canonical flux Levi {flux_levi} for "
                f"sigma={list(sigma_parts)} is not in Hesselink fiber "
                f"L(sigma^v={list(sigma_v_parts)}); non-zero background_flux "
                "is not HL-representable."
            )
        if is_var_i and (not orb_sigma_v.is_normal or flux_matches[0] >= 2):
            raise ValueError(
                f"Variant I ('O+') T_rho^sigma with "
                f"sigma={list(sigma_parts)} (dual={list(sigma_v_parts)}, "
                f"normal={orb_sigma_v.is_normal}, deg={flux_matches[0]}) "
                "cannot be evaluated with non-zero background_flux."
            )
        chosen_l = l_flux

    last_z = dyn_b[r_g - 1] == 0 if r_g > 0 else True
    sigma_mask = _levi_tuple_to_bourbaki_mask(
        g_fam, r_g, chosen_l, d_sgn, last_z
    )
    bad_idx = [j for j, act in enumerate(sigma_mask) if act and dyn_b[j] != 0]
    if bad_idx:
        raise ValueError(
            f"Background flux Dynkin weight {list(dyn_b)} is not "
            f"W_{{L(sigma)}}-invariant at indices {bad_idx}."
        )
    p_sig = (
        0
        if is_zero_flux
        else _compute_p_sigma_classical(fam_l, sigma_parts, orth_w)
    )
    return _eval_t_rho_sigma_hl_core(
        spec_g,
        orb_rho,
        dyn_b,
        0,
        sigma_mask,
        p_sig,
        clean_order,
        order_2x,
        refined,
        fugacities,
        g_sym,
        double_charge,
        max_wt,
    )


def _eval_t_rho_sigma_hl_core(
    spec_g: _AlgebraSpec,
    orb_rho: NilpotentOrbit,
    dyn_b: tuple[int, ...],
    u_shift: int,
    sigma_mask: tuple[bool, ...],
    p_sigma_tau: int,
    clean_order: int | float,
    order_2x: int,
    refined: bool,
    fugacities: Sequence[Any] | Mapping[int, Any] | None,
    g_sym: sp.Symbol,
    double_charge: bool,
    max_wt: int,
) -> SeriesResult:
    """Evaluate `tau**(p_sigma) * (1 - t)**r * K_rho^G * Q_hat_{sigma, G}^n`.

    Args:
        spec_g (_AlgebraSpec): Resolved Hall--Littlewood Lie algebra
            specification `G`.
        orb_rho (NilpotentOrbit): Resolved nilpotent orbit `rho` in `G`.
        dyn_b (tuple[int, ...]): Dominant background flux in Bourbaki Dynkin
            coordinates.
        u_shift (int): Overall `U(1)` center charge shift for `U(N)`.
        sigma_mask (tuple[bool, ...]): Simple-root mask selecting the Levi
            subdiagram `L(sigma)`.
        p_sigma_tau (int): Overall `tau`-degree prefactor `p_sigma([n])`.
        clean_order (int | float): Validated conformal-dimension truncation
            bound.
        order_2x (int): Twice the truncation bound `int(round(2 * order))`.
        refined (bool): Whether to retain commutant flavor fugacities.
        fugacities (Sequence[Any] | Mapping[int, Any] | None): Optional custom
            commutant fugacities.
        g_sym (sp.Symbol): Grading variable symbol.
        double_charge (bool): Whether to double `U(1)_R` grading exponents.
        max_wt (int): Upper bound on expanded Kostant--Weyl numerator terms.

    Returns:
        SeriesResult: Graded Hall--Littlewood Coulomb branch Hilbert series.
    """
    alg_id = spec_g.rs_bourbaki.algebra
    cartan = spec_g.rs_bourbaki.cartan_matrix
    r = spec_g.rs_bourbaki.rank
    d_b = tuple(int(x) for x in orb_rho.weighted_dynkin)
    p_mat = _bala_carter_projection(
        alg_id, orb_rho.label, d_b, orb_rho.centralizer
    )
    r_f = int(p_mat.shape[0])
    fug_exprs = (
        _resolve_fugacity_list(fugacities, r_f, "x", g_sym)
        if (refined and r_f > 0)
        else []
    )
    if not refined and fugacities is not None:
        _resolve_fugacity_list(fugacities, r_f, "x", g_sym)
    num_vars = len(fug_exprs)
    zero_y = (0,) * num_vars

    pe_coeffs: list[dict[tuple[int, ...], int]] = [
        {} for _ in range(order_2x + 1)
    ]
    if order_2x >= 2 and r > 0:
        pe_coeffs[2][zero_y] = r
    pos_s = spec_g.rs_bourbaki.get_positive_roots_simple()
    pos_d = spec_g.rs_bourbaki.get_positive_roots_dynkin()
    for rt_s, rt_d in zip(pos_s, pos_d, strict=True):
        gr = sum(rt_s[i] * d_b[i] for i in range(r))
        yw = (
            tuple((p_mat @ np.array(rt_d, dtype=int)).tolist())
            if num_vars > 0
            else ()
        )
        if 1 <= gr + 2 <= order_2x:
            pe_coeffs[gr + 2][yw] = pe_coeffs[gr + 2].get(yw, 0) + 1
        if 1 <= gr <= order_2x:
            pe_coeffs[gr][yw] = pe_coeffs[gr].get(yw, 0) - 1
        if 1 <= 2 - gr <= order_2x:
            nyw = tuple(-x for x in yw) if num_vars > 0 else ()
            pe_coeffs[2 - gr][nyw] = pe_coeffs[2 - gr].get(nyw, 0) + 1

    is_zero_flux = all(x == 0 for x in dyn_b) and u_shift == 0
    if is_zero_flux and not any(sigma_mask) and p_sigma_tau == 0:
        for cd in _subdiagram_casimir_degrees(alg_id, (True,) * r):
            if 2 * cd <= order_2x:
                pe_coeffs[2 * cd][zero_y] = pe_coeffs[2 * cd].get(zero_y, 0) - 1
        for idx_d in range(order_2x + 1):
            pe_coeffs[idx_d] = {
                k_y: v_c for k_y, v_c in pe_coeffs[idx_d].items() if v_c != 0
            }
        total_ps = PolySeries(pe_coeffs, order=order_2x).pe(order=order_2x)
    else:
        if order_2x >= 2 and r > 0:
            pe_coeffs[2][zero_y] = pe_coeffs[2].get(zero_y, 0) - r
        for idx_d in range(order_2x + 1):
            pe_coeffs[idx_d] = {
                k_y: v_c for k_y, v_c in pe_coeffs[idx_d].items() if v_c != 0
            }
        pref_ps = PolySeries(pe_coeffs, order=order_2x).pe(order=order_2x)
        omega_rho = np.round(
            np.linalg.solve(cartan, np.array(d_b, dtype=float))
        ).astype(int)
        rep_n = Representation(spec_g.rs_bourbaki, dyn_b, slansky=False)
        dyn_star = tuple(rep_n.conjugate_weight)
        min_tau = p_sigma_tau - int(np.dot(dyn_star, omega_rho))
        rem_t_deg = _max_kostant_t_deg(
            alg_id, sigma_mask, omega_rho, min_tau, order_2x
        )
        if rem_t_deg < 0:
            return _wrap_2x_series_result(
                {},
                fug_exprs,
                g_sym,
                clean_order,
                order_2x,
                double_charge,
                branch="coulomb",
            )
        f_terms, w_levi = _expand_kostant_f_poly(
            alg_id, sigma_mask, rem_t_deg, max_wt
        )
        irrep_by_t: list[dict[tuple[int, ...], int]] = [
            {} for _ in range(rem_t_deg + 1)
        ]
        for beta, t_pairs in f_terms.items():
            v_vec = [dyn_b[i] - beta[i] + 1 for i in range(r)]
            mu, sgn = _straighten_bourbaki(v_vec, cartan)
            if mu is None:
                continue
            for td, cf in t_pairs:
                if td <= rem_t_deg:
                    bucket = irrep_by_t[td]
                    bucket[mu] = bucket.get(mu, 0) + sgn * cf

        q_coeffs: list[dict[tuple[int, ...], int]] = [
            {} for _ in range(order_2x + 1)
        ]
        chi_cache: dict[
            tuple[int, ...], list[tuple[int, tuple[int, ...], int]]
        ] = {}
        is_null_orb = all(int(w) == 0 for w in omega_rho)
        for td, bucket in enumerate(irrep_by_t):
            for mu, raw_c in bucket.items():
                if raw_c == 0:
                    continue
                c_irrep = raw_c // w_levi
                if c_irrep == 0:
                    continue
                if mu not in chi_cache:
                    if num_vars == 0 and is_null_orb:
                        chi_cache[mu] = [
                            (0, (), _irrep_bourbaki_dim(alg_id, mu))
                        ]
                    else:
                        entries: list[tuple[int, tuple[int, ...], int]] = []
                        for wt_b, mult in _irrep_bourbaki_weights(alg_id, mu):
                            c_deg = sum(
                                wt_b[i] * int(omega_rho[i]) for i in range(r)
                            )
                            yw = (
                                tuple(
                                    (p_mat @ np.array(wt_b, dtype=int)).tolist()
                                )
                                if num_vars > 0
                                else ()
                            )
                            entries.append((c_deg, yw, mult))
                        chi_cache[mu] = entries
                for c_deg, yw, mult in chi_cache[mu]:
                    tot_deg = p_sigma_tau + 2 * td + c_deg
                    if 0 <= tot_deg <= order_2x:
                        dest = q_coeffs[tot_deg]
                        dest[yw] = dest.get(yw, 0) + c_irrep * mult
        for idx_d in range(order_2x + 1):
            q_coeffs[idx_d] = {
                k_y: v_c for k_y, v_c in q_coeffs[idx_d].items() if v_c != 0
            }
        total_ps = pref_ps * PolySeries(q_coeffs, order=order_2x)

    tau_exprs = _polyseries_to_tau_exprs(total_ps, fug_exprs, order_2x)
    res_alg = (
        alg_id
        if (
            orb_rho.label == "0"
            and not any(sigma_mask)
            and spec_g.kind == "simple"
            and refined
        )
        else None
    )
    return _wrap_2x_series_result(
        tau_exprs,
        fug_exprs,
        g_sym,
        clean_order,
        order_2x,
        double_charge,
        branch="coulomb",
        algebra=res_alg,
        slansky=False,
    )


def _bourbaki_folding_matrix(
    src_spec: _AlgebraSpec, tgt_spec: _AlgebraSpec
) -> np.ndarray:
    """Build Bourbaki folding matrix `T : Lambda_w^+(G) -> Lambda_w^+(J)`.

    Args:
        src_spec (_AlgebraSpec): Central or twisted HL root system `G`.
        tgt_spec (_AlgebraSpec): Leg or parent simply-laced root system `J`.

    Returns:
        np.ndarray: Integer matrix `T` of shape `(rk(J), rk(G))` such that
        `dyn_J = T @ dyn_G`.

    Raises:
        ValueError: If `(G, J)` is not a valid untwisted or outer-automorphism
            folding pair.
    """
    src_alg = src_spec.rs_bourbaki.algebra
    tgt_alg = tgt_spec.rs_bourbaki.algebra
    r_g = src_spec.rs_bourbaki.rank
    r_j = tgt_spec.rs_bourbaki.rank
    if (
        src_alg == tgt_alg
        and src_spec.classical_family == tgt_spec.classical_family
    ):
        return np.eye(r_g, dtype=int)

    # D_N -> B_{N-1}: G = C_{N-1}, J = D_N
    if (
        src_spec.classical_family == "C"
        and tgt_spec.classical_family == "D"
        and r_j == r_g + 1
        and r_j >= 2
    ):
        mat = np.zeros((r_j, r_g), dtype=int)
        for idx in range(r_g - 1):
            mat[idx, idx] = 1
        mat[r_j - 2, r_g - 1] = 1
        mat[r_j - 1, r_g - 1] = 1
        return mat

    # A_{2r-1} -> C_r: G = B_r, J = A_{2r-1}
    if (
        src_spec.classical_family == "B"
        and tgt_spec.classical_family == "A"
        and r_j == 2 * r_g - 1
    ):
        mat = np.zeros((r_j, r_g), dtype=int)
        for idx in range(r_g - 1):
            mat[idx, idx] = 1
            mat[r_j - 1 - idx, idx] = 1
        mat[r_g - 1, r_g - 1] = 1
        return mat

    # Twisted A_{2n}: G = C_n, J = A_{2n}
    if (
        src_spec.classical_family == "C"
        and tgt_spec.classical_family == "A"
        and r_j == 2 * r_g
    ):
        mat = np.zeros((r_j, r_g), dtype=int)
        for idx in range(r_g):
            mat[idx, idx] = 1
            mat[r_j - 1 - idx, idx] = 1
        return mat

    # E_6 -> F_4: [f1, f2, f3, f4] -> [f1, f4, f2, f3, f2, f1]
    if src_alg == "F4" and tgt_alg == "E6":
        return np.array(
            [
                [1, 0, 0, 0],
                [0, 0, 0, 1],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [1, 0, 0, 0],
            ],
            dtype=int,
        )

    # D_4 -> G_2: [g1, g2] -> [g2, g1, g2, g2]
    if src_alg == "G2" and tgt_alg == "D4":
        return np.array(
            [
                [0, 1],
                [1, 0],
                [0, 1],
                [0, 1],
            ],
            dtype=int,
        )

    raise ValueError(
        f"Unsupported Hall--Littlewood folding pair G={src_alg!r} "
        f"(family={src_spec.classical_family!r}) -> J={tgt_alg!r}."
    )


class _ResolvedPunctureLeg(NamedTuple):
    """Normalized puncture or star-quiver leg specification.

    Attributes:
        spec_g (_AlgebraSpec): Leg HL root system `G_i`.
        orb (NilpotentOrbit): Nilpotent orbit `rho_i` in `G_i`.
        fold_mat (np.ndarray): Bourbaki folding matrix `T_i` (`dyn_{G_i} =
            T_i @ dyn_G`).
        omega_rho (np.ndarray): Integer vector `A(G_i)**(-1) d(rho_i)`.
        omega_reg_eff (np.ndarray): Effective regular shift vector in `G_i`
            (`omega_{G_i}(reg)` or `USp'(2n)` shifted vector).
        p_mat (np.ndarray): Bala--Carter commutant projection matrix.
        is_usp_prime (bool): Whether leg is `T_rho(USp'(2n))`.
    """

    spec_g: _AlgebraSpec
    orb: NilpotentOrbit
    fold_mat: np.ndarray
    omega_rho: np.ndarray
    omega_reg_eff: np.ndarray
    p_mat: np.ndarray
    is_usp_prime: bool


def _try_orbit_in_spec(
    spec_cand: _AlgebraSpec,
    raw_orb: Any,
    spinor: str | int | None = None,
) -> NilpotentOrbit | None:
    """Attempt to resolve `raw_orb` in `spec_cand`, returning `None` on fail.

    Args:
        spec_cand (_AlgebraSpec): Candidate Lie algebra specification.
        raw_orb (Any): Nilpotent orbit label, partition, or `NilpotentOrbit`.
        spinor (str | int | None, optional): Spinor branch selector for
            very-even `D_r` orbits. Defaults to `None`.

    Returns:
        NilpotentOrbit | None: Resolved `NilpotentOrbit`, or `None` if
        resolution fails.
    """
    try:
        orb_c, _, _ = _resolve_slodowy_orbit(spec_cand, raw_orb, spinor)
        return orb_c
    except (TypeError, ValueError, KeyError):
        return None


def _extract_quiver_leg_spec_and_part(
    q_leg: Any,
) -> tuple[_AlgebraSpec, tuple[int, ...], bool]:
    """Extract `(leg_hl_spec, rho_partition, is_usp_prime)` from a leg.

    Args:
        q_leg (Any): Star-quiver leg `Quiver` object with a single flavor head
            node and a simple path of gauge nodes.

    Returns:
        tuple[_AlgebraSpec, tuple[int, ...], bool]: Resolved Hall--Littlewood
        algebra specification, nilpotent partition `rho`, and `USp'(2n)` flag.

    Raises:
        ValueError: If `q_leg` does not have a valid linear `T_rho` leg
            topology or decreasing rank profile.
    """
    from ....analysis import _invert_orthosymplectic_leg_partition
    from ....generation.t_rho_sigma import _t_su_ranks

    f_nodes = [
        u
        for u in q_leg.graph.nodes()
        if getattr(q_leg.graph.nodes[u]["data"], "is_flavor", False)
    ]
    if len(f_nodes) != 1:
        raise ValueError(
            f"Star-quiver leg Quiver must have exactly 1 flavor head node, "
            f"got {len(f_nodes)}."
        )
    f_u = f_nodes[0]
    f_nd = q_leg.graph.nodes[f_u]["data"]
    g_nodes = [u for u in q_leg.graph.nodes() if u != f_u]
    if any(
        getattr(q_leg.graph.nodes[u]["data"], "is_flavor", False)
        for u in g_nodes
    ):
        raise ValueError("Star-quiver leg Quiver cannot have interior flavors.")

    # Walk simple path from f_u outward
    path_hl: list[int] = []
    prev = f_u
    nbrs0 = list(q_leg.graph.neighbors(f_u))
    if len(g_nodes) > 0:
        if len(nbrs0) != 1:
            raise ValueError("Flavor head in leg Quiver must have degree 1.")
        cur = nbrs0[0]
        while True:
            path_hl.append(cur)
            nxt = [w for w in q_leg.graph.neighbors(cur) if w != prev]
            if len(nxt) > 1:
                raise ValueError("Star-quiver leg Quiver must be a path.")
            if not nxt:
                break
            prev = cur
            cur = nxt[0]
    if len(path_hl) != len(g_nodes):
        raise ValueError("Star-quiver leg Quiver is disconnected.")

    f_alg = getattr(f_nd, "algebra", "U")
    if f_alg in ("U", "SU"):
        n_head = int(f_nd.rank)
        rks = [int(q_leg.graph.nodes[u]["data"].rank) for u in path_hl]
        prev_r = n_head
        diffs: list[int] = []
        for rk_u in rks:
            if rk_u <= 0 or rk_u >= prev_r:
                raise ValueError("Unitary leg ranks must decrease strictly.")
            diffs.append(prev_r - rk_u)
            prev_r = rk_u
        diffs.append(prev_r)
        rho_su = tuple(sorted(diffs, reverse=True))
        exp_su = [g_r for g_r, _ in _t_su_ranks(list(rho_su), [1] * n_head)]
        if list(reversed(rks)) != exp_su:
            raise ValueError(f"Invalid T_rho[SU({n_head})] leg ranks {rks}.")
        return _resolve_algebra_spec(f"SU({n_head})", False), rho_su, False

    f_dim = int(getattr(f_nd, "N", 2 * f_nd.rank))
    seq_os = [
        (
            str(q_leg.graph.nodes[u]["data"].algebra),
            int(
                getattr(
                    q_leg.graph.nodes[u]["data"],
                    "N",
                    2 * q_leg.graph.nodes[u]["data"].rank,
                )
            ),
        )
        for u in path_hl
    ]
    if f_alg == "SO" and f_dim % 2 == 0:
        rho_d = tuple(
            _invert_orthosymplectic_leg_partition(
                "SO", f_dim, 0, seq_os, allow_usp_prime=False
            )
        )
        return _resolve_algebra_spec(f"SO({f_dim})", False), rho_d, False
    if f_alg == "SO" and f_dim % 2 == 1:
        rho_c = tuple(
            _invert_orthosymplectic_leg_partition(
                "SO", f_dim, 1, seq_os, allow_usp_prime=False
            )
        )
        return _resolve_algebra_spec(f"USp({f_dim - 1})", False), rho_c, False
    if f_alg == "USp":
        try:
            rho_b = tuple(
                _invert_orthosymplectic_leg_partition(
                    "USp", f_dim, 0, seq_os, allow_usp_prime=False
                )
            )
            return (
                _resolve_algebra_spec(f"SO({f_dim + 1})", False),
                rho_b,
                False,
            )
        except ValueError:
            rho_cp = tuple(
                _invert_orthosymplectic_leg_partition(
                    "USp", f_dim, 0, seq_os, allow_usp_prime=True
                )
            )
            return _resolve_algebra_spec(f"USp({f_dim})", False), rho_cp, True
    raise ValueError(f"Unsupported leg Quiver flavor algebra {f_alg!r}.")


def _parse_leg_entry_raw(
    entry: Any,
) -> tuple[_AlgebraSpec | None, Any, str | int | None, bool, bool]:
    """Unpack a flexible leg or puncture specification into normalized parts.

    Args:
        entry (Any): Leg or puncture entry specified as a `Quiver`, mapping,
            `(algebra, orbit[, spinor])` tuple, Bala--Carter label, or
            partition.

    Returns:
        tuple[_AlgebraSpec | None, Any, str | int | None, bool, bool]: Tuple
        `(leg_spec, raw_orbit, spinor, force_twisted, is_usp_prime)`.

    Raises:
        ValueError: If a mapping entry omits `'orbit'` or specifies an invalid
            `USp'(2n)` algebra label.
    """
    if hasattr(entry, "graph") and not isinstance(
        entry, (str, bytes, Sequence, Mapping, NilpotentOrbit)
    ):
        sp_q, rho_q, uspp_q = _extract_quiver_leg_spec_and_part(entry)
        return sp_q, list(rho_q), None, False, uspp_q

    alg_raw: Any = None
    orb_raw: Any = entry
    sp_raw: str | int | None = None
    force_tw = False

    if isinstance(entry, Mapping):
        alg_raw = entry.get("algebra")
        orb_raw = entry.get("orbit", entry.get("partition", entry.get("rho")))
        if orb_raw is None:
            raise ValueError(
                f"Dict puncture/leg entry {dict(entry)!r} missing 'orbit'."
            )
        sp_raw = entry.get("spinor")
        force_tw = bool(entry.get("twisted", False))
    elif (
        isinstance(entry, Sequence)
        and not isinstance(entry, (str, bytes))
        and len(entry) in (2, 3)
        and isinstance(entry[0], (str, RootSpace))
    ):
        alg_raw = entry[0]
        orb_raw = entry[1]
        if len(entry) == 3:
            sp_raw = entry[2]

    if isinstance(orb_raw, str) and orb_raw.strip().endswith("_t"):
        orb_raw = orb_raw.strip()[:-2].strip()
        force_tw = True

    if alg_raw is None:
        return None, orb_raw, sp_raw, force_tw, False

    if isinstance(alg_raw, str):
        m_up = re.fullmatch(
            r"(?:USp|Sp)\s*(?:'|_prime)\s*\(\s*(\d+)\s*\)",
            alg_raw.strip(),
            re.IGNORECASE,
        )
        if m_up is not None:
            n2_v = int(m_up.group(1))
            if n2_v < 2 or n2_v % 2 != 0:
                raise ValueError(f"Invalid USp'(2n) leg algebra {alg_raw!r}.")
            return (
                _resolve_algebra_spec(f"USp({n2_v})", False),
                orb_raw,
                sp_raw,
                True,
                True,
            )

    sp_e = _resolve_algebra_spec(alg_raw, False)
    if (
        sp_e.classical_family in ("B", "C")
        and isinstance(orb_raw, Sequence)
        and not isinstance(orb_raw, (str, bytes))
        and orb_raw
        and all(
            not isinstance(x, bool) and isinstance(x, numbers.Integral)
            for x in orb_raw
        )
    ):
        tot_p = sum(int(x) for x in orb_raw)
        rk_e = sp_e.classical_rank
        if sp_e.classical_family == "C" and tot_p == 2 * rk_e + 1:
            sp_e = _resolve_algebra_spec(f"SO({2 * rk_e + 1})", False)
        elif sp_e.classical_family == "B" and tot_p == 2 * rk_e:
            sp_e = _resolve_algebra_spec(f"USp({2 * rk_e})", False)
    return sp_e, orb_raw, sp_raw, force_tw, False


def _make_resolved_puncture_leg(
    central_g: _AlgebraSpec,
    leg_g: _AlgebraSpec,
    orb: NilpotentOrbit,
    is_usp_prime: bool,
) -> _ResolvedPunctureLeg:
    """Assemble precomputed matrices and weight vectors for one leg/puncture.

    Args:
        central_g (_AlgebraSpec): Central gluing Lie algebra specification.
        leg_g (_AlgebraSpec): Leg Hall--Littlewood Lie algebra specification.
        orb (NilpotentOrbit): Resolved nilpotent orbit `rho` on the leg.
        is_usp_prime (bool): Whether the leg carries a `USp'(2n)` twist shift.

    Returns:
        _ResolvedPunctureLeg: Precomputed leg folding, root-grading, and
        flavor-projection record.
    """
    fold_mat = _bourbaki_folding_matrix(central_g, leg_g)
    alg_i = leg_g.rs_bourbaki.algebra
    cart_i = leg_g.rs_bourbaki.cartan_matrix
    r_i = leg_g.rs_bourbaki.rank
    d_i = tuple(int(x) for x in orb.weighted_dynkin)
    w_rho = np.round(
        np.linalg.solve(cart_i, np.array(d_i, dtype=float))
    ).astype(int)
    w_reg = np.round(np.linalg.solve(cart_i, np.full(r_i, 2.0))).astype(int)
    if is_usp_prime:
        w_reg = w_reg + np.arange(1, r_i + 1, dtype=int)
    p_mat = _bala_carter_projection(alg_i, orb.label, d_i, orb.centralizer)
    return _ResolvedPunctureLeg(
        spec_g=leg_g,
        orb=orb,
        fold_mat=fold_mat,
        omega_rho=w_rho,
        omega_reg_eff=w_reg,
        p_mat=p_mat,
        is_usp_prime=is_usp_prime,
    )


def _build_leg_k_pe_coeffs(
    leg: _ResolvedPunctureLeg,
    order_2x: int,
    var_offset: int,
    total_vars: int,
    include_one_minus_t_r: bool,
) -> list[dict[tuple[int, ...], int]]:
    """Build plethystic generator coefficients for `(1 - t)**e * K_rho^G`.

    Args:
        leg (_ResolvedPunctureLeg): Resolved puncture or star-quiver leg record.
        order_2x (int): Twice the truncation bound `int(round(2 * order))`.
        var_offset (int): Starting flavor-variable slot offset for `leg`.
        total_vars (int): Total number of packed flavor variables across legs.
        include_one_minus_t_r (bool): If `True`, cancels `(1 - t)**r_i` against
            the Cartan contribution; if `False`, retains `K_rho^G` unscaled.

    Returns:
        list[dict[tuple[int, ...], int]]: Degree-indexed plethystic generator
        table up to `order_2x`.
    """
    rs_i = leg.spec_g.rs_bourbaki
    r_i = rs_i.rank
    d_i = tuple(int(x) for x in leg.orb.weighted_dynkin)
    r_f = int(leg.p_mat.shape[0]) if total_vars > 0 else 0
    zero_y = (0,) * total_vars
    pe: list[dict[tuple[int, ...], int]] = [{} for _ in range(order_2x + 1)]
    if not include_one_minus_t_r and order_2x >= 2 and r_i > 0:
        pe[2][zero_y] = r_i
    for rt_s, rt_d in zip(
        rs_i.get_positive_roots_simple(),
        rs_i.get_positive_roots_dynkin(),
        strict=True,
    ):
        gr = sum(rt_s[k] * d_i[k] for k in range(r_i))
        if r_f > 0:
            loc_y = (leg.p_mat @ np.array(rt_d, dtype=int)).tolist()
            yw = (
                (0,) * var_offset
                + tuple(loc_y)
                + (0,) * (total_vars - var_offset - r_f)
            )
        else:
            yw = zero_y
        if 1 <= gr + 2 <= order_2x:
            pe[gr + 2][yw] = pe[gr + 2].get(yw, 0) + 1
        if 1 <= gr <= order_2x:
            pe[gr][yw] = pe[gr].get(yw, 0) - 1
        if 1 <= 2 - gr <= order_2x:
            nyw = tuple(-x for x in yw) if total_vars > 0 else zero_y
            pe[2 - gr][nyw] = pe[2 - gr].get(nyw, 0) + 1
    return pe


def _add_pe_tables(
    dst: list[dict[tuple[int, ...], int]],
    src: list[dict[tuple[int, ...], int]],
    scale: int = 1,
) -> None:
    """Accumulate `scale * src` into `dst` in-place.

    Args:
        dst (list[dict[tuple[int, ...], int]]): Destination plethystic
            coefficient table mutated in-place.
        src (list[dict[tuple[int, ...], int]]): Source plethystic coefficient
            table.
        scale (int, optional): Integer multiplier applied to `src`. Defaults to
            `1`.
    """
    for idx, bucket in enumerate(src):
        if not bucket:
            continue
        d_b = dst[idx]
        for k_y, v_c in bucket.items():
            nv = d_b.get(k_y, 0) + scale * v_c
            if nv != 0:
                d_b[k_y] = nv
            else:
                d_b.pop(k_y, None)


def _stabilizer_w_power_ps(
    alg_id: str,
    dyn_b: tuple[int, ...],
    power: int,
    order_2x: int,
    total_vars: int,
) -> PolySeries:
    """Evaluate `(W_{G, dyn_b}(t))**(power)` as a `PolySeries`.

    Args:
        alg_id (str): Bourbaki simple Lie algebra identifier.
        dyn_b (tuple[int, ...]): Dominant weight in Bourbaki Dynkin
            coordinates.
        power (int): Integer exponent applied to the Weyl stabilizer factor.
        order_2x (int): Twice the truncation bound `int(round(2 * order))`.
        total_vars (int): Total number of packed flavor variables.

    Returns:
        PolySeries: Truncated stabilizer power series up to `order_2x`.
    """
    zero_y = (0,) * total_vars
    mask = tuple(x == 0 for x in dyn_b)
    if power == 0 or not any(mask) or order_2x < 2:
        c0: list[dict[tuple[int, ...], int]] = [{} for _ in range(order_2x + 1)]
        c0[0][zero_y] = 1
        return PolySeries(c0, order=order_2x)
    pe: list[dict[tuple[int, ...], int]] = [{} for _ in range(order_2x + 1)]
    n_act = sum(mask)
    if order_2x >= 2 and n_act > 0:
        pe[2][zero_y] = power * n_act
    for cd in _subdiagram_casimir_degrees(alg_id, mask):
        if 2 * cd <= order_2x:
            pe[2 * cd][zero_y] = pe[2 * cd].get(zero_y, 0) - power
    for idx_d in range(order_2x + 1):
        pe[idx_d] = {k: v for k, v in pe[idx_d].items() if v != 0}
    return PolySeries(pe, order=order_2x).pe(order=order_2x)


def _eval_shifted_leg_psi_ps(
    leg: _ResolvedPunctureLeg,
    dyn_i: tuple[int, ...],
    shift_tau: int,
    max_deg_2x: int,
    var_offset: int,
    total_vars: int,
    max_wt: int,
    chi_memo: dict[tuple[int, ...], list[tuple[int, tuple[int, ...], int]]],
) -> PolySeries:
    """Evaluate `tau**(shift_tau) * Psi_{G_i}^{dyn_i}(a_rho; t)`.

    Args:
        leg (_ResolvedPunctureLeg): Resolved puncture or star-quiver leg record.
        dyn_i (tuple[int, ...]): Dominant representation weight in Bourbaki
            Dynkin coordinates on `G_i`.
        shift_tau (int): Overall `tau`-degree prefactor shift.
        max_deg_2x (int): Maximum `tau`-degree truncation cap.
        var_offset (int): Starting flavor-variable slot offset for `leg`.
        total_vars (int): Total number of packed flavor variables across legs.
        max_wt (int): Upper bound on expanded Kostant--Weyl numerator terms.
        chi_memo: Per-leg character weight-projection cache keyed by dominant
            weight.

    Returns:
        PolySeries: Truncated Hall--Littlewood vertex factor up to
        `max_deg_2x`.
    """
    rs_i = leg.spec_g.rs_bourbaki
    alg_i = rs_i.algebra
    cart_i = rs_i.cartan_matrix
    r_i = rs_i.rank
    r_f = int(leg.p_mat.shape[0]) if total_vars > 0 else 0
    zero_y = (0,) * total_vars

    if all(x == 0 for x in dyn_i) and shift_tau == 0:
        return _stabilizer_w_power_ps(alg_i, dyn_i, 1, max_deg_2x, total_vars)

    rep_i = Representation(rs_i, dyn_i, slansky=False)
    min_tau_i = shift_tau - int(
        np.dot(tuple(rep_i.conjugate_weight), leg.omega_rho)
    )
    rem_t = _max_kostant_t_deg(
        alg_i, (False,) * r_i, leg.omega_rho, min_tau_i, max_deg_2x
    )
    if rem_t < 0:
        return PolySeries([{} for _ in range(max_deg_2x + 1)], order=max_deg_2x)
    f_terms, _ = _expand_kostant_f_poly(alg_i, (False,) * r_i, rem_t, max_wt)
    irrep_by_t: list[dict[tuple[int, ...], int]] = [
        {} for _ in range(rem_t + 1)
    ]
    for beta, t_pairs in f_terms.items():
        v_vec = [dyn_i[k] - beta[k] + 1 for k in range(r_i)]
        mu, sgn = _straighten_bourbaki(v_vec, cart_i)
        if mu is None:
            continue
        for td, cf in t_pairs:
            if td <= rem_t:
                b_td = irrep_by_t[td]
                b_td[mu] = b_td.get(mu, 0) + sgn * cf

    coeffs: list[dict[tuple[int, ...], int]] = [
        {} for _ in range(max_deg_2x + 1)
    ]
    is_null = all(int(w) == 0 for w in leg.omega_rho)
    for td, bucket in enumerate(irrep_by_t):
        for mu, c_irrep in bucket.items():
            if c_irrep == 0:
                continue
            if mu not in chi_memo:
                if r_f == 0 and is_null:
                    chi_memo[mu] = [(0, zero_y, _irrep_bourbaki_dim(alg_i, mu))]
                else:
                    entries: list[tuple[int, tuple[int, ...], int]] = []
                    for wt_b, mult in _irrep_bourbaki_weights(alg_i, mu):
                        c_deg = sum(
                            wt_b[k] * int(leg.omega_rho[k]) for k in range(r_i)
                        )
                        if r_f > 0:
                            loc_y = (
                                leg.p_mat @ np.array(wt_b, dtype=int)
                            ).tolist()
                            yw = (
                                (0,) * var_offset
                                + tuple(loc_y)
                                + (0,) * (total_vars - var_offset - r_f)
                            )
                        else:
                            yw = zero_y
                        entries.append((c_deg, yw, mult))
                    chi_memo[mu] = entries
            for c_deg, yw, mult in chi_memo[mu]:
                tot_d = shift_tau + 2 * td + c_deg
                if 0 <= tot_d <= max_deg_2x:
                    dest = coeffs[tot_d]
                    dest[yw] = dest.get(yw, 0) + c_irrep * mult

    for idx_d in range(max_deg_2x + 1):
        coeffs[idx_d] = {k: v for k, v in coeffs[idx_d].items() if v != 0}
    return PolySeries(coeffs, order=max_deg_2x)


def _enumerate_weighted_simplex(
    weights: Sequence[int], budget: int
) -> list[tuple[int, ...]]:
    """Enumerate all `a in Z_{>= 0}^r` satisfying `a . weights <= budget`.

    Args:
        weights (Sequence[int]): Strictly positive integer coordinate weights.
        budget (int): Non-negative upper bound on the weighted inner product.

    Returns:
        list[tuple[int, ...]]: Non-negative integer lattice points within
        `budget`.
    """
    r = len(weights)
    out: list[tuple[int, ...]] = []
    cur: list[int] = [0] * r

    def _rec(idx: int, rem: int) -> None:
        """Recursively populate `cur[idx:]` within remaining `rem` budget.

        Args:
            idx (int): Current coordinate index.
            rem (int): Remaining weighted budget.
        """
        if idx == r:
            out.append(tuple(cur))
            return
        w_i = int(weights[idx])
        max_v = rem // w_i
        for val in range(max_v + 1):
            cur[idx] = val
            _rec(idx + 1, rem - val * w_i)

    _rec(0, budget)
    return out


def _twisted_candidates_for_parent_j(
    spec_j: _AlgebraSpec,
) -> list[_AlgebraSpec]:
    """Return outer-automorphism twisted HL algebras `G = (J^o)^v` for `J`.

    Args:
        spec_j (_AlgebraSpec): Simply-laced parent Lie algebra specification
            `J`.

    Returns:
        list[_AlgebraSpec]: Candidate twisted Hall--Littlewood Lie algebra
        specifications supported by `J`.
    """
    alg_j = spec_j.rs_bourbaki.algebra
    fam_j = spec_j.classical_family
    rk_j = spec_j.rs_bourbaki.rank
    if fam_j == "A":
        if rk_j >= 3 and rk_j % 2 == 1:
            r_b = (rk_j + 1) // 2
            return [_resolve_algebra_spec(f"SO({2 * r_b + 1})", False)]
        if rk_j >= 2 and rk_j % 2 == 0:
            n_c = rk_j // 2
            return [_resolve_algebra_spec(f"USp({2 * n_c})", False)]
        return []
    if fam_j == "D" and rk_j >= 3:
        cands = [_resolve_algebra_spec(f"USp({2 * (rk_j - 1)})", False)]
        if rk_j == 4:
            cands.append(_resolve_algebra_spec("G2", False))
        return cands
    if alg_j == "E6":
        return [_resolve_algebra_spec("F4", False)]
    return []


def class_s_hl_index(
    algebra: str | RootSpace,
    punctures: Sequence[Any],
    *,
    genus: int = 0,
    order: int | float = 10,
    refined: bool = True,
    double_charge: bool = False,
    grading_var: Any = "t",
    slansky: bool | None = None,
    max_weyl_terms: int = 250_000,
) -> SeriesResult:
    """Compute the 4d Class S TQFT Hall--Littlewood superconformal index.

    Evaluates the genus-`g`, `n`-punctured 2d TQFT Hall--Littlewood sum over
    outer-automorphism-invariant representations of simply-laced `J`
    (`A_r`, `D_r`, `E6`, `E7`, `E8`), supporting untwisted and twisted
    punctures across `D_N -> B_{N-1}`, `A_{2r-1} -> C_r`, `A_{2n} -> B_n`,
    `E_6 -> F_4`, and `D_4 -> G_2`.

    Args:
        algebra (str | RootSpace): Simply-laced 6d `(2, 0)` parent algebra `J`
            (`"A_r"`, `"D_r"`, `"E6"`, `"E7"`, or `"E8"`).
        punctures (Sequence[Any]): Untwisted or outer-automorphism twisted
            puncture specifications on the genus-`g` Riemann surface.
        genus (int, optional): Genus `g >= 0` of the Class S Riemann surface.
            Defaults to `0`.
        order (int | float, optional): Conformal-dimension truncation bound
            `Delta <= order` (`tau**(2 * Delta)`). Defaults to `10`.
        refined (bool, optional): Retain puncture flavor fugacities. Defaults
            to `True`.
        double_charge (bool, optional): Double exponents (`tau**1 -> t**1`).
            Defaults to `False`.
        grading_var (Any, optional): Grading variable name or `sp.Symbol`.
            Defaults to `"t"`.
        slansky (bool | None, optional): Slansky Dynkin numbering override.
            Defaults to `None`.
        max_weyl_terms (int, optional): Complexity cap on Kostant--Weyl terms.
            Defaults to `250_000`.

    Returns:
        SeriesResult: Graded Hall--Littlewood index wrapped in `SeriesResult`.

    Raises:
        ValueError: If `algebra` is not simply-laced, `genus < 0`, twist
            monodromy is inconsistent, or the TQFT sum diverges.
    """
    if isinstance(genus, bool) or not isinstance(genus, numbers.Integral):
        raise TypeError(f"genus must be an integer >= 0, got {genus!r}.")
    g_val = int(genus)
    if g_val < 0:
        raise ValueError(f"genus must be >= 0, got {g_val}.")
    if isinstance(punctures, (str, bytes)) or not isinstance(
        punctures, Sequence
    ):
        raise TypeError("punctures must be a sequence of puncture specs.")

    order_2x, clean_order = _validate_hl_order(order)
    max_wt = _validate_max_weyl_terms(max_weyl_terms)
    g_sym = _coerce_grading_symbol(grading_var)
    spec_j = _resolve_algebra_spec(algebra, slansky)
    if spec_j.kind == "U" or (
        spec_j.classical_family not in ("A", "D", None)
        or spec_j.rs_bourbaki.algebra in ("G2", "F4")
    ):
        raise ValueError(
            f"Class S parent algebra J must be simply-laced (A_r, D_r, "
            f"E6, E7, E8), got {algebra!r}."
        )

    tw_cands = _twisted_candidates_for_parent_j(spec_j)
    prelim: list[
        tuple[_AlgebraSpec | None, NilpotentOrbit | None, Any, Any]
    ] = []
    explicit_tw_specs: list[_AlgebraSpec] = []
    unambig_tw_count = 0
    ambig_slots: list[int] = []

    for idx_p, p_entry in enumerate(punctures):
        sp_e, orb_raw, sp_raw, force_tw, _ = _parse_leg_entry_raw(p_entry)
        if sp_e is not None:
            orb_e, _, _ = _resolve_slodowy_orbit(sp_e, orb_raw, sp_raw)
            assert orb_e is not None
            is_same_j = (
                sp_e.rs_bourbaki.algebra == spec_j.rs_bourbaki.algebra
                and sp_e.classical_family == spec_j.classical_family
            )
            if not is_same_j:
                explicit_tw_specs.append(sp_e)
                unambig_tw_count += 1
            prelim.append(
                (sp_e if not is_same_j else spec_j, orb_e, None, None)
            )
            continue
        if force_tw:
            if not tw_cands:
                raise ValueError(
                    f"Parent algebra {spec_j.rs_bourbaki.algebra} admits no "
                    "outer-automorphism twisted punctures."
                )
            matched_tw = [
                (tc, oc)
                for tc in tw_cands
                if (oc := _try_orbit_in_spec(tc, orb_raw, sp_raw)) is not None
            ]
            if not matched_tw:
                raise ValueError(
                    f"Invalid twisted puncture {p_entry!r} for "
                    f"{spec_j.rs_bourbaki.algebra}."
                )
            tc0, oc0 = matched_tw[0]
            explicit_tw_specs.append(tc0)
            unambig_tw_count += 1
            prelim.append((tc0, oc0, None, None))
            continue

        orb_u = _try_orbit_in_spec(spec_j, orb_raw, sp_raw)
        matched_tw = [
            (tc, oc)
            for tc in tw_cands
            if (oc := _try_orbit_in_spec(tc, orb_raw, sp_raw)) is not None
        ]
        if orb_u is not None and not matched_tw:
            prelim.append((spec_j, orb_u, None, None))
        elif orb_u is None and len(matched_tw) == 1:
            tc0, oc0 = matched_tw[0]
            explicit_tw_specs.append(tc0)
            unambig_tw_count += 1
            prelim.append((tc0, oc0, None, None))
        elif orb_u is not None and matched_tw:
            ambig_slots.append(idx_p)
            prelim.append((None, None, orb_u, matched_tw))
        else:
            raise ValueError(
                f"Could not resolve Class S puncture {p_entry!r} in "
                f"{spec_j.rs_bourbaki.algebra}."
            )

    active_tw: _AlgebraSpec | None = None
    for tw_s in explicit_tw_specs:
        if active_tw is None:
            active_tw = tw_s
        elif (
            tw_s.rs_bourbaki.algebra != active_tw.rs_bourbaki.algebra
            or tw_s.classical_family != active_tw.classical_family
        ):
            raise ValueError(
                "Mixed distinct outer-automorphism twist groups on a single "
                "Class S surface are not supported."
            )

    central_g = active_tw if active_tw is not None else spec_j
    flip_ambig_to_tw = (
        active_tw is not None
        and (unambig_tw_count % 2 == 1)
        and len(ambig_slots) == 1
    )

    resolved_puncs: list[_ResolvedPunctureLeg] = []
    n_tw_total = 0
    for sp_f, orb_f, orb_u_amb, tw_list_amb in prelim:
        if sp_f is not None and orb_f is not None:
            chosen_sp = sp_f
            chosen_orb = orb_f
        elif flip_ambig_to_tw and active_tw is not None:
            chosen_sp = active_tw
            chosen_orb = next(
                oc
                for tc, oc in tw_list_amb
                if tc.rs_bourbaki.algebra == active_tw.rs_bourbaki.algebra
                and tc.classical_family == active_tw.classical_family
            )
        else:
            chosen_sp = spec_j
            chosen_orb = orb_u_amb
        is_tw = not (
            chosen_sp.rs_bourbaki.algebra == spec_j.rs_bourbaki.algebra
            and chosen_sp.classical_family == spec_j.classical_family
        )
        if is_tw:
            n_tw_total += 1
        leg_obj = _make_resolved_puncture_leg(
            central_g, chosen_sp, chosen_orb, False
        )
        if (
            spec_j.slansky
            and chosen_orb.label == "0"
            and chosen_sp.rs_bourbaki.algebra != "D2"
            and leg_obj.p_mat.shape[0] == chosen_sp.rs_bourbaki.rank
        ):
            perm_s = dynkin_bourbaki_to_slansky(
                chosen_sp.rs_bourbaki.algebra,
                tuple(range(chosen_sp.rs_bourbaki.rank)),
            )
            leg_obj = leg_obj._replace(p_mat=leg_obj.p_mat[list(perm_s), :])
        resolved_puncs.append(leg_obj)

    if n_tw_total % 2 != 0:
        raise ValueError(
            f"Twisted Class S surface requires an even number of twisted "
            f"punctures for integral TQFT normalization, got {n_tw_total}."
        )
    return _eval_class_s_tqft_sum(
        spec_j=spec_j,
        central_g=central_g,
        puncs=resolved_puncs,
        n_tw=n_tw_total,
        g_val=g_val,
        clean_order=clean_order,
        order_2x=order_2x,
        refined=refined,
        double_charge=double_charge,
        g_sym=g_sym,
        max_wt=max_wt,
    )


def _build_multi_leg_fugacities(
    legs: Sequence[_ResolvedPunctureLeg],
    refined: bool,
    g_sym: sp.Symbol,
) -> tuple[list[sp.Expr], list[int]]:
    """Allocate disjoint flavor fugacity symbols across `legs`.

    Args:
        legs (Sequence[_ResolvedPunctureLeg]): Resolved puncture or star-quiver
            leg records.
        refined (bool): Whether flavor fugacity refinement is enabled.
        g_sym (sp.Symbol): Grading variable symbol avoided when naming
            fugacities.

    Returns:
        tuple[list[sp.Expr], list[int]]: Packed list of flavor fugacity symbols
        and per-leg starting slot offsets.
    """
    if not refined:
        return [], [0] * len(legs)
    fugs: list[sp.Expr] = []
    offsets: list[int] = []
    n_legs = len(legs)
    for idx, leg in enumerate(legs, 1):
        offsets.append(len(fugs))
        r_f = int(leg.p_mat.shape[0])
        if r_f <= 0:
            continue
        if n_legs == 1:
            for a_i in range(1, r_f + 1):
                nm = "x" if (r_f == 1 and g_sym.name != "x") else f"x{a_i}"
                if nm == g_sym.name:
                    nm = f"x_{a_i}"
                fugs.append(sp.Symbol(nm, positive=True))
        elif r_f == 1:
            nm = f"x{idx}" if f"x{idx}" != g_sym.name else f"y{idx}"
            fugs.append(sp.Symbol(nm, positive=True))
        else:
            for a_i in range(1, r_f + 1):
                fugs.append(sp.Symbol(f"x{idx}_{a_i}", positive=True))
    return fugs, offsets


def _eval_class_s_tqft_sum(
    *,
    spec_j: _AlgebraSpec,
    central_g: _AlgebraSpec,
    puncs: Sequence[_ResolvedPunctureLeg],
    n_tw: int,
    g_val: int,
    clean_order: int | float,
    order_2x: int,
    refined: bool,
    double_charge: bool,
    g_sym: sp.Symbol,
    max_wt: int,
) -> SeriesResult:
    """Evaluate the finite-simplex Class S TQFT Hall--Littlewood sum.

    Args:
        spec_j (_AlgebraSpec): Simply-laced parent Lie algebra specification
            `J`.
        central_g (_AlgebraSpec): Central gluing Hall--Littlewood Lie algebra
            specification.
        puncs (Sequence[_ResolvedPunctureLeg]): Resolved puncture records on
            the Riemann surface.
        n_tw (int): Total count of outer-automorphism twisted punctures.
        g_val (int): Genus `g >= 0` of the Class S Riemann surface.
        clean_order (int | float): Validated conformal-dimension truncation
            bound.
        order_2x (int): Twice the truncation bound `int(round(2 * order))`.
        refined (bool): Whether to retain puncture flavor fugacities.
        double_charge (bool): Whether to double `U(1)_R` grading exponents.
        g_sym (sp.Symbol): Grading variable symbol.
        max_wt (int): Upper bound on expanded Kostant--Weyl numerator terms.

    Returns:
        SeriesResult: Graded Class S Hall--Littlewood index wrapped in a
        `SeriesResult`.

    Raises:
        ValueError: If the TQFT selection vector has a non-positive entry
            (divergent index).
    """
    r_j = spec_j.rs_bourbaki.rank
    r_g = central_g.rs_bourbaki.rank
    alg_j = spec_j.rs_bourbaki.algebra
    alg_g = central_g.rs_bourbaki.algebra
    euler_chi = 2 * g_val - 2 + len(puncs)

    fold_j = _bourbaki_folding_matrix(central_g, spec_j)
    w_reg_j = np.round(
        np.linalg.solve(spec_j.rs_bourbaki.cartan_matrix, np.full(r_j, 2.0))
    ).astype(int)
    omega_tqft = euler_chi * (fold_j.T @ w_reg_j)
    for p_leg in puncs:
        omega_tqft = omega_tqft - (p_leg.fold_mat.T @ p_leg.omega_rho)

    if any(int(w) <= 0 for w in omega_tqft):
        raise ValueError(
            f"Class S surface (J={alg_j}, genus={g_val}) has non-positive "
            f"TQFT selection vector {omega_tqft.tolist()} (divergent index)."
        )

    fug_exprs, var_offsets = _build_multi_leg_fugacities(puncs, refined, g_sym)
    total_vars = len(fug_exprs)
    zero_y = (0,) * total_vars

    k_pe: list[dict[tuple[int, ...], int]] = [{} for _ in range(order_2x + 1)]
    for p_leg, v_off in zip(puncs, var_offsets, strict=True):
        _add_pe_tables(
            k_pe,
            _build_leg_k_pe_coeffs(p_leg, order_2x, v_off, total_vars, False),
        )
    pow_tw = n_tw // 2
    pow_j = (2 - 2 * g_val - n_tw) // 2
    one_mt_pow = pow_tw * r_g + euler_chi * r_j + pow_j * r_j
    if order_2x >= 2 and one_mt_pow != 0:
        k_pe[2][zero_y] = k_pe[2].get(zero_y, 0) - one_mt_pow
    for idx_d in range(order_2x + 1):
        k_pe[idx_d] = {k: v for k, v in k_pe[idx_d].items() if v != 0}
    k_base_ps = PolySeries(k_pe, order=order_2x).pe(order=order_2x)

    sum_coeffs: list[dict[tuple[int, ...], int]] = [
        {} for _ in range(order_2x + 1)
    ]
    chi_memos: list[
        dict[tuple[int, ...], list[tuple[int, tuple[int, ...], int]]]
    ] = [{} for _ in puncs]

    for a_tup in _enumerate_weighted_simplex(omega_tqft.tolist(), order_2x):
        a_arr = np.array(a_tup, dtype=int)
        net_sh = int(np.dot(a_arr, omega_tqft))
        rem_2x = order_2x - net_sh
        term_ps: PolySeries | None = None
        if pow_tw != 0:
            term_ps = _stabilizer_w_power_ps(
                alg_g, a_tup, -pow_tw, rem_2x, total_vars
            )
        if pow_j != 0:
            dyn_j = tuple((fold_j @ a_arr).tolist())
            wj_ps = _stabilizer_w_power_ps(
                alg_j, dyn_j, -pow_j, rem_2x, total_vars
            )
            term_ps = wj_ps if term_ps is None else term_ps * wj_ps

        for idx_l, (p_leg, v_off) in enumerate(
            zip(puncs, var_offsets, strict=True)
        ):
            dyn_i = tuple((p_leg.fold_mat @ a_arr).tolist())
            sh_i = int(np.dot(dyn_i, p_leg.omega_rho))
            psi_i = _eval_shifted_leg_psi_ps(
                p_leg,
                dyn_i,
                sh_i,
                rem_2x,
                v_off,
                total_vars,
                max_wt,
                chi_memos[idx_l],
            )
            term_ps = psi_i if term_ps is None else term_ps * psi_i

        if term_ps is None:
            c_unit = [{} for _ in range(rem_2x + 1)]
            c_unit[0][zero_y] = 1
            term_ps = PolySeries(c_unit, order=rem_2x)

        for d_loc in range(rem_2x + 1):
            b_loc = term_ps.coeffs[d_loc]
            if not b_loc:
                continue
            dst = sum_coeffs[d_loc + net_sh]
            for k_y, v_c in b_loc.items():
                nv = dst.get(k_y, 0) + v_c
                if nv != 0:
                    dst[k_y] = nv
                else:
                    dst.pop(k_y, None)

    for idx_d in range(order_2x + 1):
        sum_coeffs[idx_d] = {
            k: v for k, v in sum_coeffs[idx_d].items() if v != 0
        }
    total_ps = k_base_ps * PolySeries(sum_coeffs, order=order_2x)
    tau_exprs = _polyseries_to_tau_exprs(total_ps, fug_exprs, order_2x)
    return _wrap_2x_series_result(
        tau_exprs,
        fug_exprs,
        g_sym,
        clean_order,
        order_2x,
        double_charge,
        branch="coulomb",
    )


def _resolve_star_quiver_setup(
    central_algebra: str | RootSpace,
    legs: Sequence[Any],
) -> tuple[_AlgebraSpec, _AlgebraSpec, list[_ResolvedPunctureLeg], bool]:
    """Resolve `(spec_gauge, central_hl_g, resolved_legs, is_twisted_a2n)`.

    Args:
        central_algebra (str | RootSpace): Central gauge algebra label or
            `RootSpace` instance.
        legs (Sequence[Any]): Sequence of star-quiver leg specifications.

    Returns:
        tuple[_AlgebraSpec, _AlgebraSpec, list[_ResolvedPunctureLeg], bool]:
        Resolved central gauge specification, Langlands dual Hall--Littlewood
        gluing algebra, resolved leg records, and twisted `A_{2n}` flag.

    Raises:
        ValueError: If `legs` is empty or any leg cannot be resolved against
            `central_algebra`.
    """
    spec_c = _resolve_algebra_spec(central_algebra, False)
    if not legs:
        raise ValueError("legs must contain at least one leg specification.")

    unpacked = [_parse_leg_entry_raw(entry) for entry in legs]
    fam_c = spec_c.classical_family
    rk_c = spec_c.u_rank if spec_c.kind == "U" else spec_c.rs_bourbaki.rank

    # Detect twisted A_{2n} 3d mirror on central USp(2n)
    is_tw_a2n = False
    if fam_c == "C":
        for sp_e, orb_raw, _, _, uspp_h in unpacked:
            if uspp_h:
                is_tw_a2n = True
                break
            if (
                sp_e is not None
                and sp_e.classical_family == "A"
                and sp_e.rs_bourbaki.rank == 2 * rk_c
            ):
                is_tw_a2n = True
                break
            if (
                sp_e is None
                and isinstance(orb_raw, Sequence)
                and not isinstance(orb_raw, (str, bytes))
                and orb_raw
                and all(
                    not isinstance(x, bool) and isinstance(x, numbers.Integral)
                    for x in orb_raw
                )
                and sum(int(x) for x in orb_raw) == 2 * rk_c + 1
                and _try_orbit_in_spec(
                    _resolve_algebra_spec(f"SO({2 * rk_c + 1})", False),
                    orb_raw,
                )
                is None
            ):
                is_tw_a2n = True
                break

    if fam_c == "B":
        central_g = _resolve_algebra_spec(f"USp({2 * rk_c})", False)
    elif fam_c == "C":
        central_g = (
            spec_c
            if is_tw_a2n
            else _resolve_algebra_spec(f"SO({2 * rk_c + 1})", False)
        )
    elif spec_c.kind == "U" and rk_c >= 2:
        central_g = _resolve_algebra_spec(f"SU({rk_c})", False)
    else:
        central_g = spec_c

    res_legs: list[_ResolvedPunctureLeg] = []
    for raw_entry, (sp_e, orb_raw, sp_raw, force_tw, uspp_h) in zip(
        legs, unpacked, strict=True
    ):
        if central_g.kind == "U" and central_g.u_rank == 1:
            orb_u1 = get_nilpotent_orbit("A1", [2])
            res_legs.append(
                _ResolvedPunctureLeg(
                    spec_g=central_g,
                    orb=orb_u1,
                    fold_mat=np.zeros((0, 0), dtype=int),
                    omega_rho=np.zeros(0, dtype=int),
                    omega_reg_eff=np.zeros(0, dtype=int),
                    p_mat=np.zeros((0, 0), dtype=int),
                    is_usp_prime=False,
                )
            )
            continue

        if sp_e is not None:
            leg_sp = (
                _resolve_algebra_spec(f"SU({sp_e.u_rank})", False)
                if (sp_e.kind == "U" and sp_e.u_rank >= 2)
                else sp_e
            )
            is_uspp = uspp_h or (
                is_tw_a2n
                and leg_sp.classical_family == "C"
                and leg_sp.classical_rank == rk_c
            )
            orb_l, _, _ = _resolve_slodowy_orbit(leg_sp, orb_raw, sp_raw)
            assert orb_l is not None
            res_legs.append(
                _make_resolved_puncture_leg(central_g, leg_sp, orb_l, is_uspp)
            )
            continue

        # Auto-resolve leg algebra from central_g and partition/label
        cands_leg: list[tuple[_AlgebraSpec, bool]] = [(central_g, is_tw_a2n)]
        if fam_c == "B":
            cands_leg.append(
                (_resolve_algebra_spec(f"SO({2 * (rk_c + 1)})", False), False)
            )
        elif fam_c == "C":
            if is_tw_a2n:
                cands_leg = [
                    (
                        _resolve_algebra_spec(f"SU({2 * rk_c + 1})", False),
                        False,
                    ),
                    (spec_c, True),
                ]
                if force_tw:
                    cands_leg.reverse()
            else:
                cands_leg.append(
                    (_resolve_algebra_spec(f"SU({2 * rk_c})", False), False)
                )
        elif central_g.rs_bourbaki.algebra == "F4":
            cands_leg.append((_resolve_algebra_spec("E6", False), False))
        elif central_g.rs_bourbaki.algebra == "G2":
            cands_leg.append((_resolve_algebra_spec("D4", False), False))

        matched: tuple[_AlgebraSpec, NilpotentOrbit, bool] | None = None
        for cand_sp, cand_uspp in cands_leg:
            orb_try = _try_orbit_in_spec(cand_sp, orb_raw, sp_raw)
            if orb_try is not None:
                matched = (cand_sp, orb_try, cand_uspp)
                break
        if matched is None:
            raise ValueError(
                f"Could not resolve star-quiver leg {raw_entry!r} for "
                f"central_algebra={central_algebra!r}."
            )
        res_legs.append(
            _make_resolved_puncture_leg(
                central_g, matched[0], matched[1], matched[2]
            )
        )

    return spec_c, central_g, res_legs, is_tw_a2n


def _star_sublattice_accepts(
    spec_c: _AlgebraSpec,
    central_g: _AlgebraSpec,
    a_tup: tuple[int, ...],
    norm_gf: str | None,
    central_quotient: int,
    baryonic_flux: int | bool | None,
) -> bool:
    """Return `True` if Dynkin tuple `a_tup` lies in the central lattice.

    Args:
        spec_c (_AlgebraSpec): Central gauge algebra specification.
        central_g (_AlgebraSpec): Central Hall--Littlewood gluing algebra
            specification.
        a_tup (tuple[int, ...]): Candidate dominant weight in Bourbaki Dynkin
            coordinates.
        norm_gf (str | None): Normalized uppercase central global form label,
            or `None`.
        central_quotient (int): Positive cyclic center quotient order.
        baryonic_flux (int | bool | None): Fixed `N`-ality sector, `True` to
            grade by baryonic fugacity, or `None`.

    Returns:
        bool: `True` if `a_tup` satisfies the global-form and center-quotient
        sublattice constraints.

    Raises:
        ValueError: If `central_quotient` does not divide `N` on an `SU(N)`
            central hub.
    """
    fam_g = central_g.classical_family
    r_g = len(a_tup)
    if norm_gf in ("SPIN", "SC"):
        if fam_g == "D" and r_g >= 2:
            return (a_tup[r_g - 2] + a_tup[r_g - 1]) % 2 == 0
        if fam_g == "B" and r_g >= 1:
            return a_tup[r_g - 1] % 2 == 0
        if fam_g == "C" and spec_c.classical_family == "B" and r_g >= 1:
            return sum((idx + 1) * a_tup[idx] for idx in range(r_g)) % 2 == 0

    if fam_g == "D" and r_g >= 2 and norm_gf in ("O", "O+", "O-"):
        if (a_tup[r_g - 2] + a_tup[r_g - 1]) % 2 != 0:
            return False
        return a_tup[r_g - 2] <= a_tup[r_g - 1]

    if fam_g == "A":
        n_su = r_g + 1
        enforce_nality = (
            norm_gf is not None
            or baryonic_flux is not None
            or central_quotient > 1
        )
        if not enforce_nality or baryonic_flux is True or norm_gf == "PSU":
            return True
        eff_q = central_quotient
        if norm_gf is not None and norm_gf.startswith("SU/Z"):
            eff_q = math.lcm(eff_q, int(norm_gf[4:]))
        if n_su % eff_q != 0:
            raise ValueError(
                f"central_quotient={eff_q} must divide N={n_su} on SU({n_su})."
            )
        mod_d = n_su // eff_q
        b_tgt = (
            int(baryonic_flux)
            if (
                isinstance(baryonic_flux, numbers.Integral)
                and not isinstance(baryonic_flux, bool)
            )
            else 0
        )
        nality = sum((idx + 1) * a_tup[idx] for idx in range(r_g))
        return (nality - b_tgt) % mod_d == 0

    return True


def hilbert_series_star_quiver(
    central_algebra: str | RootSpace,
    legs: Sequence[Any],
    *,
    genus: int = 0,
    extra_fundamentals: int = 0,
    central_antisymmetrics: int = 0,
    free_twisted_hypers: int = 0,
    central_global_form: str | None = None,
    central_quotient: int = 1,
    baryonic_flux: int | bool | None = None,
    order: int | float = 10,
    refined: bool = True,
    double_charge: bool = False,
    grading_var: Any = "t",
    warn: bool = True,
    max_weyl_terms: int = 250_000,
) -> SeriesResult:
    """Compute the Coulomb branch Hilbert series of a 3d star-shaped quiver.

    Glues untwisted and outer-automorphism-twisted `T_rho[G]` legs onto a
    central gauge node via the finite-simplex Hall--Littlewood monopole sum,
    supporting `D_N -> B_{N-1}`, `A_{2r-1} -> C_r`, `E_6 -> F_4`,
    `D_4 -> G_2`, and twisted `A_{2n}` 3d mirrors with fundamental,
    antisymmetric, adjoint, and free twisted hypermultiplets.

    Args:
        central_algebra (str | RootSpace): Central gauge group or Lie algebra.
        legs (Sequence[Any]): Sequence of `T_rho[G]` leg specifications.
        genus (int, optional): Number of adjoint hypermultiplet loops on the
            central gauge node. Defaults to `0`.
        extra_fundamentals (int, optional): Additional fundamental flavors on
            the central gauge node. Defaults to `0`.
        central_antisymmetrics (int, optional): Antisymmetric hypermultiplets
            on the central gauge node. Defaults to `0`.
        free_twisted_hypers (int, optional): Decoupled free twisted
            hypermultiplets. Defaults to `0`.
        central_global_form (str | None, optional): Global form of the central
            gauge group (`"Spin"`, `"SO"`, `"O+"`, `"SU"`, `"PSU"`, etc.).
            Defaults to `None`.
        central_quotient (int, optional): Cyclic center quotient order `k >= 1`
            on central unitary nodes. Defaults to `1`.
        baryonic_flux (int | bool | None, optional): Baryonic flux control on
            central `SU(N)` nodes. Defaults to `None`.
        order (int | float, optional): Conformal-dimension truncation bound
            `Delta <= order`. Defaults to `10`.
        refined (bool, optional): Retain leg and topological fugacities.
            Defaults to `True`.
        double_charge (bool, optional): Double `U(1)_R` exponents. Defaults to
            `False`.
        grading_var (Any, optional): Grading variable name or `sp.Symbol`.
            Defaults to `"t"`.
        warn (bool, optional): Emit diagnostic warnings when applicable.
            Defaults to `True`.
        max_weyl_terms (int, optional): Complexity cap on Kostant--Weyl terms.
            Defaults to `250_000`.

    Returns:
        SeriesResult: Coulomb branch Hilbert series of the star quiver.

    Raises:
        ValueError: If parameters are invalid or the star quiver is `Bad`.
    """
    _ = warn
    for nm_p, val_p, min_v in (
        ("genus", genus, 0),
        ("extra_fundamentals", extra_fundamentals, 0),
        ("central_antisymmetrics", central_antisymmetrics, 0),
        ("free_twisted_hypers", free_twisted_hypers, 0),
        ("central_quotient", central_quotient, 1),
    ):
        if isinstance(val_p, bool) or not isinstance(val_p, numbers.Integral):
            raise TypeError(f"{nm_p} must be an integer, got {val_p!r}.")
        if int(val_p) < min_v:
            raise ValueError(f"{nm_p} must be >= {min_v}, got {val_p}.")

    order_2x, clean_order = _validate_hl_order(order)
    max_wt = _validate_max_weyl_terms(max_weyl_terms)
    g_sym = _coerce_grading_symbol(grading_var)
    if isinstance(legs, (str, bytes)) or not isinstance(legs, Sequence):
        raise TypeError("legs must be a sequence of leg specifications.")

    norm_gf = (
        central_global_form.strip().upper()
        if isinstance(central_global_form, str)
        else None
    )
    if central_global_form is not None and not isinstance(
        central_global_form, str
    ):
        raise TypeError("central_global_form must be a str or None.")

    spec_c, central_g, res_legs, is_tw_a2n = _resolve_star_quiver_setup(
        central_algebra, legs
    )
    return _eval_star_quiver_sum(
        spec_c=spec_c,
        central_g=central_g,
        res_legs=res_legs,
        is_tw_a2n=is_tw_a2n,
        g_val=int(genus),
        f_fund=int(extra_fundamentals),
        f_asym=int(central_antisymmetrics),
        f_free=int(free_twisted_hypers),
        norm_gf=norm_gf,
        c_quot=int(central_quotient),
        b_flux=baryonic_flux,
        clean_order=clean_order,
        order_2x=order_2x,
        refined=refined,
        double_charge=double_charge,
        g_sym=g_sym,
        max_wt=max_wt,
    )


def _extra_matter_omega_and_exact(
    central_g: _AlgebraSpec,
    is_tw_a2n: bool,
    f_fund: int,
    f_asym: int,
) -> tuple[np.ndarray, Any]:
    """Build lower-bound selection vector and exact `2 * Delta_extra(a)`.

    Args:
        central_g (_AlgebraSpec): Central Hall--Littlewood gluing algebra
            specification.
        is_tw_a2n (bool): Whether twisted `A_{2n}` gluing on central `USp(2n)`
            is active.
        f_fund (int): Number of extra fundamental flavors on the central node.
        f_asym (int): Number of rank-2 antisymmetric hypermultiplets on the
            central node.

    Returns:
        tuple[np.ndarray, Any]: Linear lower-bound weight vector and callable
        evaluating exact `2 * Delta_extra(a)` on a Dynkin weight tuple.

    Raises:
        ValueError: If antisymmetric matter is requested on `SO(2N)` or extra
            matter is requested on a non-classical central algebra.
    """
    r_g = central_g.rs_bourbaki.rank
    fam_g = central_g.classical_family
    w_ex = np.zeros(r_g, dtype=int)
    if f_fund == 0 and f_asym == 0:
        return w_ex, lambda _a: 0

    if is_tw_a2n or fam_g == "C":
        for s in range(1, r_g + 1):
            w_ex[s - 1] += 2 * f_fund * s
            w_ex[s - 1] += 2 * f_asym * s * (2 * r_g - 1 - s)
        return w_ex, lambda a: int(np.dot(a, w_ex))

    if fam_g == "B":
        for s in range(1, r_g):
            w_ex[s - 1] += 2 * f_fund * s
            w_ex[s - 1] += 2 * f_asym * s * (2 * r_g - 1 - s)
        w_ex[r_g - 1] += f_fund * r_g + f_asym * r_g * (r_g - 1)
        return w_ex, lambda a: int(np.dot(a, w_ex))

    if fam_g == "D":
        if f_asym > 0:
            raise ValueError(
                "central_antisymmetrics is not supported on SO(2N) star hubs."
            )
        for s in range(1, r_g - 1):
            w_ex[s - 1] += 2 * f_fund * s
        w_ex[r_g - 2] += f_fund * (r_g - 1)
        w_ex[r_g - 1] += f_fund * (r_g - 1)
        return (
            w_ex,
            lambda a: (
                int(np.dot(a, w_ex)) + f_fund * abs(a[r_g - 1] - a[r_g - 2])
            ),
        )

    if fam_g == "A":
        n_su = r_g + 1

        def _exact_a(a_vec: Sequence[int]) -> int:
            """Compute exact `2 * Delta_extra` on Type A central weight.

            Args:
                a_vec (Sequence[int]): Dominant weight in Bourbaki Dynkin
                    coordinates on `SU(N)`.

            Returns:
                int: Exact integer value of `2 * Delta_extra(a_vec)`.
            """
            orth = _bourbaki_dynkin_to_full_orth_weight(
                central_g, tuple(a_vec), 0
            )
            tot_f = Fraction(0)
            if f_fund > 0:
                tot_f += f_fund * sum(abs(x) for x in orth)
            if f_asym > 0:
                for i in range(n_su):
                    for j in range(i + 1, n_su):
                        tot_f += f_asym * abs(orth[i] + orth[j])
            return int(tot_f)

        for k_idx in range(r_g):
            unit_k = [1 if j == k_idx else 0 for j in range(r_g)]
            w_ex[k_idx] = _exact_a(unit_k)
        return w_ex, _exact_a

    raise ValueError(
        "extra_fundamentals / central_antisymmetrics are only supported on "
        f"classical central algebras, got {central_g.rs_bourbaki.algebra!r}."
    )


def _eval_star_quiver_sum(
    *,
    spec_c: _AlgebraSpec,
    central_g: _AlgebraSpec,
    res_legs: Sequence[_ResolvedPunctureLeg],
    is_tw_a2n: bool,
    g_val: int,
    f_fund: int,
    f_asym: int,
    f_free: int,
    norm_gf: str | None,
    c_quot: int,
    b_flux: int | bool | None,
    clean_order: int | float,
    order_2x: int,
    refined: bool,
    double_charge: bool,
    g_sym: sp.Symbol,
    max_wt: int,
) -> SeriesResult:
    """Evaluate the finite-simplex 3d star-quiver Hall--Littlewood sum.

    Args:
        spec_c (_AlgebraSpec): Central gauge algebra specification.
        central_g (_AlgebraSpec): Central Hall--Littlewood gluing algebra
            specification.
        res_legs (Sequence[_ResolvedPunctureLeg]): Resolved star-quiver leg
            records.
        is_tw_a2n (bool): Whether twisted `A_{2n}` gluing on central `USp(2n)`
            is active.
        g_val (int): Number of central adjoint hypermultiplets (`genus >= 0`).
        f_fund (int): Number of extra fundamental flavors on the central node.
        f_asym (int): Number of rank-2 antisymmetric hypermultiplets on the
            central node.
        f_free (int): Number of decoupled free twisted hypermultiplets.
        norm_gf (str | None): Normalized uppercase central global form label,
            or `None`.
        c_quot (int): Positive cyclic center quotient order.
        b_flux (int | bool | None): Fixed `N`-ality sector, `True` to grade by
            baryonic fugacity, or `None`.
        clean_order (int | float): Validated conformal-dimension truncation
            bound.
        order_2x (int): Twice the truncation bound `int(round(2 * order))`.
        refined (bool): Whether to retain leg and baryonic flavor fugacities.
        double_charge (bool): Whether to double `U(1)_R` grading exponents.
        g_sym (sp.Symbol): Grading variable symbol.
        max_wt (int): Upper bound on expanded Kostant--Weyl numerator terms.

    Returns:
        SeriesResult: Graded Coulomb branch Hilbert series of the star quiver.

    Raises:
        ValueError: If the star quiver is bad (non-positive selection vector)
            or violates central quotient divisibility.
    """
    if central_g.kind == "U" and central_g.u_rank == 1:
        pe_u1: list[dict[tuple[int, ...], int]] = [
            {} for _ in range(order_2x + 1)
        ]
        if order_2x >= 1 and f_free > 0:
            pe_u1[1][()] = 2 * f_free
        if order_2x >= 2 and g_val > 0:
            pe_u1[2][()] = 2 * g_val
        ps_u1 = PolySeries(pe_u1, order=order_2x).pe(order=order_2x)
        return _wrap_2x_series_result(
            _polyseries_to_tau_exprs(ps_u1, [], order_2x),
            [],
            g_sym,
            clean_order,
            order_2x,
            double_charge,
            branch="coulomb",
        )

    r_g = central_g.rs_bourbaki.rank
    alg_g = central_g.rs_bourbaki.algebra
    w_reg_g = np.round(
        np.linalg.solve(central_g.rs_bourbaki.cartan_matrix, np.full(r_g, 2.0))
    ).astype(int)
    if is_tw_a2n:
        w_vec_c = w_reg_g + np.arange(1, r_g + 1, dtype=int)
    else:
        w_vec_c = w_reg_g

    w_extra_lb, exact_extra_fn = _extra_matter_omega_and_exact(
        central_g, is_tw_a2n, f_fund, f_asym
    )
    omega_star = (2 * g_val - 2) * w_vec_c + w_extra_lb
    for leg in res_legs:
        omega_star = omega_star + (
            leg.fold_mat.T @ (leg.omega_reg_eff - leg.omega_rho)
        )

    if any(int(w) <= 0 for w in omega_star):
        raise ValueError(
            f"Star quiver (central={alg_g}, genus={g_val}) is 'Bad' with "
            f"non-positive selection vector {omega_star.tolist()}."
        )

    fug_exprs, var_offsets = _build_multi_leg_fugacities(
        res_legs, refined, g_sym
    )
    b_idx: int | None = None
    if b_flux is True and central_g.classical_family == "A" and refined:
        b_idx = len(fug_exprs)
        fug_exprs.append(sp.Symbol("b", positive=True))
    total_vars = len(fug_exprs)
    zero_y = (0,) * total_vars

    k_pe: list[dict[tuple[int, ...], int]] = [{} for _ in range(order_2x + 1)]
    for leg, v_off in zip(res_legs, var_offsets, strict=True):
        _add_pe_tables(
            k_pe,
            _build_leg_k_pe_coeffs(leg, order_2x, v_off, total_vars, True),
        )
    if order_2x >= 2:
        k_pe[2][zero_y] = k_pe[2].get(zero_y, 0) + r_g
    if g_val > 0 and order_2x >= 2:
        k_pe[2][zero_y] = k_pe[2].get(zero_y, 0) + 2 * g_val * r_g
    if f_free > 0 and order_2x >= 1:
        k_pe[1][zero_y] = k_pe[1].get(zero_y, 0) + 2 * f_free
    for idx_d in range(order_2x + 1):
        k_pe[idx_d] = {k: v for k, v in k_pe[idx_d].items() if v != 0}
    k_base_ps = PolySeries(k_pe, order=order_2x).pe(order=order_2x)

    sum_coeffs: list[dict[tuple[int, ...], int]] = [
        {} for _ in range(order_2x + 1)
    ]
    chi_memos: list[
        dict[tuple[int, ...], list[tuple[int, tuple[int, ...], int]]]
    ] = [{} for _ in res_legs]

    for a_tup in _enumerate_weighted_simplex(omega_star.tolist(), order_2x):
        if not _star_sublattice_accepts(
            spec_c, central_g, a_tup, norm_gf, c_quot, b_flux
        ):
            continue
        a_arr = np.array(a_tup, dtype=int)
        extra_d2 = int(exact_extra_fn(a_tup))
        net_sh = (
            int((2 * g_val - 2) * np.dot(a_arr, w_vec_c))
            + extra_d2
            + sum(
                int(
                    np.dot(
                        leg.fold_mat @ a_arr, leg.omega_reg_eff - leg.omega_rho
                    )
                )
                for leg in res_legs
            )
        )
        if net_sh > order_2x:
            continue
        rem_2x = order_2x - net_sh
        term_ps = _stabilizer_w_power_ps(alg_g, a_tup, -1, rem_2x, total_vars)
        if g_val > 0:
            w_adj = _stabilizer_w_power_ps(
                alg_g, a_tup, 2 * g_val, rem_2x, total_vars
            )
            term_ps = term_ps * w_adj
        for idx_l, (leg, v_off) in enumerate(
            zip(res_legs, var_offsets, strict=True)
        ):
            dyn_i = tuple((leg.fold_mat @ a_arr).tolist())
            sh_i = int(np.dot(dyn_i, leg.omega_rho))
            psi_i = _eval_shifted_leg_psi_ps(
                leg,
                dyn_i,
                sh_i,
                rem_2x,
                v_off,
                total_vars,
                max_wt,
                chi_memos[idx_l],
            )
            term_ps = term_ps * psi_i

        b_exp = (
            sum((idx + 1) * a_tup[idx] for idx in range(r_g))
            if b_idx is not None
            else 0
        )
        for d_loc in range(rem_2x + 1):
            b_loc = term_ps.coeffs[d_loc]
            if not b_loc:
                continue
            dst = sum_coeffs[d_loc + net_sh]
            for k_y, v_c in b_loc.items():
                if b_idx is not None and b_exp != 0:
                    ky_list = list(k_y)
                    ky_list[b_idx] += b_exp
                    eff_ky = tuple(ky_list)
                else:
                    eff_ky = k_y
                nv = dst.get(eff_ky, 0) + v_c
                if nv != 0:
                    dst[eff_ky] = nv
                else:
                    dst.pop(eff_ky, None)

    for idx_d in range(order_2x + 1):
        sum_coeffs[idx_d] = {
            k: v for k, v in sum_coeffs[idx_d].items() if v != 0
        }
    total_ps = k_base_ps * PolySeries(sum_coeffs, order=order_2x)
    tau_exprs = _polyseries_to_tau_exprs(total_ps, fug_exprs, order_2x)
    return _wrap_2x_series_result(
        tau_exprs,
        fug_exprs,
        g_sym,
        clean_order,
        order_2x,
        double_charge,
        branch="coulomb",
    )


_HL_SYNTH_STRIDE = 64


class _HLTailSpec(NamedTuple):
    """Validated metadata for a recognized `T_rho[G]` linear tail branch.

    Attributes:
        family (str): `"SU"`, `"SO_even"`, `"USp"`, or `"SO_odd"`.
        hl_algebra (str): Dual Hall--Littlewood root system (`"A{N-1}"`,
            `"D{N}"`, `"B{N}"`, `"C{N}"`, or `"U(1)"`).
        head_dim (int): Defining matrix dimension of the attachment head
            (`N` for `"SU"`, `2N` for `"SO_even"`/`"USp"`, `2N+1` for
            `"SO_odd"`).
        rho (tuple[int, ...]): Non-increasing partition `rho` of `G`.
        path_head_to_leaf (tuple[int, ...]): Ordered interior gauge node IDs
            `(u_1, ..., u_L)` from head neighbor `u_1` to leaf `u_L`.
        is_bad (bool): Whether any interior gauge node in the tail is `Bad`
            (`excess < 0`).
        centralizer_rank (int): Rank of the commutant topological algebra
            `G_rho`.
        interior_rank_sum (int): Sum of `nd.rank` over `u in
            path_head_to_leaf`.
    """

    family: str
    hl_algebra: str
    head_dim: int
    rho: tuple[int, ...]
    path_head_to_leaf: tuple[int, ...]
    is_bad: bool
    centralizer_rank: int
    interior_rank_sum: int


def _hl_synthetic_fugacity_key(head_node: int, cartan_idx: int) -> int:
    """Encode an orthosymplectic HL Cartan fugacity into a negative `zkey` ID.

    Args:
        head_node (int): Non-negative head gauge node ID `u_1 >= 0`.
        cartan_idx (int): Zero-based Cartan index `0 <= cartan_idx < 63`.

    Returns:
        int: Negative synthetic key disjoint from gauge node indices.

    Raises:
        ValueError: If `head_node < 0` or `cartan_idx` is out of range.
    """
    h_i = int(head_node)
    c_i = int(cartan_idx)
    if h_i < 0 or c_i < 0 or c_i >= _HL_SYNTH_STRIDE - 1:
        raise ValueError(
            f"Invalid synthetic fugacity coordinates "
            f"(head_node={h_i}, cartan_idx={c_i})."
        )
    return -((h_i + 1) * _HL_SYNTH_STRIDE + c_i + 1)


def _decode_hl_synthetic_fugacity_key(key: int) -> tuple[int, int]:
    """Decode a negative synthetic `zkey` ID back to `(head_node, cartan_idx)`.

    Args:
        key (int): Negative synthetic key produced by
            `_hl_synthetic_fugacity_key`.

    Returns:
        tuple[int, int]: Pair `(head_node, cartan_idx)`.

    Raises:
        ValueError: If `key >= 0` or malformed.
    """
    k_i = int(key)
    if k_i >= 0:
        raise ValueError(f"Synthetic HL fugacity key must be < 0, got {k_i}.")
    pos = -k_i - 1
    head_node = (pos // _HL_SYNTH_STRIDE) - 1
    cartan_idx = pos % _HL_SYNTH_STRIDE
    if head_node < 0:
        raise ValueError(f"Malformed synthetic HL fugacity key {k_i}.")
    return head_node, cartan_idx


def _hl_fugacity_symbol_name(
    head_node: int, cartan_idx: int, total_rank: int
) -> str:
    """Build canonical symbol name for an orthosymplectic HL tail fugacity.

    Args:
        head_node (int): Non-negative head gauge node ID `u_1 >= 0`.
        cartan_idx (int): Zero-based Cartan index `0 <= cartan_idx <
            total_rank`.
        total_rank (int): Total Cartan rank `rk(G_rho) >= 1` on the tail.

    Returns:
        str: `"x{head_node}"` if `total_rank == 1` else
        `"x{head_node}_{cartan_idx + 1}"`.
    """
    if int(total_rank) == 1:
        return f"x{int(head_node)}"
    return f"x{int(head_node)}_{int(cartan_idx) + 1}"


def _should_collapse_hl_tail(
    spec: _HLTailSpec,
    method: str,
    *,
    is_refined: bool = False,
    omega_only: bool = False,
) -> bool:
    """Decide whether a recognized `T_rho[G]` tail should use HL evaluation.

    Args:
        spec (_HLTailSpec): Recognized tail specification.
        method (str): `"auto"`, `"monopole"`, or `"hall_littlewood"`.
        is_refined (bool, optional): Whether topological refinement is active.
            Defaults to `False`.
        omega_only (bool, optional): Whether refinement is discrete `"w"`-only.
            Defaults to `False`.

    Returns:
        bool: `True` if the tail should collapse via Hall--Littlewood tables.

    Raises:
        ValueError: If `method` is not in
            `("auto", "monopole", "hall_littlewood")`.
    """
    if not isinstance(method, str) or method not in (
        "auto",
        "monopole",
        "hall_littlewood",
    ):
        raise ValueError(
            "method must be 'auto', 'monopole', or 'hall_littlewood', "
            f"got {method!r}."
        )
    if method == "monopole":
        return False
    if method == "hall_littlewood":
        return True
    if spec.is_bad:
        return True
    if (
        is_refined
        and not omega_only
        and spec.family != "SU"
        and spec.centralizer_rank > 0
    ):
        return True
    return len(spec.path_head_to_leaf) >= 3 and spec.interior_rank_sum >= 6


def _is_standard_hl_tail_edge(
    edata: Mapping[str, Any], is_unitary: bool
) -> bool:
    """Return `True` if `edata` is a single unit-charge bifundamental edge.

    Args:
        edata (Mapping[str, Any]): Graph edge attribute dictionary.
        is_unitary (bool): If `True`, checks unitary full-bifundamental
            conventions; if `False`, checks orthosymplectic half-hyper
            conventions.

    Returns:
        bool: `True` if `edata` represents a single unit-charge standard
        bifundamental link.
    """
    matter = edata.get("matter")
    if is_unitary:
        if matter not in (None, "full", "bifundamental"):
            return False
    else:
        if matter not in (None, "half"):
            return False
    reps = edata.get("reps")
    if reps is not None and tuple(reps) != ("fundamental", "fundamental"):
        return False
    raw_w = edata.get("weight", 1)
    if isinstance(raw_w, numbers.Integral) and not isinstance(raw_w, bool):
        return int(raw_w) == 1
    if isinstance(raw_w, tuple):
        if len(raw_w) == 3 and all(
            isinstance(x, numbers.Integral) and not isinstance(x, bool)
            for x in raw_w
        ):
            return (
                int(raw_w[0]) == 1
                and abs(int(raw_w[1])) == 1
                and abs(int(raw_w[2])) == 1
            )
        if len(raw_w) == 1 and isinstance(raw_w[0], tuple):
            return _is_standard_hl_tail_edge({"weight": raw_w[0]}, is_unitary)
    return False


def _recognize_hl_tail(
    quiver: Any,
    branch_nodes: Any,
    cut_vertex: int,
    *,
    shift_mask: Any = None,
    coset_map: Mapping[int, int] | None = None,
    cc_nodes: Any = None,
    constrained_nodes: Any = None,
    decoupling_nodes: Any = None,
    baryonic_nodes: Any = None,
) -> _HLTailSpec | None:
    """Recognize a strict zero-false-positive `T_rho[G]` linear tail branch.

    Args:
        quiver (Any): Parent `Quiver` or namespace with `.graph`.
        branch_nodes (Collection[int]): Candidate branch vertex set.
        cut_vertex (int): Attachment pivot node ID (`cv`).
        shift_mask (Collection[int] | None, optional): Active half-integer
            flux shift node set. Defaults to `None`.
        coset_map (Mapping[int, int] | None, optional): Fractional coset
            residue mapping. Defaults to `None`.
        cc_nodes (Collection[int] | None, optional): Charge-conjugated nodes.
            Defaults to `None`.
        constrained_nodes (Collection[int] | None, optional): Nodes subject to
            explicit lattice constraints. Defaults to `None`.
        decoupling_nodes (Any, optional): Explicit `U(1)` decoupling node(s).
            Defaults to `None`.
        baryonic_nodes (Collection[int] | None, optional): Nodes carrying
            baryonic flux constraints or fugacities. Defaults to `None`.

    Returns:
        _HLTailSpec | None: Validated `_HLTailSpec` if `branch_nodes` is an
        exact `T_rho[G]` tail attached to `cut_vertex`, else `None`.
    """
    graph = getattr(quiver, "graph", None)
    if graph is None or cut_vertex not in graph:
        return None
    v_int = set(branch_nodes) - {cut_vertex}
    if not v_int:
        return None

    hyperedges = getattr(quiver, "hyperedges", None) or graph.graph.get(
        "hyperedges", ()
    )
    for he in hyperedges:
        if int(he.get("multiplicity", 1)) > 0 and (
            set(he.get("nodes", ())) & v_int
        ):
            return None

    for excl in (cc_nodes, constrained_nodes, baryonic_nodes):
        if excl and (set(excl) & v_int):
            return None
    if (
        isinstance(decoupling_nodes, numbers.Integral)
        and not isinstance(decoupling_nodes, bool)
        and int(decoupling_nodes) in v_int
    ):
        return None
    if (
        decoupling_nodes is not None
        and not isinstance(
            decoupling_nodes, (bool, numbers.Integral, str, bytes)
        )
        and (set(decoupling_nodes) & v_int)
    ):
        return None

    allowed_scope = v_int | {cut_vertex}
    for u in v_int:
        if u not in graph or graph.has_edge(u, u):
            return None
        nd_u = graph.nodes[u]["data"]
        gf_u_chk = getattr(nd_u, "global_form", None)
        dt_u_chk = getattr(nd_u, "discrete_theta", None)
        dt_ok = dt_u_chk is None or (
            getattr(nd_u, "algebra", "") == "SO"
            and (
                (gf_u_chk in ("O", "O+") and dt_u_chk == "+")
                or (gf_u_chk == "O-" and dt_u_chk == "-")
            )
        )
        if (
            getattr(nd_u, "is_flavor", False)
            or not dt_ok
            or getattr(nd_u, "coulomb_quotient", None) is not None
        ):
            return None
        if any(nbr not in allowed_scope for nbr in graph.neighbors(u)):
            return None

    cv_nbrs = [w for w in graph.neighbors(cut_vertex) if w in v_int]
    if len(cv_nbrs) != 1:
        return None
    path: list[int] = []
    prev = cut_vertex
    cur = cv_nbrs[0]
    while True:
        path.append(cur)
        nxt = [w for w in graph.neighbors(cur) if w in v_int and w != prev]
        if len(nxt) > 1:
            return None
        if not nxt:
            break
        prev = cur
        cur = nxt[0]
    if len(path) != len(v_int):
        return None

    cv_nd = graph.nodes[cut_vertex]["data"]
    cv_alg = getattr(cv_nd, "algebra", "U")
    is_unitary = cv_alg in ("U", "SU")
    if not is_unitary and cv_alg not in ("SO", "USp"):
        return None

    prev_e = cut_vertex
    for cur_e in path:
        if not _is_standard_hl_tail_edge(
            graph.edges[prev_e, cur_e], is_unitary
        ):
            return None
        prev_e = cur_e

    if is_unitary:
        from ....generation.t_rho_sigma import _t_su_ranks

        if shift_mask and (set(shift_mask) & allowed_scope):
            return None
        if coset_map is not None and any(
            coset_map.get(u, 0) != 0 for u in allowed_scope
        ):
            return None
        n_head = int(cv_nd.rank)
        if n_head < 2:
            return None
        rks: list[int] = []
        for u in path:
            nd_u = graph.nodes[u]["data"]
            if (
                getattr(nd_u, "algebra", "U") != "U"
                or getattr(nd_u, "global_form", None) is not None
            ):
                return None
            rks.append(int(nd_u.rank))
        prev_r = n_head
        diffs: list[int] = []
        for rk_u in rks:
            if rk_u <= 0 or rk_u >= prev_r:
                return None
            diffs.append(prev_r - rk_u)
            prev_r = rk_u
        diffs.append(prev_r)
        rho_su = tuple(sorted(diffs, reverse=True))
        exp_su = [g_r for g_r, _ in _t_su_ranks(list(rho_su), [1] * n_head)]
        if list(reversed(rks)) != exp_su:
            return None
        return _HLTailSpec(
            family="SU",
            hl_algebra=f"A{n_head - 1}",
            head_dim=n_head,
            rho=rho_su,
            path_head_to_leaf=tuple(path),
            is_bad=False,
            centralizer_rank=len(rho_su) - 1,
            interior_rank_sum=sum(rks),
        )

    return _recognize_orthosymplectic_hl_tail(
        graph=graph,
        cut_vertex=cut_vertex,
        cv_nd=cv_nd,
        cv_alg=cv_alg,
        path=path,
        shift_mask=shift_mask,
        coset_map=coset_map,
    )


def _recognize_orthosymplectic_hl_tail(
    *,
    graph: Any,
    cut_vertex: int,
    cv_nd: Any,
    cv_alg: str,
    path: list[int],
    shift_mask: Any,
    coset_map: Mapping[int, int] | None,
) -> _HLTailSpec | None:
    """Validate and invert an orthosymplectic `T_rho[G]` linear tail branch.

    Args:
        graph (Any): Parent quiver NetworkX graph.
        cut_vertex (int): Attachment pivot node ID (`cv`).
        cv_nd (Any): Node metadata object at `cut_vertex`.
        cv_alg (str): Gauge algebra label (`"SO"` or `"USp"`) at `cut_vertex`.
        path (list[int]): Ordered linear tail node IDs from head to leaf.
        shift_mask (Any): Optional half-integer flux shift node collection.
        coset_map (Mapping[int, int] | None): Optional fractional coset residue
            map per node.

    Returns:
        _HLTailSpec | None: Recognized orthosymplectic tail specification, or
        `None` if the branch is not an exact `T_rho[G]` tail.
    """
    from ....analysis import _invert_orthosymplectic_leg_partition

    head_dim = int(getattr(cv_nd, "N", 2 * cv_nd.rank))
    if cv_alg == "SO" and head_dim >= 4 and head_dim % 2 == 0:
        family = "SO_even"
        hl_alg = f"D{head_dim // 2}"
        center_eps = 0
    elif cv_alg == "USp" and head_dim >= 2 and head_dim % 2 == 0:
        family = "USp"
        hl_alg = "B1" if head_dim == 2 else f"B{head_dim // 2}"
        center_eps = 0
    elif cv_alg == "SO" and head_dim >= 3 and head_dim % 2 == 1:
        family = "SO_odd"
        hl_alg = "C1" if head_dim == 3 else f"C{head_dim // 2}"
        center_eps = 1
    else:
        return None

    if shift_mask is not None:
        sm_set = set(shift_mask)
        cv_in = cut_vertex in sm_set
        if cv_in and family == "SO_odd":
            return None
        if any((u in sm_set) != cv_in for u in path):
            return None

    if coset_map is not None:
        cv_res = int(coset_map.get(cut_vertex, 0))
        if cv_res != 0 and family == "SO_odd":
            return None
        if any(int(coset_map.get(u, 0)) != cv_res for u in path):
            return None

    seq_os: list[tuple[str, int]] = []
    rks: list[int] = []
    nds: list[Any] = []
    for u in path:
        nd_u = graph.nodes[u]["data"]
        alg_u = getattr(nd_u, "algebra", "")
        if alg_u not in ("SO", "USp"):
            return None
        dim_u = int(getattr(nd_u, "N", 2 * nd_u.rank))
        seq_os.append((alg_u, dim_u))
        rks.append(int(nd_u.rank))
        nds.append(nd_u)

    try:
        rho_list = _invert_orthosymplectic_leg_partition(
            cv_alg, head_dim, center_eps, seq_os, allow_usp_prime=False
        )
    except ValueError:
        return None
    rho = tuple(int(x) for x in rho_list)

    is_bad = False
    n_len = len(seq_os)
    for idx, (alg_u, dim_u) in enumerate(seq_os):
        d_prev = head_dim if idx == 0 else seq_os[idx - 1][1]
        d_next = 0 if idx == n_len - 1 else seq_os[idx + 1][1]
        if alg_u == "USp":
            if d_prev + d_next < 2 * dim_u + 2:
                is_bad = True
        elif dim_u >= 2 and d_prev + d_next < 2 * dim_u - 2:
            is_bad = True

    for nd_u, (alg_u, dim_u) in zip(nds, seq_os, strict=True):
        gf_u = getattr(nd_u, "global_form", None)
        if not is_bad:
            if gf_u is not None:
                return None
        elif family == "SO_odd" and alg_u == "SO" and dim_u % 2 == 1:
            if gf_u not in (None, "SO", "O", "O+", "O-"):
                return None
        elif gf_u is not None:
            return None

    c_rank = sum(m_l // 2 for m_l in collections.Counter(rho).values())
    return _HLTailSpec(
        family=family,
        hl_algebra=hl_alg,
        head_dim=head_dim,
        rho=rho,
        path_head_to_leaf=tuple(path),
        is_bad=is_bad,
        centralizer_rank=c_rank,
        interior_rank_sum=sum(rks),
    )


def _y_vec_to_zkey(
    y_vec: tuple[int, ...],
    slot_keys_and_scales: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    """Convert an internal `y_vec` exponent tuple into a sorted `zkey` tuple.

    Args:
        y_vec (tuple[int, ...]): Packed flavor-variable exponent tuple.
        slot_keys_and_scales (Sequence[tuple[int, int]]): Sequence of
            `(zkey_id, integer_scale)` pairs aligned with `y_vec`.

    Returns:
        tuple[tuple[int, int], ...]: Canonical sorted sparse `(zkey_id, power)`
        tuple omitting zero exponents.
    """
    if not y_vec:
        return ()
    acc: dict[int, int] = {}
    for exp_v, (k_id, sc_v) in zip(y_vec, slot_keys_and_scales, strict=True):
        if exp_v != 0:
            acc[k_id] = acc.get(k_id, 0) + exp_v * sc_v
    return tuple(sorted((k_id, nf) for k_id, nf in acc.items() if nf != 0))


def _eval_hl_branch_unitary(
    spec: _HLTailSpec,
    cv_fluxes: Sequence[Sequence[Any]],
    order_2x: int,
    *,
    is_refined: bool,
    pack_set: Any,
    f_scale: int,
    c_len: int,
    node_rep_map: Mapping[int, int] | None,
    sh_list: Sequence[int],
    max_cv_sh: int,
    b_off: int,
) -> Any:
    """Evaluate Mode A branch table on a unitary `T_rho[SU(N)]` tail.

    Args:
        spec (_HLTailSpec): Recognized unitary `T_rho[SU(N)]` tail
            specification.
        cv_fluxes (Sequence[Sequence[Any]]): Boundary magnetic flux tuples at
            the attachment pivot node.
        order_2x (int): Scaled global `2 * Delta` truncation bound.
        is_refined (bool): Whether topological fugacity refinement is active.
        pack_set (Any): Optional set of active refined node keys, or `None` for
            all nodes.
        f_scale (int): Integer flux denominator scale (`1` or `2`).
        c_len (int): Cyclic quotient degree multiplier (`>= 1`).
        node_rep_map (Mapping[int, int] | None): Optional folded node
            representative mapping.
        sh_list (Sequence[int]): Per-boundary-flux degree budget shifts.
        max_cv_sh (int): Maximum boundary degree shift across `cv_fluxes`.
        b_off (int): Non-negative array offset for unrefined DP buckets.

    Returns:
        Any: Dense 2D `np.ndarray` when unrefined, or 1D object `np.ndarray` of
        sparse `{deg_sc: {zkey: coeff}}` dictionaries when refined.
    """
    n_head = spec.head_dim
    r_a = n_head - 1
    path = spec.path_head_to_leaf
    n_cv = len(cv_fluxes)
    global_sub_max = max(0, (order_2x + max_cv_sh) // c_len)

    slot_ks: list[tuple[int, int]] = []
    active_pos_to_slot: dict[int, int] = {}
    if is_refined:
        for pos_j, u_node in enumerate(path):
            rep_u = (
                int(node_rep_map.get(u_node, u_node))
                if node_rep_map is not None
                else int(u_node)
            )
            is_act = (
                pack_set is None or (u_node in pack_set) or (rep_u in pack_set)
            )
            if is_act:
                active_pos_to_slot[pos_j] = len(slot_ks)
                slot_ks.append((rep_u, f_scale * c_len))
    num_y = len(slot_ks)
    zero_y = (0,) * num_y

    var_monos: list[tuple[int, tuple[int, ...]]] = []
    for b_idx, d_b in enumerate(spec.rho, 1):
        if num_y > 0:
            yb_list = [0] * num_y
            for j_prev in range(b_idx - 1):
                sl = active_pos_to_slot.get(j_prev)
                if sl is not None:
                    yb_list[sl] = 1
            y_b = tuple(yb_list)
        else:
            y_b = ()
        for c_i in range(1, d_b + 1):
            var_monos.append((d_b + 1 - 2 * c_i, y_b))
    var_monos_t = tuple(var_monos)
    sum_y = (
        tuple(
            sum(var_monos_t[p][1][s] for p in range(n_head))
            for s in range(num_y)
        )
        if num_y > 0
        else ()
    )

    orb_u = get_nilpotent_orbit(f"A{r_a}", list(spec.rho))
    cart_a = RootSpace(f"A{r_a}").cartan_matrix
    omega_rho = np.round(
        np.linalg.solve(cart_a, np.array(orb_u.weighted_dynkin, dtype=float))
    ).astype(int)

    min_tau_u: dict[
        tuple[int, ...], tuple[tuple[int, ...], int, int]
    ] = {}
    prep_u: list[tuple[tuple[int, ...], int, int, int, int] | None] = []
    max_pref_cap = 0
    max_zero_cap = 0
    for f_i, m_cv in enumerate(cv_fluxes):
        max_need = order_2x + sh_list[f_i]
        if max_need < 0:
            prep_u.append(None)
            continue
        sub_cap = min(global_sub_max, max_need // c_len)
        m_ints = [
            int((_parse_exact_half_int(v, "cv_flux") / f_scale).numerator)
            for v in m_cv
        ]
        m_n = m_ints[-1]
        lam = tuple(x - m_n for x in m_ints)
        if all(x == 0 for x in lam):
            max_zero_cap = max(max_zero_cap, sub_cap)
            prep_u.append((lam, m_n, max_need, 0, sub_cap))
            continue
        mt_u = min_tau_u.get(lam)
        if mt_u is None:
            dyn_a = tuple(lam[i] - lam[i + 1] for i in range(r_a))
            delta_m = sum(
                (n_head + 1 - 2 * (j + 1)) * lam[j] for j in range(n_head)
            )
            min_tau = delta_m - sum(
                dyn_a[r_a - 1 - i] * int(omega_rho[i]) for i in range(r_a)
            )
            mt_u = (dyn_a, delta_m, min_tau)
            min_tau_u[lam] = mt_u
        else:
            _, _, min_tau = mt_u
        if min_tau > sub_cap:
            prep_u.append(None)
            continue
        floor_d = max(0, min_tau)
        rem_cap = sub_cap - floor_d
        max_pref_cap = max(max_pref_cap, rem_cap)
        prep_u.append((lam, m_n, max_need, floor_d, rem_cap))

    pe_cap = max(0, max_pref_cap, max_zero_cap)
    p_ord = max(0, max_pref_cap)
    z_ord = max(0, max_zero_cap)

    pe_c: list[dict[tuple[int, ...], int]] = [
        {} for _ in range(pe_cap + 1)
    ]
    for p_i in range(n_head):
        tp, yp = var_monos_t[p_i]
        for q_i in range(n_head):
            if p_i == q_i:
                continue
            tq, yq = var_monos_t[q_i]
            gr = tp - tq
            yd = tuple(yp[s] - yq[s] for s in range(num_y)) if num_y > 0 else ()
            if 1 <= gr + 2 <= pe_cap:
                pe_c[gr + 2][yd] = pe_c[gr + 2].get(yd, 0) + 1
            if 1 <= gr <= pe_cap:
                pe_c[gr][yd] = pe_c[gr].get(yd, 0) - 1
    for idx_d in range(pe_cap + 1):
        pe_c[idx_d] = {k: v for k, v in pe_c[idx_d].items() if v != 0}
    pref_in = pe_c[: p_ord + 1]
    pref_full = (
        PolySeries(pref_in, order=p_ord).pe(order=p_ord)
        if any(pref_in)
        else PolySeries(
            [{zero_y: 1}] + [{} for _ in range(p_ord)], order=p_ord
        )
    )

    pe_z = [dict(pe_c[idx_d]) for idx_d in range(z_ord + 1)]
    if z_ord >= 2 and r_a > 0:
        pe_z[2][zero_y] = pe_z[2].get(zero_y, 0) + r_a
    for cd in range(2, n_head + 1):
        if 2 * cd <= z_ord:
            pe_z[2 * cd][zero_y] = pe_z[2 * cd].get(zero_y, 0) - 1
    for idx_d in range(z_ord + 1):
        pe_z[idx_d] = {k: v for k, v in pe_z[idx_d].items() if v != 0}
    zero_ps = (
        PolySeries(pe_z, order=z_ord).pe(order=z_ord)
        if any(pe_z)
        else PolySeries(
            [{zero_y: 1}] + [{} for _ in range(z_ord)], order=z_ord
        )
    )

    lam_cache: dict[tuple[tuple[int, ...], int], PolySeries] = {}

    def _eval_lam(
        lam: tuple[int, ...], floor_d: int, rem_cap: int
    ) -> PolySeries:
        """Evaluate shifted `(1 - t)**(N - 1) K_rho Psi_lam` up to `rem_cap`.

        Args:
            lam (tuple[int, ...]): Zero-shifted dominant `U(N)` partition
                tuple.
            floor_d (int): Lower-bound `tau`-degree shift stripped from the
                series.
            rem_cap (int): Remaining shifted `tau`-degree truncation cap.

        Returns:
            PolySeries: Shifted truncated unitary Hall--Littlewood series.
        """
        if all(x == 0 for x in lam):
            return PolySeries(zero_ps.coeffs[: rem_cap + 1], order=rem_cap)
        key_l = (lam, rem_cap)
        if key_l in lam_cache:
            return lam_cache[key_l]
        dyn_a, delta_m, min_tau = min_tau_u[lam]
        sub_cap = floor_d + rem_cap
        p_raw = _macdonald_gt_monomials(lam, var_monos_t, sub_cap - delta_m)
        max_t_w = max(0, (sub_cap - min_tau) // 2)
        wn = _stabilizer_poincare_coeffs(f"A{r_a}", dyn_a, max_t_w)
        psi_sh: list[dict[tuple[int, ...], int]] = [
            {} for _ in range(rem_cap + 1)
        ]
        for tau_p, ymap in p_raw.items():
            for jt, w_val in enumerate(wn):
                if w_val == 0:
                    continue
                sh_d = delta_m + tau_p + 2 * jt - floor_d
                if 0 <= sh_d <= rem_cap:
                    dst = psi_sh[sh_d]
                    for yk, cv in ymap.items():
                        dst[yk] = dst.get(yk, 0) + w_val * cv
        for idx_d in range(rem_cap + 1):
            psi_sh[idx_d] = {k: v for k, v in psi_sh[idx_d].items() if v != 0}
        pref_tr = PolySeries(pref_full.coeffs[: rem_cap + 1], order=rem_cap)
        res_ps = pref_tr * PolySeries(psi_sh, order=rem_cap)
        lam_cache[key_l] = res_ps
        return res_ps

    if not is_refined:
        arr_sz = order_2x + max_cv_sh + b_off + 1
        rows: list[dict[int, int]] = [{} for _ in range(n_cv)]
        max_abs = 0
        for f_i, p_item in enumerate(prep_u):
            if p_item is None:
                continue
            lam, _, _, floor_d, rem_cap = p_item
            ps_l = _eval_lam(lam, floor_d, rem_cap)
            row_d: dict[int, int] = {}
            for r_d in range(rem_cap + 1):
                c_v = ps_l.coeffs[r_d].get((), 0)
                if c_v != 0:
                    d2_s = floor_d + r_d
                    idx = b_off + c_len * d2_s
                    if 0 <= idx < arr_sz:
                        row_d[idx] = c_v
                        if abs(c_v) > max_abs:
                            max_abs = abs(c_v)
            rows[f_i] = row_d
        dt: Any = object if max_abs > np.iinfo(np.int64).max else np.int64
        out_2d = np.zeros((n_cv, arr_sz), dtype=dt)
        for f_i, row_d in enumerate(rows):
            for idx, c_v in row_d.items():
                out_2d[f_i, idx] = c_v
        return out_2d

    out_obj = np.empty(n_cv, dtype=object)
    for f_i, p_item in enumerate(prep_u):
        if p_item is None:
            out_obj[f_i] = {}
            continue
        lam, m_n, max_need, floor_d, rem_cap = p_item
        ps_l = _eval_lam(lam, floor_d, rem_cap)
        f_dict: dict[int, dict[tuple[tuple[int, int], ...], int]] = {}
        for r_d in range(rem_cap + 1):
            b_s = ps_l.coeffs[r_d]
            if not b_s:
                continue
            d2_s = floor_d + r_d
            deg_sc = c_len * d2_s
            if deg_sc > max_need:
                continue
            inner_z: dict[tuple[tuple[int, int], ...], int] = {}
            for yk, c_v in b_s.items():
                if c_v == 0:
                    continue
                if num_y > 0 and m_n != 0:
                    y_sh = tuple(yk[s] + m_n * sum_y[s] for s in range(num_y))
                else:
                    y_sh = yk
                zk = _y_vec_to_zkey(y_sh, slot_ks)
                nv = inner_z.get(zk, 0) + c_v
                if nv != 0:
                    inner_z[zk] = nv
                else:
                    inner_z.pop(zk, None)
            if inner_z:
                f_dict[deg_sc] = inner_z
        out_obj[f_i] = f_dict
    return out_obj


def _eval_hl_branch_ortho(
    spec: _HLTailSpec,
    cv_fluxes: Sequence[Sequence[Any]],
    order_2x: int,
    *,
    is_refined: bool,
    pack_set: Any,
    f_scale: int,
    c_len: int,
    rep_head_node: int | None,
    node_rep_map: Mapping[int, int] | None,
    sh_list: Sequence[int],
    max_cv_sh: int,
    b_off: int,
) -> Any:
    """Evaluate Mode A branch table on an orthosymplectic `T_rho[G]` tail.

    Args:
        spec (_HLTailSpec): Recognized orthosymplectic `T_rho[G]` tail
            specification.
        cv_fluxes (Sequence[Sequence[Any]]): Boundary magnetic flux tuples at
            the attachment pivot node.
        order_2x (int): Scaled global `2 * Delta` truncation bound.
        is_refined (bool): Whether flavor fugacity refinement is active.
        pack_set (Any): Optional set of active refined node or synthetic keys,
            or `None` for all active slots.
        f_scale (int): Integer flux denominator scale (`1` or `2`).
        c_len (int): Cyclic quotient degree multiplier (`>= 1`).
        rep_head_node (int | None): Optional folded head gauge node ID.
        node_rep_map (Mapping[int, int] | None): Optional folded node
            representative mapping.
        sh_list (Sequence[int]): Per-boundary-flux degree budget shifts.
        max_cv_sh (int): Maximum boundary degree shift across `cv_fluxes`.
        b_off (int): Non-negative array offset for unrefined DP buckets.

    Returns:
        Any: Dense 2D `np.ndarray` when unrefined, or 1D object `np.ndarray` of
        sparse `{deg_sc: {zkey: coeff}}` dictionaries when refined.
    """
    spec_g = _resolve_algebra_spec(spec.hl_algebra, False)
    orb_rho, _, _ = _resolve_slodowy_orbit(spec_g, list(spec.rho), None)
    assert orb_rho is not None
    alg_id = spec_g.rs_bourbaki.algebra
    cartan = spec_g.rs_bourbaki.cartan_matrix
    r = spec_g.rs_bourbaki.rank
    d_b = tuple(int(x) for x in orb_rho.weighted_dynkin)
    p_mat_full = _bala_carter_projection(
        alg_id, orb_rho.label, d_b, orb_rho.centralizer
    )
    r_f_full = int(p_mat_full.shape[0])

    u1 = int(spec.path_head_to_leaf[0])
    head_u = (
        int(rep_head_node)
        if rep_head_node is not None
        else int(node_rep_map.get(u1, u1))
        if node_rep_map is not None
        else u1
    )
    slot_ks: list[tuple[int, int]] = []
    active_rows: list[int] = []
    if is_refined and r_f_full > 0:
        if pack_set is None:
            active_rows = list(range(r_f_full))
        else:
            syn_hits = [
                c_i
                for c_i in range(r_f_full)
                if _hl_synthetic_fugacity_key(head_u, c_i) in pack_set
            ]
            if syn_hits:
                active_rows = syn_hits
            elif head_u in pack_set or any(
                u in pack_set for u in spec.path_head_to_leaf
            ):
                active_rows = list(range(r_f_full))
        for c_i in active_rows:
            slot_ks.append((_hl_synthetic_fugacity_key(head_u, c_i), c_len))

    p_mat = (
        p_mat_full[active_rows, :]
        if active_rows
        else np.zeros((0, r), dtype=int)
    )
    num_y = len(slot_ks)
    zero_y = (0,) * num_y
    n_cv = len(cv_fluxes)
    global_sub_max = max(0, (order_2x + max_cv_sh) // c_len)

    omega_rho = np.round(
        np.linalg.solve(cartan, np.array(d_b, dtype=float))
    ).astype(int)
    omega_reg = np.round(np.linalg.solve(cartan, np.full(r, 2.0))).astype(int)
    is_null_orb = all(int(w) == 0 for w in omega_rho)

    min_tau_o: dict[tuple[int, ...], tuple[int, int]] = {}
    prep_o: list[tuple[tuple[int, ...], int, int, int] | None] = []
    max_pref_cap = 0
    max_zero_cap = 0
    for f_i, m_cv in enumerate(cv_fluxes):
        max_need = order_2x + sh_list[f_i]
        if max_need < 0:
            prep_o.append(None)
            continue
        sub_cap = min(global_sub_max, max_need // c_len)
        m_real = [_parse_exact_half_int(v, "cv_flux") / f_scale for v in m_cv]
        dyn_b, _, _, _ = _coerce_weight_to_bourbaki_dynkin(
            spec_g, m_real, "orthogonal", context="cv_flux"
        )
        if all(x == 0 for x in dyn_b):
            max_zero_cap = max(max_zero_cap, sub_cap)
            prep_o.append((dyn_b, max_need, 0, sub_cap))
            continue
        mt_o = min_tau_o.get(dyn_b)
        if mt_o is None:
            delta_n = int(np.dot(dyn_b, omega_reg))
            if is_null_orb:
                min_tau = delta_n
            else:
                rep_d = Representation(
                    spec_g.rs_bourbaki, dyn_b, slansky=False
                )
                min_tau = delta_n - int(
                    np.dot(tuple(rep_d.conjugate_weight), omega_rho)
                )
            mt_o = (delta_n, min_tau)
            min_tau_o[dyn_b] = mt_o
        else:
            _, min_tau = mt_o
        if min_tau > sub_cap:
            prep_o.append(None)
            continue
        floor_d = max(0, min_tau)
        rem_cap = sub_cap - floor_d
        max_pref_cap = max(max_pref_cap, rem_cap)
        prep_o.append((dyn_b, max_need, floor_d, rem_cap))

    pe_cap = max(0, max_pref_cap, max_zero_cap)
    p_ord = max(0, max_pref_cap)
    z_ord = max(0, max_zero_cap)

    pe_c: list[dict[tuple[int, ...], int]] = [
        {} for _ in range(pe_cap + 1)
    ]
    pos_s = spec_g.rs_bourbaki.get_positive_roots_simple()
    pos_d = spec_g.rs_bourbaki.get_positive_roots_dynkin()
    for rt_s, rt_d in zip(pos_s, pos_d, strict=True):
        gr = sum(rt_s[i] * d_b[i] for i in range(r))
        yw = (
            tuple((p_mat @ np.array(rt_d, dtype=int)).tolist())
            if num_y > 0
            else ()
        )
        if 1 <= gr + 2 <= pe_cap:
            pe_c[gr + 2][yw] = pe_c[gr + 2].get(yw, 0) + 1
        if 1 <= gr <= pe_cap:
            pe_c[gr][yw] = pe_c[gr].get(yw, 0) - 1
        if 1 <= 2 - gr <= pe_cap:
            nyw = tuple(-x for x in yw) if num_y > 0 else ()
            pe_c[2 - gr][nyw] = pe_c[2 - gr].get(nyw, 0) + 1
    for idx_d in range(pe_cap + 1):
        pe_c[idx_d] = {k: v for k, v in pe_c[idx_d].items() if v != 0}
    pref_in = pe_c[: p_ord + 1]
    pref_full = (
        PolySeries(pref_in, order=p_ord).pe(order=p_ord)
        if any(pref_in)
        else PolySeries(
            [{zero_y: 1}] + [{} for _ in range(p_ord)], order=p_ord
        )
    )

    pe_z = [dict(pe_c[idx_d]) for idx_d in range(z_ord + 1)]
    if z_ord >= 2 and r > 0:
        pe_z[2][zero_y] = pe_z[2].get(zero_y, 0) + r
    for cd in _subdiagram_casimir_degrees(alg_id, (True,) * r):
        if 2 * cd <= z_ord:
            pe_z[2 * cd][zero_y] = pe_z[2 * cd].get(zero_y, 0) - 1
    for idx_d in range(z_ord + 1):
        pe_z[idx_d] = {k: v for k, v in pe_z[idx_d].items() if v != 0}
    zero_ps = (
        PolySeries(pe_z, order=z_ord).pe(order=z_ord)
        if any(pe_z)
        else PolySeries(
            [{zero_y: 1}] + [{} for _ in range(z_ord)], order=z_ord
        )
    )

    chi_cache: dict[
        tuple[int, ...], list[tuple[int, tuple[int, ...], int]]
    ] = {}
    dyn_cache: dict[tuple[tuple[int, ...], int], PolySeries | None] = {}

    def _eval_dyn(
        dyn_b: tuple[int, ...], floor_d: int, rem_cap: int
    ) -> PolySeries | None:
        """Evaluate shifted `(1 - t)**r K_rho Psi_G^{dyn_b}` up to `rem_cap`.

        Args:
            dyn_b (tuple[int, ...]): Dominant boundary flux in Bourbaki Dynkin
                coordinates.
            floor_d (int): Lower-bound `tau`-degree shift stripped from the
                series.
            rem_cap (int): Remaining shifted `tau`-degree truncation cap.

        Returns:
            PolySeries | None: Shifted truncated orthosymplectic
            Hall--Littlewood series, or `None` if no Kostant terms contribute.
        """
        if all(x == 0 for x in dyn_b):
            return PolySeries(zero_ps.coeffs[: rem_cap + 1], order=rem_cap)
        key_d = (dyn_b, rem_cap)
        if key_d in dyn_cache:
            return dyn_cache[key_d]
        delta_n, min_tau = min_tau_o[dyn_b]
        sub_cap = floor_d + rem_cap
        rem_t = _max_kostant_t_deg(
            alg_id, (False,) * r, omega_rho, min_tau, sub_cap
        )
        if rem_t < 0:
            dyn_cache[key_d] = None
            return None
        f_terms, _ = _expand_kostant_f_poly(
            alg_id, (False,) * r, rem_t, 250_000
        )
        irrep_by_t: list[dict[tuple[int, ...], int]] = [
            {} for _ in range(rem_t + 1)
        ]
        for beta, t_pairs in f_terms.items():
            v_vec = [dyn_b[i] - beta[i] + 1 for i in range(r)]
            mu, sgn = _straighten_bourbaki(v_vec, cartan)
            if mu is None:
                continue
            for td, cf in t_pairs:
                if td <= rem_t:
                    b_td = irrep_by_t[td]
                    b_td[mu] = b_td.get(mu, 0) + sgn * cf

        psi_sh: list[dict[tuple[int, ...], int]] = [
            {} for _ in range(rem_cap + 1)
        ]
        for td, bucket in enumerate(irrep_by_t):
            for mu, c_irrep in bucket.items():
                if c_irrep == 0:
                    continue
                if mu not in chi_cache:
                    if num_y == 0 and is_null_orb:
                        chi_cache[mu] = [
                            (0, (), _irrep_bourbaki_dim(alg_id, mu))
                        ]
                    else:
                        entries: list[tuple[int, tuple[int, ...], int]] = []
                        for wt_b, mult in _irrep_bourbaki_weights(alg_id, mu):
                            c_deg = sum(
                                wt_b[i] * int(omega_rho[i]) for i in range(r)
                            )
                            yw = (
                                tuple(
                                    (p_mat @ np.array(wt_b, dtype=int)).tolist()
                                )
                                if num_y > 0
                                else ()
                            )
                            entries.append((c_deg, yw, mult))
                        chi_cache[mu] = entries
                for c_deg, yw, mult in chi_cache[mu]:
                    sh_d = delta_n + 2 * td + c_deg - floor_d
                    if 0 <= sh_d <= rem_cap:
                        dst = psi_sh[sh_d]
                        dst[yw] = dst.get(yw, 0) + c_irrep * mult
        for idx_d in range(rem_cap + 1):
            psi_sh[idx_d] = {k: v for k, v in psi_sh[idx_d].items() if v != 0}
        pref_tr = PolySeries(pref_full.coeffs[: rem_cap + 1], order=rem_cap)
        res_ps = pref_tr * PolySeries(psi_sh, order=rem_cap)
        dyn_cache[key_d] = res_ps
        return res_ps

    if not is_refined:
        arr_sz = order_2x + max_cv_sh + b_off + 1
        rows: list[dict[int, int]] = [{} for _ in range(n_cv)]
        max_abs = 0
        for f_i, p_item in enumerate(prep_o):
            if p_item is None:
                continue
            dyn_b, _, floor_d, rem_cap = p_item
            ps_d = _eval_dyn(dyn_b, floor_d, rem_cap)
            if ps_d is None:
                continue
            row_d: dict[int, int] = {}
            for r_d in range(rem_cap + 1):
                c_v = ps_d.coeffs[r_d].get((), 0)
                if c_v != 0:
                    d2_s = floor_d + r_d
                    idx = b_off + c_len * d2_s
                    if 0 <= idx < arr_sz:
                        row_d[idx] = c_v
                        if abs(c_v) > max_abs:
                            max_abs = abs(c_v)
            rows[f_i] = row_d
        dt: Any = object if max_abs > np.iinfo(np.int64).max else np.int64
        out_2d = np.zeros((n_cv, arr_sz), dtype=dt)
        for f_i, row_d in enumerate(rows):
            for idx, c_v in row_d.items():
                out_2d[f_i, idx] = c_v
        return out_2d

    out_obj = np.empty(n_cv, dtype=object)
    for f_i, p_item in enumerate(prep_o):
        if p_item is None:
            out_obj[f_i] = {}
            continue
        dyn_b, max_need, floor_d, rem_cap = p_item
        ps_d = _eval_dyn(dyn_b, floor_d, rem_cap)
        if ps_d is None:
            out_obj[f_i] = {}
            continue
        f_dict: dict[int, dict[tuple[tuple[int, int], ...], int]] = {}
        for r_d in range(rem_cap + 1):
            b_s = ps_d.coeffs[r_d]
            if not b_s:
                continue
            d2_s = floor_d + r_d
            deg_sc = c_len * d2_s
            if deg_sc > max_need:
                continue
            inner_z: dict[tuple[tuple[int, int], ...], int] = {}
            for yk, c_v in b_s.items():
                if c_v == 0:
                    continue
                zk = _y_vec_to_zkey(yk, slot_ks)
                nv = inner_z.get(zk, 0) + c_v
                if nv != 0:
                    inner_z[zk] = nv
                else:
                    inner_z.pop(zk, None)
            if inner_z:
                f_dict[deg_sc] = inner_z
        out_obj[f_i] = f_dict
    return out_obj


def _evaluate_hl_branch_table(
    spec: _HLTailSpec,
    cv_node_data: Any,
    cv_fluxes: Sequence[Sequence[int]],
    order: int | float,
    *,
    is_refined: bool = False,
    pack_set: Any = None,
    flux_scale: int = 1,
    cycle_len: int = 1,
    rep_head_node: int | None = None,
    node_rep_map: Mapping[int, int] | None = None,
    cv_shifts: Sequence[int] | np.ndarray | None = None,
    branch_offset: int = 0,
    key_mode: str = "index",
) -> tuple[Any, Any]:
    """Evaluate drop-in `(branch_keys, branch_vals)` table for `spec`.

    Matches the exact branch-evaluation return contract of
    `_evaluate_hs_coulomb(..., is_branch_eval=True)` (`key_mode="index"`) and
    `_evaluate_hs_twisted_element(..., is_branch_eval=True)`
    (`key_mode="flux"`).

    Args:
        spec (_HLTailSpec): Recognized `T_rho[G]` tail specification.
        cv_node_data (Any): `QuiverNode` metadata of the attachment pivot.
        cv_fluxes (Sequence[Sequence[int]]): Weyl-chamber fluxes on `cv`.
        order (int | float): Conformal-dimension truncation bound.
        is_refined (bool, optional): Whether refinement is active. Defaults to
            `False`.
        pack_set (Collection[int] | None, optional): Active refined node IDs.
            Defaults to `None`.
        flux_scale (int, optional): Scaled integer denominator `>= 1` on
            `cv_fluxes`. Defaults to `1`.
        cycle_len (int, optional): Wreathing orbit length `>= 1`. Defaults to
            `1`.
        rep_head_node (int | None, optional): Canonical representative of
            `spec.path_head_to_leaf[0]`. Defaults to `None`.
        node_rep_map (Mapping[int, int] | None, optional): Wreathing cycle
            representative mapping for unitary nodes. Defaults to `None`.
        cv_shifts (Sequence[int] | np.ndarray | None, optional): Per-flux
            negative-degree allowances from complementary branches. Defaults
            to `None`.
        branch_offset (int, optional): Array shift offset for unrefined 2D
            output. Defaults to `0`.
        key_mode (str, optional): `"index"` or `"flux"`. Defaults to
            `"index"`.

    Returns:
        tuple[Any, Any]: Pair `(branch_keys, branch_vals)`.

    Raises:
        ValueError: If `key_mode`, `flux_scale`, or `cycle_len` is invalid.
    """
    if key_mode not in ("index", "flux"):
        raise ValueError(
            f"key_mode must be 'index' or 'flux', got {key_mode!r}."
        )
    f_scale = int(flux_scale)
    c_len = int(cycle_len)
    if f_scale < 1 or c_len < 1:
        raise ValueError("flux_scale and cycle_len must be >= 1.")

    order_2x, _ = _validate_hl_order(order)
    n_cv = len(cv_fluxes)
    if cv_shifts is not None and len(cv_shifts) == n_cv:
        sh_list = [int(x) for x in cv_shifts]
        max_cv_sh = max(0, max(sh_list)) if n_cv > 0 else 0
    else:
        sh_list = [0] * n_cv
        max_cv_sh = 0
    b_off = int(branch_offset)

    if spec.family == "SU":
        vals = _eval_hl_branch_unitary(
            spec,
            cv_fluxes,
            order_2x,
            is_refined=is_refined,
            pack_set=pack_set,
            f_scale=f_scale,
            c_len=c_len,
            node_rep_map=node_rep_map,
            sh_list=sh_list,
            max_cv_sh=max_cv_sh,
            b_off=b_off,
        )
    else:
        _ = cv_node_data
        vals = _eval_hl_branch_ortho(
            spec,
            cv_fluxes,
            order_2x,
            is_refined=is_refined,
            pack_set=pack_set,
            f_scale=f_scale,
            c_len=c_len,
            rep_head_node=rep_head_node,
            node_rep_map=node_rep_map,
            sh_list=sh_list,
            max_cv_sh=max_cv_sh,
            b_off=b_off,
        )

    if key_mode == "index":
        keys: Any = np.arange(n_cv, dtype=np.int64)
    else:
        keys = [tuple(int(x) for x in m) for m in cv_fluxes]
    return keys, vals


def _try_invert_standalone_t_rho_sigma(
    quiver: Any,
) -> (
    tuple[
        str, int, tuple[int, ...], tuple[int, ...], str | None, bool, list[int]
    ]
    | None
):
    """Invert a standalone 1-component framed quiver to `T_rho^sigma[G_label]`.

    Args:
        quiver (Any): Framed 3d `N=4` `Quiver` candidate with `.graph`.

    Returns:
        tuple | None: `(family, head_dim_n, rho, sigma, ortho_gf, is_bad,
        head_to_leaf_gauge_nodes)` if `quiver` is an exact `T_rho^sigma`
        framed linear quiver, else `None`.
    """
    from ....analysis import (
        _inv_r_o_even,
        _inv_r_o_odd,
        _inv_r_usp,
        _solve_orthosymplectic_sr_dp,
    )
    from ....generation.t_rho_sigma import (
        _t_so_even_ranks,
        _t_so_odd_ranks,
        _t_su_ranks,
        _t_usp_prime_ranks,
        _t_usp_ranks,
    )
    from ....liealgebras.nilpotent_orbits import dual_partition

    graph = quiver.graph
    hyperedges = getattr(quiver, "hyperedges", None) or graph.graph.get(
        "hyperedges", ()
    )
    if any(int(he.get("multiplicity", 1)) > 0 for he in hyperedges):
        return None

    g_nodes: list[int] = []
    f_nodes: list[int] = []
    for u in graph.nodes():
        if graph.has_edge(u, u):
            return None
        nd = graph.nodes[u]["data"]
        if getattr(nd, "is_flavor", False):
            f_nodes.append(u)
        else:
            gf_nd = getattr(nd, "global_form", None)
            dt_nd = getattr(nd, "discrete_theta", None)
            dt_nd_ok = dt_nd is None or (
                getattr(nd, "algebra", "") == "SO"
                and (
                    (gf_nd in ("O", "O+") and dt_nd == "+")
                    or (gf_nd == "O-" and dt_nd == "-")
                )
            )
            if (
                not dt_nd_ok
                or getattr(nd, "coulomb_quotient", None) is not None
            ):
                return None
            g_nodes.append(u)

    if not g_nodes or not f_nodes:
        return None
    for f_u in f_nodes:
        f_nbrs = [
            w
            for w in graph.neighbors(f_u)
            if not graph.nodes[w]["data"].is_flavor
        ]
        if len(f_nbrs) != 1 or graph.degree(f_u) != 1:
            return None

    g_sub = graph.subgraph(g_nodes)
    if len(g_nodes) == 1:
        orientations = [list(g_nodes)]
    else:
        deg_map = dict(g_sub.degree())
        ends = [u for u, d in deg_map.items() if d == 1]
        if len(ends) != 2 or any(d > 2 for d in deg_map.values()):
            return None
        path0: list[int] = []
        prev = -1
        cur = ends[0]
        while True:
            path0.append(cur)
            nxt = [w for w in g_sub.neighbors(cur) if w != prev]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
        if len(path0) != len(g_nodes):
            return None
        orientations = [path0, list(reversed(path0))]

    all_algs = {graph.nodes[u]["data"].algebra for u in graph.nodes()}
    is_unit = all_algs == {"U"}
    if not is_unit and not (all_algs <= {"SO", "USp"}):
        return None

    best_b1: (
        tuple[
            int,
            int,
            tuple[
                str,
                int,
                tuple[int, ...],
                tuple[int, ...],
                str | None,
                bool,
                list[int],
            ],
        ]
        | None
    ) = None

    for h2l in orientations:
        if any(
            not _is_standard_hl_tail_edge(
                graph.edges[h2l[i], h2l[i + 1]], is_unit
            )
            for i in range(len(h2l) - 1)
        ):
            continue
        f_per_slot: list[tuple[str | None, int]] = []
        ok_f = True
        for u in h2l:
            alg_u = graph.nodes[u]["data"].algebra
            exp_f_alg = "U" if is_unit else ("SO" if alg_u == "USp" else "USp")
            f_sum = 0
            for fn in graph.neighbors(u):
                nd_f = graph.nodes[fn]["data"]
                if not nd_f.is_flavor:
                    continue
                if nd_f.algebra != exp_f_alg:
                    ok_f = False
                    break
                raw_w = graph.edges[u, fn].get("weight", 1)
                if not (
                    isinstance(raw_w, numbers.Integral)
                    and not isinstance(raw_w, bool)
                    and int(raw_w) >= 1
                ):
                    ok_f = False
                    break
                f_dim = (
                    int(nd_f.rank)
                    if is_unit
                    else int(getattr(nd_f, "N", 2 * nd_f.rank))
                )
                f_sum += int(raw_w) * f_dim
            if not ok_f:
                break
            f_per_slot.append((exp_f_alg, f_sum))
        if not ok_f:
            continue

        l_len = len(h2l)
        if is_unit:
            if any(
                getattr(graph.nodes[u]["data"], "global_form", None) is not None
                for u in h2l
            ):
                continue
            g_rks = [int(graph.nodes[u]["data"].rank) for u in h2l]
            m_vals = [fv for _, fv in f_per_slot]
            for c_tail in range(0, g_rks[-1] + 3):
                sigt = [c_tail + sum(m_vals[j:]) for j in range(l_len)] + (
                    [c_tail] if c_tail > 0 else []
                )
                sigt_clean = [x for x in sigt if x > 0]
                if not sigt_clean:
                    continue
                sig_cand = list(dual_partition(sigt_clean))
                n_tot = sum(sig_cand)
                ss_list = [sum(sigt_clean[j:]) for j in range(1, l_len + 1)]
                sr_list = [g_rks[j] + ss_list[j] for j in range(l_len)]
                r_parts = (
                    [n_tot - sr_list[0]]
                    + [sr_list[j] - sr_list[j + 1] for j in range(l_len - 1)]
                    + [sr_list[-1]]
                )
                if any(p <= 0 for p in r_parts):
                    continue
                rho_cand = sorted(r_parts, reverse=True)
                try:
                    fwd = _t_su_ranks(rho_cand, sig_cand)
                except ValueError:
                    continue
                obs = list(reversed(list(zip(g_rks, m_vals, strict=True))))
                if fwd == obs:
                    cand_u = (
                        "SU",
                        n_tot,
                        tuple(rho_cand),
                        tuple(sig_cand),
                        None,
                        False,
                        h2l,
                    )
                    sc_u = (n_tot, 0 if all(x == 1 for x in sig_cand) else 1)
                    if best_b1 is None or sc_u < (best_b1[0], best_b1[1]):
                        best_b1 = (sc_u[0], sc_u[1], cand_u)
            continue

        # Orthosymplectic standalone candidate
        gfs = {
            getattr(graph.nodes[u]["data"], "global_form", None)
            for u in h2l
            if graph.nodes[u]["data"].algebra == "SO"
        }
        if any(
            getattr(graph.nodes[u]["data"], "global_form", None) is not None
            for u in h2l
            if graph.nodes[u]["data"].algebra == "USp"
        ):
            continue
        if not (gfs <= {None, "SO"} or gfs == {"O+"}):
            continue
        ortho_gf = "O+" if gfs == {"O+"} else None

        g_seq = [
            (
                str(graph.nodes[u]["data"].algebra),
                int(
                    getattr(
                        graph.nodes[u]["data"],
                        "N",
                        2 * graph.nodes[u]["data"].rank,
                    )
                ),
            )
            for u in h2l
        ]
        m_vals = [fv for _, fv in f_per_slot]
        is_bad = False
        for idx, (alg_u, dim_u) in enumerate(g_seq):
            d_prev = 0 if idx == 0 else g_seq[idx - 1][1]
            d_next = 0 if idx == l_len - 1 else g_seq[idx + 1][1]
            tot_nb = d_prev + d_next + m_vals[idx]
            if (alg_u == "USp" and tot_nb < 2 * dim_u + 2) or (
                alg_u == "SO" and dim_u >= 2 and tot_nb < 2 * dim_u - 2
            ):
                is_bad = True

        for fam_try, inv_fn in (
            ("SO_odd", _t_so_odd_ranks),
            ("SO_even", _t_so_even_ranks),
            ("USp", _t_usp_ranks),
            ("USp_prime", _t_usp_prime_ranks),
        ):
            exp_alg0 = "USp" if fam_try in ("SO_even", "SO_odd") else "SO"
            if g_seq[0][0] != exp_alg0:
                continue
            if any(
                g_seq[j][0]
                != (
                    exp_alg0
                    if j % 2 == 0
                    else ("SO" if exp_alg0 == "USp" else "USp")
                )
                for j in range(l_len)
            ):
                continue
            for c_tail in (0, 1, 2):
                sigt = [c_tail + sum(m_vals[j:]) for j in range(l_len)] + (
                    [c_tail] if c_tail > 0 else []
                )
                sigt_clean = [x for x in sigt if x > 0]
                if not sigt_clean:
                    continue
                sig_cand = list(dual_partition(sigt_clean))
                n_sig = sum(sig_cand)
                if fam_try == "SO_odd" and n_sig % 2 != 1:
                    continue
                if fam_try != "SO_odd" and n_sig % 2 != 0:
                    continue
                n_rho = (
                    n_sig - 1
                    if fam_try == "SO_odd"
                    else n_sig + 1
                    if fam_try == "USp"
                    else n_sig
                )
                if n_rho < 2:
                    continue
                ss_list = [sum(sigt_clean[j:]) for j in range(1, l_len + 1)]
                targets = [g_seq[j][1] + ss_list[j] for j in range(l_len)]
                sr_opts_list: list[list[tuple[int, ...]]] = []
                if fam_try == "SO_even":
                    steps = [
                        tuple(
                            v
                            for v in (
                                _inv_r_usp(targets[j])
                                if j % 2 == 0
                                else _inv_r_o_even(targets[j])
                            )
                            if v >= 1
                        )
                        for j in range(l_len)
                    ]
                    tails = [[(0,)], [(1,), (0,)]]
                    sr_opts_list = [(steps + tl, 0) for tl in tails]
                elif fam_try == "USp":
                    steps = [
                        tuple(
                            v
                            for v in (
                                _inv_r_o_even(targets[j])
                                if j % 2 == 0
                                else _inv_r_usp(targets[j])
                            )
                            if v >= 1
                        )
                        for j in range(l_len)
                    ]
                    tails = [[(0,)], [(1,), (0,)]]
                    sr_opts_list = [(steps + tl, 0) for tl in tails]
                elif fam_try == "SO_odd":
                    steps = [
                        tuple(
                            v - 1
                            for v in (
                                _inv_r_usp(targets[j])
                                if j % 2 == 0
                                else _inv_r_o_odd(targets[j])
                            )
                            if v - 1 >= 1
                        )
                        for j in range(l_len)
                    ]
                    sr_opts_list = [([*steps, (0,)], 1)]
                    if (
                        l_len >= 2
                        and g_seq[-1] == ("SO", 1)
                        and targets[-1] == 1
                    ):
                        sr_opts_list.append(([*steps[:-1], (0,)], 1))
                else:
                    steps_ev = [
                        tuple(
                            (v - 1 if j % 2 == 0 else v)
                            for v in (
                                _inv_r_o_odd(targets[j])
                                if j % 2 == 0
                                else _inv_r_usp(targets[j])
                            )
                            if (v - 1 if j % 2 == 0 else v) >= 1
                        )
                        for j in range(l_len)
                    ]
                    steps_od = [
                        tuple(
                            v
                            for v in (
                                _inv_r_o_odd(targets[j])
                                if j % 2 == 0
                                else _inv_r_o_even(targets[j])
                            )
                            if v >= 1
                        )
                        for j in range(l_len)
                    ]
                    sr_opts_list = [
                        ([*steps_ev, (0,)], 1),
                        ([*steps_od, (0,)], 1),
                    ]

                obs_os = list(
                    reversed(list(zip(g_seq, f_per_slot, strict=True)))
                )
                for step_seq, c_par in sr_opts_list:
                    if any(len(st) == 0 for st in step_seq[:-1]):
                        continue
                    rho_c = _solve_orthosymplectic_sr_dp(n_rho, step_seq, c_par)
                    if rho_c is None:
                        continue
                    try:
                        fwd_os = inv_fn(rho_c, sig_cand)
                    except ValueError:
                        continue
                    if fwd_os == obs_os:
                        cand_o = (
                            fam_try,
                            n_sig,
                            tuple(rho_c),
                            tuple(sig_cand),
                            ortho_gf,
                            is_bad,
                            h2l,
                        )
                        sc_o = (
                            n_sig,
                            0 if all(x == 1 for x in sig_cand) else 1,
                        )
                        if best_b1 is None or sc_o < (best_b1[0], best_b1[1]):
                            best_b1 = (sc_o[0], sc_o[1], cand_o)
    return best_b1[2] if best_b1 is not None else None


def _extract_bridge_mult(edata: Mapping[str, Any]) -> int | None:
    """Extract positive integer multiplicity `q_a` on a `USp--D_1` edge.

    Args:
        edata (Mapping[str, Any]): Graph edge attribute dictionary.

    Returns:
        int | None: Positive integer multiplicity `q_a >= 1` on a unit-charge
        fundamental-fundamental edge, or `None` if unsupported.
    """
    if edata.get("matter") not in (None, "full", "half", "bifundamental"):
        return None
    reps = edata.get("reps")
    if reps is not None and tuple(reps) != ("fundamental", "fundamental"):
        return None
    raw_w = edata.get("weight", 1)
    if isinstance(raw_w, numbers.Integral) and not isinstance(raw_w, bool):
        iv = int(raw_w)
        return iv if iv >= 1 else None
    if (
        isinstance(raw_w, tuple)
        and len(raw_w) == 3
        and all(
            isinstance(x, numbers.Integral) and not isinstance(x, bool)
            for x in raw_w
        )
        and int(raw_w[0]) >= 1
        and abs(int(raw_w[1])) == 1
        and abs(int(raw_w[2])) == 1
    ):
        return int(raw_w[0])
    return None


def _detect_so_odd_bridge_decomposition(
    quiver: Any,
) -> (
    tuple[
        list[int],
        int,
        tuple[int, ...],
        list[tuple[int, int, int]],
        list[int],
        list[int],
    ]
    | None
):
    """Detect Case B2 `[SO(2N+1)]`-flavor-bridge bad-tail decomposition.

    Args:
        quiver (Any): Candidate 3d `N=4` `Quiver` with `.graph`.

    Returns:
        tuple | None: `(tail_path, n_c, rho, bridges, ext_gauge, spec_flavs)`
        when `quiver` decomposes into a `T_rho[SO(2N+1)]` tail glued across
        unitary or `SO(2)` bridges, else `None`.
    """
    from ....analysis import _invert_orthosymplectic_leg_partition

    graph = quiver.graph
    hyperedges = getattr(quiver, "hyperedges", None) or graph.graph.get(
        "hyperedges", ()
    )
    if any(int(he.get("multiplicity", 1)) > 0 for he in hyperedges):
        return None

    all_gauge = [
        u
        for u in graph.nodes()
        if not getattr(graph.nodes[u]["data"], "is_flavor", False)
    ]
    for u1 in all_gauge:
        nd1 = graph.nodes[u1]["data"]
        if (
            getattr(nd1, "algebra", "") != "USp"
            or getattr(nd1, "global_form", None) is not None
            or getattr(nd1, "discrete_theta", None) is not None
            or getattr(nd1, "coulomb_quotient", None) is not None
            or graph.has_edge(u1, u1)
        ):
            continue

        f0_dim = 0
        spec_flavs: list[int] = []
        bridges: list[tuple[int, int, int]] = []
        os_nbrs: list[int] = []
        ok_u1 = True
        for nb in graph.neighbors(u1):
            nd_nb = graph.nodes[nb]["data"]
            edata = graph.edges[u1, nb]
            if getattr(nd_nb, "is_flavor", False):
                if (
                    getattr(nd_nb, "algebra", "") != "SO"
                    or graph.degree(nb) != 1
                ):
                    ok_u1 = False
                    break
                w_f = _extract_bridge_mult(edata)
                if w_f is None:
                    ok_u1 = False
                    break
                f0_dim += w_f * int(getattr(nd_nb, "N", 2 * nd_nb.rank))
                spec_flavs.append(nb)
            else:
                alg_nb = getattr(nd_nb, "algebra", "")
                dim_nb = int(getattr(nd_nb, "N", 2 * nd_nb.rank))
                if alg_nb in ("U", "SU") or (alg_nb == "SO" and dim_nb == 2):
                    q_a = _extract_bridge_mult(edata)
                    if q_a is None:
                        ok_u1 = False
                        break
                    k_a = 1 if alg_nb == "SO" else int(nd_nb.rank)
                    bridges.append((nb, k_a, q_a))
                elif alg_nb == "SO" and dim_nb % 2 == 1:
                    if not _is_standard_hl_tail_edge(edata, False):
                        ok_u1 = False
                        break
                    os_nbrs.append(nb)
                else:
                    ok_u1 = False
                    break

        if not ok_u1 or not bridges or len(os_nbrs) > 1:
            continue

        tail_path = [u1]
        if os_nbrs:
            prev = u1
            cur = os_nbrs[0]
            ok_tail = True
            while True:
                if graph.has_edge(cur, cur):
                    ok_tail = False
                    break
                nd_c = graph.nodes[cur]["data"]
                alg_c = getattr(nd_c, "algebra", "")
                dim_c = int(getattr(nd_c, "N", 2 * nd_c.rank))
                gf_c = getattr(nd_c, "global_form", None)
                dt_c = getattr(nd_c, "discrete_theta", None)
                dt_c_ok = dt_c is None or (
                    alg_c == "SO"
                    and (
                        (gf_c in ("O", "O+") and dt_c == "+")
                        or (gf_c == "O-" and dt_c == "-")
                    )
                )
                if (
                    getattr(nd_c, "is_flavor", False)
                    or alg_c not in ("SO", "USp")
                    or not dt_c_ok
                    or getattr(nd_c, "coulomb_quotient", None) is not None
                    or (alg_c == "USp" and gf_c is not None)
                    or (
                        alg_c == "SO"
                        and (
                            dim_c % 2 == 0
                            or gf_c not in (None, "SO", "O", "O+", "O-")
                        )
                    )
                ):
                    ok_tail = False
                    break
                tail_path.append(cur)
                nxt = [w for w in graph.neighbors(cur) if w != prev]
                if len(nxt) > 1:
                    ok_tail = False
                    break
                if not nxt:
                    break
                w_n = nxt[0]
                if w_n in tail_path or not _is_standard_hl_tail_edge(
                    graph.edges[cur, w_n], False
                ):
                    ok_tail = False
                    break
                prev, cur = cur, w_n
            if not ok_tail:
                continue

        tail_set = set(tail_path)
        if any(
            nb not in (tail_set | set(spec_flavs) | {b[0] for b in bridges})
            for u_t in tail_path
            for nb in graph.neighbors(u_t)
        ):
            continue
        if any(
            nb not in tail_set
            for u_t in tail_path[1:]
            for nb in graph.neighbors(u_t)
        ):
            continue

        sum_kq = sum(k_a * q_a for _, k_a, q_a in bridges)
        m_so = f0_dim + 2 * sum_kq
        if m_so < 3 or m_so % 2 != 1:
            continue
        n_c = (m_so - 1) // 2

        seq_tail = [
            (
                str(graph.nodes[u_t]["data"].algebra),
                int(
                    getattr(
                        graph.nodes[u_t]["data"],
                        "N",
                        2 * graph.nodes[u_t]["data"].rank,
                    )
                ),
            )
            for u_t in tail_path
        ]
        try:
            rho_list = _invert_orthosymplectic_leg_partition(
                "SO", m_so, 1, seq_tail, allow_usp_prime=False
            )
        except ValueError:
            continue

        is_bad_t = False
        for idx_t, (alg_t, dim_t) in enumerate(seq_tail):
            dp = m_so if idx_t == 0 else seq_tail[idx_t - 1][1]
            dn = 0 if idx_t == len(seq_tail) - 1 else seq_tail[idx_t + 1][1]
            if (alg_t == "USp" and dp + dn < 2 * dim_t + 2) or (
                alg_t == "SO" and dim_t >= 2 and dp + dn < 2 * dim_t - 2
            ):
                is_bad_t = True
        has_op_t = any(
            getattr(graph.nodes[u_t]["data"], "global_form", None)
            in ("O", "O+", "O-")
            for u_t in tail_path
        )
        if not (is_bad_t or has_op_t):
            continue

        ext_gauge = [u for u in all_gauge if u not in tail_set]
        if not ext_gauge:
            continue
        ok_ext = True
        for w in ext_gauge:
            nd_w = graph.nodes[w]["data"]
            alg_w = getattr(nd_w, "algebra", "")
            dim_w = int(getattr(nd_w, "N", 2 * nd_w.rank))
            if (
                not (alg_w in ("U", "SU") or (alg_w == "SO" and dim_w == 2))
                or getattr(nd_w, "global_form", None) is not None
                or getattr(nd_w, "discrete_theta", None) is not None
                or getattr(nd_w, "coulomb_quotient", None) is not None
            ):
                ok_ext = False
                break
        if not ok_ext:
            continue

        return (
            tail_path,
            n_c,
            tuple(int(x) for x in rho_list),
            bridges,
            ext_gauge,
            spec_flavs,
        )
    return None


def _unpack_simple_channels(raw_w: Any) -> list[tuple[int, int, int]] | None:
    """Unpack edge `weight` into `(mult, q_u, q_v)` channels.

    Args:
        raw_w (Any): Edge `weight` attribute (integer, 3-tuple, or nested tuple
            of 3-tuples).

    Returns:
        list[tuple[int, int, int]] | None: Normalized `(multiplicity, q_u, q_v)`
        channel list, or `None` if `raw_w` is unrecognized.
    """
    if isinstance(raw_w, numbers.Integral) and not isinstance(raw_w, bool):
        iv = int(raw_w)
        return [(iv, 1, 1)] if iv > 0 else []
    if isinstance(raw_w, tuple):
        if len(raw_w) == 3 and all(
            isinstance(x, numbers.Integral) and not isinstance(x, bool)
            for x in raw_w
        ):
            m_c, qu, qv = int(raw_w[0]), int(raw_w[1]), int(raw_w[2])
            return [(m_c, qu, qv)] if m_c > 0 else []
        out_c: list[tuple[int, int, int]] = []
        for item in raw_w:
            sub = _unpack_simple_channels(item)
            if sub is None:
                return None
            out_c.extend(sub)
        return out_c
    return None


def _evaluate_so_odd_bridge_gluing(
    quiver: Any,
    tail_path: list[int],
    n_c: int,
    rho: tuple[int, ...],
    bridges: list[tuple[int, int, int]],
    ext_gauge: list[int],
    spec_flavs: list[int],
    *,
    order: int | float,
    eff_refined: Any,
    unrefine_nodes: Any,
    fugacities: Any,
    double_charge: bool,
) -> SeriesResult | None:
    """Evaluate Case B2 `[SO(2N+1)]`-flavor-bridge Hall--Littlewood gluing.

    Args:
        quiver (Any): Parent 3d `N=4` `Quiver` object.
        tail_path (list[int]): Ordered `T_rho[SO(2N+1)]` gauge node path from
            head `USp` node to leaf.
        n_c (int): Rank `N` of the `C_N` Hall--Littlewood tail algebra.
        rho (tuple[int, ...]): Partition of `rho` in `C_N`.
        bridges (list[tuple[int, int, int]]): Bridge triples
            `(ext_node, ext_rank, bridge_mult)` coupled to the head `USp` node.
        ext_gauge (list[int]): External non-tail gauge node IDs.
        spec_flavs (list[int]): Spectator `SO` flavor node IDs attached to the
            head `USp` node.
        order (int | float): Conformal-dimension truncation bound.
        eff_refined (Any): Effective refinement selector (`bool`, `"w"`, or
            whitelist of node IDs).
        unrefine_nodes (Any): Optional node ID or collection of node IDs to
            unrefine.
        fugacities (Any): Optional custom fugacity mapping or sequence.
        double_charge (bool): Whether to double `U(1)_R` grading exponents.

    Returns:
        SeriesResult | None: Graded Coulomb branch Hilbert series when the
        external subquiver is good and summable, else `None`.
    """
    order_2x, clean_order = _validate_hl_order(order)
    g_sym = sp.Symbol("t", positive=True)
    graph = quiver.graph
    u1 = tail_path[0]

    # Currently handle Q_ext where every external gauge node is a bridge node
    # (covering 100% of K_mu D_p(USp(2N)) mirrors and hook closures) or a
    # bounded good chain coupled to bridges.
    bridge_map = {v_a: (k_a, q_a) for v_a, k_a, q_a in bridges}
    ordered_ext = [v_a for v_a, _, _ in bridges] + [
        w for w in ext_gauge if w not in bridge_map
    ]

    # Build Q_ext edge/flavor tables excluding tail_path and spec_flavs
    excl_nodes = set(tail_path) | set(spec_flavs)
    flav_terms: dict[int, list[tuple[int, int, str, str]]] = {
        w: [] for w in ordered_ext
    }
    gg_edges: list[tuple[int, int, list[tuple[int, int, int]]]] = []
    for w in ordered_ext:
        if graph.has_edge(w, w):
            return None
        alg_w = graph.nodes[w]["data"].algebra
        for nb in graph.neighbors(w):
            if nb in excl_nodes:
                continue
            nd_nb = graph.nodes[nb]["data"]
            chans = _unpack_simple_channels(graph.edges[w, nb].get("weight", 1))
            if chans is None:
                return None
            if getattr(nd_nb, "is_flavor", False):
                alg_f = getattr(nd_nb, "algebra", "U")
                f_dim = (
                    int(nd_nb.rank)
                    if alg_f in ("U", "SU")
                    else int(getattr(nd_nb, "N", 2 * nd_nb.rank))
                )
                for m_c, qw, _ in chans:
                    flav_terms[w].append((m_c * f_dim, qw, alg_w, alg_f))
            elif w < nb and nb in ordered_ext:
                gg_edges.append((w, nb, chans))

    # Determine refinement sets on Q_ext unitary nodes and HL tail Cartan
    un_set: set[int] = set()
    if isinstance(unrefine_nodes, numbers.Integral) and not isinstance(
        unrefine_nodes, bool
    ):
        un_set.add(int(unrefine_nodes))
    elif isinstance(unrefine_nodes, (Sequence, set)):
        un_set.update(int(x) for x in unrefine_nodes)

    is_cont_ref = bool(eff_refined) and eff_refined != "w"
    if isinstance(eff_refined, (Sequence, set)) and not isinstance(
        eff_refined, (str, bytes)
    ):
        ref_whitelist: set[int] | None = {int(x) for x in eff_refined}
    else:
        ref_whitelist = None

    ext_ref_nodes = [
        w
        for w in sorted(ordered_ext)
        if graph.nodes[w]["data"].algebra == "U"
        and is_cont_ref
        and w not in un_set
        and (ref_whitelist is None or w in ref_whitelist)
    ]
    tail_refined = (
        is_cont_ref
        and u1 not in un_set
        and (
            ref_whitelist is None
            or u1 in ref_whitelist
            or any(u_t in ref_whitelist for u_t in tail_path)
        )
    )

    hl_alg = "C1" if n_c == 1 else f"C{n_c}"
    spec_cn = _resolve_algebra_spec(hl_alg, False)
    orb_cn, _, _ = _resolve_slodowy_orbit(spec_cn, list(rho), None)
    assert orb_cn is not None
    d_cn = tuple(int(x) for x in orb_cn.weighted_dynkin)
    p_mat_cn = _bala_carter_projection(
        spec_cn.rs_bourbaki.algebra, orb_cn.label, d_cn, orb_cn.centralizer
    )
    r_f_tail = int(p_mat_cn.shape[0]) if tail_refined else 0

    fug_syms: list[sp.Symbol] = [
        sp.Symbol(f"z{w}", positive=True) for w in ext_ref_nodes
    ]
    ext_slot = {w: idx for idx, w in enumerate(ext_ref_nodes)}
    tail_off = len(fug_syms)
    for c_i in range(r_f_tail):
        nm_t = _hl_fugacity_symbol_name(u1, c_i, r_f_tail)
        fug_syms.append(sp.Symbol(nm_t, positive=True))
    total_vars = len(fug_syms)
    zero_y = (0,) * total_vars

    # Compute exact Laurent lower-bound weights for T_rho[SO(2N+1)]
    a_monos, _ = _classical_orthogonal_a_rho("C", 2 * n_c, rho)
    sorted_p = sorted((p for p, _ in a_monos), reverse=True)
    h_pos = sorted_p[:n_c]
    lb_w = [2 * n_c - 2 * i - 1 - h_pos[i] for i in range(n_c)]
    if lb_w[0] <= 0:
        return None

    # Check coordinate bounds for all nodes in ordered_ext
    node_coord_bounds: dict[int, int] = {}
    for w in ordered_ext:
        if w in bridge_map:
            node_coord_bounds[w] = order_2x // lb_w[0]
        else:
            f_eff = sum(mf * abs(qw) for mf, qw, _, _ in flav_terms[w])
            rk_w = int(graph.nodes[w]["data"].rank)
            exc_w = f_eff - 2 * (rk_w - 1)
            if exc_w <= 0:
                return None
            node_coord_bounds[w] = order_2x // exc_w

    return _run_so_odd_bridge_dfs(
        quiver=quiver,
        ordered_ext=ordered_ext,
        bridge_map=bridge_map,
        flav_terms=flav_terms,
        gg_edges=gg_edges,
        node_coord_bounds=node_coord_bounds,
        n_c=n_c,
        lb_w=lb_w,
        spec_cn=spec_cn,
        orb_cn=orb_cn,
        p_mat_cn=p_mat_cn if tail_refined else np.zeros((0, n_c), dtype=int),
        ext_slot=ext_slot,
        tail_off=tail_off,
        total_vars=total_vars,
        zero_y=zero_y,
        fug_syms=fug_syms,
        order_2x=order_2x,
        clean_order=clean_order,
        double_charge=double_charge,
        g_sym=g_sym,
        fugacities=fugacities,
    )


def _unitary_casimir_ps(
    u_vec: tuple[int, ...], alg_w: str, cap_2x: int, zero_y: tuple[int, ...]
) -> PolySeries:
    """Build Casimir prefactor `P_w(t; u_vec)` on `U`, `SU`, or `SO(2)`.

    Args:
        u_vec (tuple[int, ...]): Sorted magnetic flux tuple on external node
            `w`.
        alg_w (str): Gauge algebra label (`"U"`, `"SU"`, or `"SO"`) on `w`.
        cap_2x (int): Maximum `tau`-degree truncation cap.
        zero_y (tuple[int, ...]): Zero flavor-exponent tuple matching the
            packed variable count.

    Returns:
        PolySeries: Truncated classical dressing factor `P_w(t; u_vec)` up to
        `cap_2x`.
    """
    if cap_2x < 2:
        c0: list[dict[tuple[int, ...], int]] = [{} for _ in range(cap_2x + 1)]
        c0[0][zero_y] = 1
        return PolySeries(c0, order=cap_2x)
    pe: list[dict[tuple[int, ...], int]] = [{} for _ in range(cap_2x + 1)]
    if alg_w == "SO":
        if cap_2x >= 2:
            pe[2][zero_y] = 1
        return PolySeries(pe, order=cap_2x).pe(order=cap_2x)
    idx = 0
    k_len = len(u_vec)
    while idx < k_len:
        j = idx + 1
        while j < k_len and u_vec[j] == u_vec[idx]:
            j += 1
        blk = j - idx
        for deg_c in range(1, blk + 1):
            if 2 * deg_c <= cap_2x:
                pe[2 * deg_c][zero_y] = pe[2 * deg_c].get(zero_y, 0) + 1
        idx = j
    if alg_w == "SU" and cap_2x >= 2:
        pe[2][zero_y] = pe[2].get(zero_y, 0) - 1
    for idx_d in range(cap_2x + 1):
        pe[idx_d] = {k: v for k, v in pe[idx_d].items() if v != 0}
    return PolySeries(pe, order=cap_2x).pe(order=cap_2x)


def _gen_dominant_ext_fluxes(
    alg_w: str, rk_w: int, bound: int
) -> list[tuple[int, ...]]:
    """Enumerate dominant Weyl-chamber fluxes `|u_c| <= bound` on `w`.

    Args:
        alg_w (str): Gauge algebra label (`"U"`, `"SU"`, or `"SO"`).
        rk_w (int): Cartan rank of external gauge node `w`.
        bound (int): Non-negative coordinate magnitude bound.

    Returns:
        list[tuple[int, ...]]: Dominant Weyl-chamber flux tuples within
        `[-bound, bound]`.
    """
    if alg_w == "SO":
        return [(v,) for v in range(-bound, bound + 1)]
    out: list[tuple[int, ...]] = []
    cur: list[int] = [0] * rk_w

    def _rec(pos: int, hi_v: int) -> None:
        """Enumerate non-increasing tail entries `<= hi_v`.

        Args:
            pos (int): Current Cartan coordinate index.
            hi_v (int): Upper bound imposed by the preceding coordinate.
        """
        if pos == rk_w:
            if alg_w != "SU" or sum(cur) == 0:
                out.append(tuple(cur))
            return
        for val in range(hi_v, -bound - 1, -1):
            cur[pos] = val
            _rec(pos + 1, val)

    _rec(0, bound)
    return out


def _run_so_odd_bridge_dfs(
    *,
    quiver: Any,
    ordered_ext: list[int],
    bridge_map: dict[int, tuple[int, int]],
    flav_terms: dict[int, list[tuple[int, int, str, str]]],
    gg_edges: list[tuple[int, int, list[tuple[int, int, int]]]],
    node_coord_bounds: dict[int, int],
    n_c: int,
    lb_w: list[int],
    spec_cn: _AlgebraSpec,
    orb_cn: NilpotentOrbit,
    p_mat_cn: np.ndarray,
    ext_slot: dict[int, int],
    tail_off: int,
    total_vars: int,
    zero_y: tuple[int, ...],
    fug_syms: list[sp.Symbol],
    order_2x: int,
    clean_order: int | float,
    double_charge: bool,
    g_sym: sp.Symbol,
    fugacities: Any,
) -> SeriesResult:
    """Execute pruned Weyl-chamber summation for Case B2 `[SO(2N+1)]` gluing.

    Args:
        quiver (Any): Parent 3d `N=4` `Quiver` object.
        ordered_ext (list[int]): Ordered external gauge node IDs.
        bridge_map (dict[int, tuple[int, int]]): Mapping from bridge node ID to
            `(ext_rank, bridge_mult)`.
        flav_terms: Per-node external flavor channel specifications.
        gg_edges: External gauge-gauge edge channel triples.
        node_coord_bounds (dict[int, int]): Per-node maximum Cartan flux
            magnitude bounds.
        n_c (int): Rank `N` of the `C_N` Hall--Littlewood tail algebra.
        lb_w (list[int]): Linear lower-bound coefficients on tail fluxes.
        spec_cn (_AlgebraSpec): Resolved `C_N` Hall--Littlewood algebra
            specification.
        orb_cn (NilpotentOrbit): Resolved nilpotent orbit `rho` in `C_N`.
        p_mat_cn (np.ndarray): Commutant flavor projection matrix on `C_N`.
        ext_slot (dict[int, int]): Mapping from refined external unitary node
            ID to packed variable slot index.
        tail_off (int): Starting packed variable slot index for tail Cartan
            fugacities.
        total_vars (int): Total number of packed flavor variables.
        zero_y (tuple[int, ...]): Zero flavor-exponent tuple of length
            `total_vars`.
        fug_syms (list[sp.Symbol]): Ordered flavor fugacity symbols.
        order_2x (int): Twice the truncation bound `int(round(2 * order))`.
        clean_order (int | float): Validated conformal-dimension truncation
            bound.
        double_charge (bool): Whether to double `U(1)_R` grading exponents.
        g_sym (sp.Symbol): Grading variable symbol.
        fugacities (Any): Optional custom fugacity mapping or sequence.

    Returns:
        SeriesResult: Graded Coulomb branch Hilbert series after Case B2
        gluing and fugacity finalization.
    """
    graph = quiver.graph
    alg_cn = spec_cn.rs_bourbaki.algebra
    cart_cn = spec_cn.rs_bourbaki.cartan_matrix
    r_cn = spec_cn.rs_bourbaki.rank
    d_cn = tuple(int(x) for x in orb_cn.weighted_dynkin)
    r_f_tail = int(p_mat_cn.shape[0])

    # Precompute tail (1 - t)^r K_rho^{C_N} and zero-flux series
    pe_t: list[dict[tuple[int, ...], int]] = [{} for _ in range(order_2x + 1)]
    for rt_s, rt_d in zip(
        spec_cn.rs_bourbaki.get_positive_roots_simple(),
        spec_cn.rs_bourbaki.get_positive_roots_dynkin(),
        strict=True,
    ):
        gr = sum(rt_s[i] * d_cn[i] for i in range(r_cn))
        if r_f_tail > 0:
            loc_y = (p_mat_cn @ np.array(rt_d, dtype=int)).tolist()
            yw = (0,) * tail_off + tuple(loc_y)
        else:
            yw = zero_y
        if 1 <= gr + 2 <= order_2x:
            pe_t[gr + 2][yw] = pe_t[gr + 2].get(yw, 0) + 1
        if 1 <= gr <= order_2x:
            pe_t[gr][yw] = pe_t[gr].get(yw, 0) - 1
        if 1 <= 2 - gr <= order_2x:
            nyw = tuple(-x for x in yw) if total_vars > 0 else zero_y
            pe_t[2 - gr][nyw] = pe_t[2 - gr].get(nyw, 0) + 1
    for idx_d in range(order_2x + 1):
        pe_t[idx_d] = {k: v for k, v in pe_t[idx_d].items() if v != 0}
    pref_cn = PolySeries(pe_t, order=order_2x).pe(order=order_2x)

    pe_z = [dict(d) for d in pe_t]
    if order_2x >= 2 and r_cn > 0:
        pe_z[2][zero_y] = pe_z[2].get(zero_y, 0) + r_cn
    for cd in _subdiagram_casimir_degrees(alg_cn, (True,) * r_cn):
        if 2 * cd <= order_2x:
            pe_z[2 * cd][zero_y] = pe_z[2 * cd].get(zero_y, 0) - 1
    for idx_d in range(order_2x + 1):
        pe_z[idx_d] = {k: v for k, v in pe_z[idx_d].items() if v != 0}
    zero_cn = PolySeries(pe_z, order=order_2x).pe(order=order_2x)

    omega_rho = np.round(
        np.linalg.solve(cart_cn, np.array(d_cn, dtype=float))
    ).astype(int)
    omega_reg = np.round(np.linalg.solve(cart_cn, np.full(r_cn, 2.0))).astype(
        int
    )
    is_null = all(int(w) == 0 for w in omega_rho)
    chi_cache: dict[
        tuple[int, ...], list[tuple[int, tuple[int, ...], int]]
    ] = {}
    tail_cache: dict[tuple[tuple[int, ...], int], PolySeries | None] = {}

    def _eval_tail(n_orth: tuple[int, ...], cap_2x: int) -> PolySeries | None:
        """Evaluate cached `T_rho[SO(2N+1)]` series at `n_orth`.

        Args:
            n_orth (tuple[int, ...]): Dominant orthogonal background flux tuple
                on `C_N`.
            cap_2x (int): Maximum `tau`-degree truncation cap.

        Returns:
            PolySeries | None: Truncated `T_rho[SO(2N+1)]` Hall--Littlewood
            series up to `cap_2x`, or `None` if its minimum degree exceeds
            `cap_2x`.
        """
        if all(x == 0 for x in n_orth):
            return PolySeries(zero_cn.coeffs[: cap_2x + 1], order=cap_2x)
        dyn_c = tuple(n_orth[i] - n_orth[i + 1] for i in range(r_cn - 1)) + (
            n_orth[r_cn - 1],
        )
        delta_n = int(np.dot(dyn_c, omega_reg))
        min_tau = delta_n - int(np.dot(dyn_c, omega_rho))
        if min_tau > cap_2x:
            return None
        key_t = (dyn_c, cap_2x)
        if key_t in tail_cache:
            return tail_cache[key_t]
        rem_t = (
            max(0, (cap_2x - min(0, min_tau)) // 2)
            if min_tau < 0
            else (cap_2x - min_tau) // 2
        )
        f_terms, _ = _expand_kostant_f_poly(
            alg_cn, (False,) * r_cn, rem_t, 250_000
        )
        irrep_by_t: list[dict[tuple[int, ...], int]] = [
            {} for _ in range(rem_t + 1)
        ]
        for beta, t_pairs in f_terms.items():
            v_vec = [dyn_c[i] - beta[i] + 1 for i in range(r_cn)]
            mu, sgn = _straighten_bourbaki(v_vec, cart_cn)
            if mu is None:
                continue
            for td, cf in t_pairs:
                if td <= rem_t:
                    b_td = irrep_by_t[td]
                    b_td[mu] = b_td.get(mu, 0) + sgn * cf

        psi_c: list[dict[tuple[int, ...], int]] = [
            {} for _ in range(cap_2x + 1)
        ]
        for td, bucket in enumerate(irrep_by_t):
            for mu, c_irrep in bucket.items():
                if c_irrep == 0:
                    continue
                if mu not in chi_cache:
                    if r_f_tail == 0 and is_null:
                        chi_cache[mu] = [
                            (0, zero_y, _irrep_bourbaki_dim(alg_cn, mu))
                        ]
                    else:
                        entries: list[tuple[int, tuple[int, ...], int]] = []
                        for wt_b, mult in _irrep_bourbaki_weights(alg_cn, mu):
                            c_deg = sum(
                                wt_b[i] * int(omega_rho[i]) for i in range(r_cn)
                            )
                            if r_f_tail > 0:
                                loc_y = (
                                    p_mat_cn @ np.array(wt_b, dtype=int)
                                ).tolist()
                                yw = (0,) * tail_off + tuple(loc_y)
                            else:
                                yw = zero_y
                            entries.append((c_deg, yw, mult))
                        chi_cache[mu] = entries
                for c_deg, yw, mult in chi_cache[mu]:
                    tot_d = delta_n + 2 * td + c_deg
                    if 0 <= tot_d <= cap_2x:
                        dst = psi_c[tot_d]
                        dst[yw] = dst.get(yw, 0) + c_irrep * mult
        for idx_d in range(cap_2x + 1):
            psi_c[idx_d] = {k: v for k, v in psi_c[idx_d].items() if v != 0}
        pref_tr = PolySeries(pref_cn.coeffs[: cap_2x + 1], order=cap_2x)
        res_ps = pref_tr * PolySeries(psi_c, order=cap_2x)
        tail_cache[key_t] = res_ps
        return res_ps

    flux_domains = [
        _gen_dominant_ext_fluxes(
            graph.nodes[w]["data"].algebra,
            1
            if graph.nodes[w]["data"].algebra == "SO"
            else int(graph.nodes[w]["data"].rank),
            node_coord_bounds[w],
        )
        for w in ordered_ext
    ]
    n_ext = len(ordered_ext)
    pos_of = {w: idx for idx, w in enumerate(ordered_ext)}
    prior_edges: list[
        list[tuple[int, list[tuple[int, int, int]], str, str]]
    ] = [[] for _ in range(n_ext)]
    for u_e, v_e, chs in gg_edges:
        pu, pv = pos_of[u_e], pos_of[v_e]
        au = graph.nodes[u_e]["data"].algebra
        av = graph.nodes[v_e]["data"].algebra
        if pu < pv:
            prior_edges[pv].append((pu, chs, au, av))
        else:
            ch_sw = [(mc, qv, qu) for mc, qu, qv in chs]
            prior_edges[pu].append((pv, ch_sw, av, au))

    sum_kq = sum(k_a * q_a for k_a, q_a in bridge_map.values())
    pad_zeros = [0] * (n_c - sum_kq)
    accum_coeffs: list[dict[tuple[int, ...], int]] = [
        {} for _ in range(order_2x + 1)
    ]
    cur_fluxes: list[tuple[int, ...]] = [() for _ in range(n_ext)]

    def _dfs(pos: int, acc_d2_ext: int) -> None:
        """Recursively sum external Weyl-chamber fluxes on `ordered_ext`.

        Args:
            pos (int): Current index in `ordered_ext`.
            acc_d2_ext (int): Accumulated `2 * Delta` contribution from
                external nodes `ordered_ext[:pos]`.
        """
        if pos == n_ext:
            eigs: list[int] = list(pad_zeros)
            for idx_b, w_b in enumerate(ordered_ext):
                if w_b in bridge_map:
                    _, q_a = bridge_map[w_b]
                    for uc in cur_fluxes[idx_b]:
                        eigs.extend([abs(uc)] * q_a)
            eigs.sort(reverse=True)
            n_orth = tuple(eigs)
            lb_t = sum(lb_w[i] * n_orth[i] for i in range(n_c))
            if acc_d2_ext + lb_t > order_2x:
                return
            rem_cap = order_2x - acc_d2_ext
            tail_ps = _eval_tail(n_orth, rem_cap)
            if tail_ps is None:
                return
            ext_cas: PolySeries | None = None
            for idx_w, w_u in enumerate(ordered_ext):
                pw = _unitary_casimir_ps(
                    cur_fluxes[idx_w],
                    graph.nodes[w_u]["data"].algebra,
                    rem_cap,
                    zero_y,
                )
                ext_cas = pw if ext_cas is None else ext_cas * pw
            assert ext_cas is not None
            comb_ps = ext_cas * tail_ps
            z_sh = [0] * total_vars
            for idx_w, w_u in enumerate(ordered_ext):
                sl = ext_slot.get(w_u)
                if sl is not None:
                    z_sh[sl] = sum(cur_fluxes[idx_w])
            has_zsh = any(x != 0 for x in z_sh)
            for d_loc in range(rem_cap + 1):
                b_loc = comb_ps.coeffs[d_loc]
                if not b_loc:
                    continue
                dst = accum_coeffs[acc_d2_ext + d_loc]
                for ky, cv in b_loc.items():
                    eky = (
                        tuple(ky[s] + z_sh[s] for s in range(total_vars))
                        if has_zsh
                        else ky
                    )
                    nv = dst.get(eky, 0) + cv
                    if nv != 0:
                        dst[eky] = nv
                    else:
                        dst.pop(eky, None)
            return

        w_cur = ordered_ext[pos]
        alg_cur = graph.nodes[w_cur]["data"].algebra
        fl_cur = flav_terms[w_cur]
        pr_cur = prior_edges[pos]
        is_br = w_cur in bridge_map

        for u_vec in flux_domains[pos]:
            if is_br:
                max_abs_u = max((abs(x) for x in u_vec), default=0)
                if acc_d2_ext + lb_w[0] * max_abs_u > order_2x:
                    continue
            d2_loc = 0
            if alg_cur != "SO":
                k_l = len(u_vec)
                for c_i in range(k_l):
                    for d_i in range(c_i + 1, k_l):
                        d2_loc -= 2 * (u_vec[c_i] - u_vec[d_i])
            for mf, qw, _, _ in fl_cur:
                d2_loc += mf * sum(abs(qw * x) for x in u_vec)
            for p_idx, chs, alg_p, _ in pr_cur:
                p_vec = cur_fluxes[p_idx]
                if alg_p == "SO" and alg_cur == "SO":
                    for mc, qp, qc in chs:
                        d2_loc += mc * (
                            abs(qp * p_vec[0] + qc * u_vec[0])
                            + abs(qp * p_vec[0] - qc * u_vec[0])
                        )
                else:
                    for mc, qp, qc in chs:
                        for xp in p_vec:
                            for xc in u_vec:
                                d2_loc += mc * abs(qp * xp - qc * xc)
            cur_fluxes[pos] = u_vec
            _dfs(pos + 1, acc_d2_ext + d2_loc)

    _dfs(0, 0)
    for idx_d in range(order_2x + 1):
        accum_coeffs[idx_d] = {
            k: v for k, v in accum_coeffs[idx_d].items() if v != 0
        }
    tot_ps = PolySeries(accum_coeffs, order=order_2x)
    tau_exprs = _polyseries_to_tau_exprs(tot_ps, fug_syms, order_2x)
    sr = _wrap_2x_series_result(
        tau_exprs,
        fug_syms,
        g_sym,
        clean_order,
        order_2x,
        double_charge,
        branch="coulomb",
    )
    return _finalize_mode_b_series_result(
        quiver,
        sr,
        order=clean_order,
        fugacities=fugacities,
        double_charge=double_charge,
    )


def _finalize_mode_b_series_result(
    quiver: Any,
    sr: SeriesResult,
    *,
    order: int | float,
    fugacities: Any,
    double_charge: bool,
) -> SeriesResult:
    """Apply `fugacities` substitutions and `free_twisted_hypers` to `sr`.

    Args:
        quiver (Any): Source `Quiver` object carrying node IDs and optional
            `free_twisted_hypers` metadata.
        sr (SeriesResult): Raw Mode B Coulomb branch `SeriesResult`.
        order (int | float): Conformal-dimension truncation bound.
        fugacities (Any): Optional custom fugacity mapping or sequence.
        double_charge (bool): Whether `U(1)_R` grading exponents are doubled.

    Returns:
        SeriesResult: Finalized `SeriesResult` with mapped `node_fugacities`
        and convolved free twisted hypermultiplets.
    """
    expr = sr.expr
    g_sym = sr.grading_var
    out_fugs = list(sr.fugacities)
    if fugacities is not None and out_fugs:
        sub_d: dict[Any, Any] = {}
        if isinstance(fugacities, Mapping):
            for k, v in fugacities.items():
                v_e = (
                    sp.Symbol(v, positive=True)
                    if isinstance(v, str)
                    else sp.sympify(v)
                )
                if isinstance(k, numbers.Integral) and not isinstance(k, bool):
                    sub_d[sp.Symbol(f"z{int(k)}", positive=True)] = v_e
                    sub_d[sp.Symbol(f"x{int(k)}", positive=True)] = v_e
                elif isinstance(k, str):
                    sub_d[sp.Symbol(k, positive=True)] = v_e
                    sub_d[sp.Symbol(k)] = v_e
        elif isinstance(fugacities, Sequence) and not isinstance(
            fugacities, (str, bytes)
        ):
            seq_f = _resolve_fugacity_list(
                fugacities, len(out_fugs), "x", g_sym
            )
            sub_d = dict(zip(out_fugs, seq_f, strict=True))
        if sub_d:
            expr = sp.expand(expr.xreplace(sub_d))
            out_fugs = sorted(
                [s for s in expr.free_symbols if s != g_sym],
                key=lambda s: s.name,
            )

    node_fugs: dict[int, tuple[sp.Symbol, ...]] = {}
    x_groups: dict[int, list[tuple[int, sp.Symbol]]] = {}
    q_graph = getattr(quiver, "graph", None)
    for sym in out_fugs:
        if not isinstance(sym, sp.Symbol):
            continue
        if sym.name.startswith("z") and sym.name[1:].isdigit():
            node_fugs[int(sym.name[1:])] = (sym,)
        else:
            m_x = re.match(r"^x(\d+)(?:_(\d+))?$", sym.name)
            if m_x is not None:
                hu = int(m_x.group(1))
                if q_graph is None or hu in q_graph:
                    x_groups.setdefault(hu, []).append(
                        (int(m_x.group(2) or 1), sym)
                    )
    for hu, pairs_u in sorted(x_groups.items()):
        pairs_u.sort(key=lambda item: item[0])
        node_fugs[hu] = tuple(s for _, s in pairs_u)
    eff_ord = (
        sr.order
        if sr.order is not None
        else (int(round(2 * order)) if double_charge else order)
    )
    sr_out = SeriesResult(
        expr,
        grading_var=g_sym,
        fugacities=tuple(out_fugs),
        order=eff_ord,
        branch="coulomb",
        node_fugacities=node_fugs if node_fugs else None,
        double_charge=double_charge,
    )
    k_ft = int(getattr(quiver, "free_twisted_hypers", 0))
    if k_ft > 0:
        sr_out = sr_out.convolve_free_hypers(
            k_ft,
            quotient=getattr(quiver, "free_twisted_hypers_quotient", None),
            order=sr_out.order,
        )
    return sr_out


def _try_evaluate_mode_b_coulomb_hs(
    quiver: Any,
    *,
    order: int | float,
    method: str,
    eff_refined: Any,
    unrefine_nodes: Any = None,
    fugacities: Any = None,
    double_charge: bool = False,
    half_integer: Any = None,
    cyclic_quotient: Any = None,
    baryonic_flux: Any = None,
    decoupling_node: Any = None,
    max_flux: Any = None,
    max_mem_gb: float = 0.0,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
    num_cpus: int = 1,
    force_dfs: bool = False,
    ungauge_mode: str = "standard",
    warn: bool = True,
) -> SeriesResult | None:
    """Attempt Mode B standalone `T_rho^sigma` or `[SO(2N+1)]`-bridge eval.

    Args:
        quiver (Any): Candidate 3d `N=4` `Quiver` object.
        order (int | float): Conformal-dimension truncation bound.
        method (str): Evaluation strategy (`"auto"`, `"monopole"`, or
            `"hall_littlewood"`).
        eff_refined (Any): Effective refinement selector (`bool`, `"w"`, or
            whitelist of node IDs).
        unrefine_nodes (Any, optional): Node ID or collection of node IDs to
            unrefine. Defaults to `None`.
        fugacities (Any, optional): Optional custom fugacity mapping or
            sequence. Defaults to `None`.
        double_charge (bool, optional): Whether to double `U(1)_R` grading
            exponents. Defaults to `False`.
        half_integer (Any, optional): Half-integer magnetic flux selector.
            Defaults to `None`.
        cyclic_quotient (Any, optional): Global cyclic quotient order. Defaults
            to `None`.
        baryonic_flux (Any, optional): Baryonic magnetic flux selector.
            Defaults to `None`.
        decoupling_node (Any, optional): Explicit `U(1)` decoupling node
            override. Defaults to `None`.
        max_flux (Any, optional): Explicit magnetic flux cutoff override.
            Defaults to `None`.
        max_mem_gb (float, optional): Monopole DP memory budget (unused in
            Mode B). Defaults to `0.0`.
        dp_width_threshold (int, optional): Monopole DP treewidth threshold
            (unused in Mode B). Defaults to `5`.
        dp_state_threshold (int, optional): Monopole DP state count threshold
            (unused in Mode B). Defaults to `1000000`.
        num_cpus (int, optional): Worker count (unused in Mode B). Defaults to
            `1`.
        force_dfs (bool, optional): Monopole DFS override (unused in Mode B).
            Defaults to `False`.
        ungauge_mode (str, optional): Overall `U(1)` ungauging mode (unused in
            Mode B). Defaults to `"standard"`.
        warn (bool, optional): Whether to emit mirror-fallback warnings.
            Defaults to `True`.

    Returns:
        SeriesResult | None: Graded Coulomb branch `SeriesResult` when Mode B
        applies, or `None` to fall back to the monopole engine.

    Raises:
        ValueError: If `method` is not `"auto"`, `"monopole"`, or
            `"hall_littlewood"`, or if `order` is invalid.
    """
    _ = (
        max_mem_gb,
        dp_width_threshold,
        dp_state_threshold,
        num_cpus,
        force_dfs,
        ungauge_mode,
    )
    if not isinstance(method, str) or method not in (
        "auto",
        "monopole",
        "hall_littlewood",
    ):
        raise ValueError(
            "method must be 'auto', 'monopole', or 'hall_littlewood', "
            f"got {method!r}."
        )
    if method == "monopole":
        return None
    if (
        cyclic_quotient not in (None, 1)
        or baryonic_flux not in (None, False)
        or max_flux is not None
    ):
        return None

    import networkx as nx

    graph = getattr(quiver, "graph", None)
    if graph is None or graph.number_of_nodes() == 0:
        return None
    g_comps = [
        c
        for c in nx.connected_components(graph)
        if any(
            not getattr(graph.nodes[u]["data"], "is_flavor", False) for u in c
        )
    ]
    if len(g_comps) != 1:
        return None

    is_cont_ref = bool(eff_refined) and eff_refined != "w"
    b1 = _try_invert_standalone_t_rho_sigma(quiver)
    if b1 is not None and decoupling_node in (None, False):
        fam, n_dim, rho_p, sig_p, ortho_gf, is_bad, h2l = b1
        run_b1 = False
        if fam == "SO_odd" and half_integer in (None, False):
            if (
                method == "hall_littlewood"
                or is_bad
                or (ortho_gf is None and is_cont_ref and sig_p == (1,) * n_dim)
            ):
                run_b1 = True
        elif fam in ("SO_even", "USp"):
            if method == "hall_littlewood" and half_integer in (None, False):
                run_b1 = True
        elif method == "hall_littlewood" and (
            (fam == "USp_prime" and half_integer in (None, True))
            or (fam == "SU" and half_integer in (None, False))
        ):
            run_b1 = True

        if run_b1:
            order_2x, clean_order = _validate_hl_order(order)
            g_sym = sp.Symbol("t", positive=True)
            if fam == "SU" and is_cont_ref and sig_p == (1,) * n_dim:
                un_s: set[int] = set()
                if isinstance(
                    unrefine_nodes, numbers.Integral
                ) and not isinstance(unrefine_nodes, bool):
                    un_s.add(int(unrefine_nodes))
                elif isinstance(unrefine_nodes, (Sequence, set)):
                    un_s.update(int(x) for x in unrefine_nodes)
                p_set = (
                    ({int(x) for x in eff_refined} - un_s)
                    if (
                        isinstance(eff_refined, (Sequence, set))
                        and not isinstance(eff_refined, (str, bytes))
                    )
                    else (set(h2l) - un_s)
                )
                sp_tail = _HLTailSpec(
                    family="SU",
                    hl_algebra=f"A{n_dim - 1}",
                    head_dim=n_dim,
                    rho=rho_p,
                    path_head_to_leaf=tuple(h2l),
                    is_bad=False,
                    centralizer_rank=len(rho_p) - 1,
                    interior_rank_sum=sum(
                        int(graph.nodes[u]["data"].rank) for u in h2l
                    ),
                )
                _, bv = _evaluate_hl_branch_table(
                    sp_tail,
                    None,
                    [(0,) * n_dim],
                    clean_order,
                    is_refined=True,
                    pack_set=p_set,
                )
                z_syms = {
                    u: sp.Symbol(f"z{u}", positive=True) for u in sorted(p_set)
                }
                tau_map: dict[int, sp.Expr] = {}
                for d2, zdict in bv[0].items():
                    acc_e = sp.Integer(0)
                    for zk, c_v in zdict.items():
                        mon = sp.Integer(c_v)
                        for u_k, nf_v in zk:
                            mon *= z_syms[u_k] ** nf_v
                        acc_e += mon
                    tau_map[d2] = acc_e
                sr_u = _wrap_2x_series_result(
                    tau_map,
                    [z_syms[u] for u in sorted(z_syms)],
                    g_sym,
                    clean_order,
                    order_2x,
                    double_charge,
                    branch="coulomb",
                )
                return _finalize_mode_b_series_result(
                    quiver,
                    sr_u,
                    order=clean_order,
                    fugacities=fugacities,
                    double_charge=double_charge,
                )

            alg_str = (
                f"SU({n_dim})"
                if fam == "SU"
                else f"SO({n_dim})"
                if fam in ("SO_even", "SO_odd")
                else f"USp({n_dim})"
                if fam == "USp"
                else f"USp'({n_dim})"
            )
            head_u = h2l[0]
            r_f_est = (
                len(rho_p) - 1
                if fam == "SU"
                else sum(m // 2 for m in collections.Counter(rho_p).values())
            )
            def_fugs = (
                [
                    _hl_fugacity_symbol_name(head_u, c_i, r_f_est)
                    for c_i in range(r_f_est)
                ]
                if (is_cont_ref and r_f_est > 0 and fam != "USp_prime")
                else None
            )
            sr_b1 = t_rho_sigma_coulomb_hs(
                alg_str,
                rho=list(rho_p),
                sigma=list(sig_p),
                ortho_global_form=ortho_gf,
                order=clean_order,
                refined=is_cont_ref,
                fugacities=def_fugs,
                double_charge=double_charge,
                warn=warn,
            )
            return _finalize_mode_b_series_result(
                quiver,
                sr_b1,
                order=clean_order,
                fugacities=fugacities,
                double_charge=double_charge,
            )

    if half_integer in (None, False) and not (
        isinstance(decoupling_node, numbers.Integral)
        and not isinstance(decoupling_node, bool)
    ):
        b2 = _detect_so_odd_bridge_decomposition(quiver)
        if b2 is not None:
            t_path, n_c, rho_b2, bridges, ext_g, sp_fl = b2
            return _evaluate_so_odd_bridge_gluing(
                quiver,
                t_path,
                n_c,
                rho_b2,
                bridges,
                ext_g,
                sp_fl,
                order=order,
                eff_refined=eff_refined,
                unrefine_nodes=unrefine_nodes,
                fugacities=fugacities,
                double_charge=double_charge,
            )
    return None
