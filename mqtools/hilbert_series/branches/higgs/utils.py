"""Auxiliary polynomials and Dynkin representation helpers for Higgs branches.

Provides residue polynomial classes and Dynkin label generators for fundamental
and adjoint representations of classical and exceptional gauge algebras.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import numpy as np
import sympy as sp

from mqtools.hilbert_series.result import SeriesResult
from mqtools.liealgebras import (
    adjoint_highest_weight,
    canonicalize_algebra,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
    get_conjugate_weight,
)
from mqtools.liealgebras.characters import irrep_character


# IEEE-754 float64 tolerances scaled above Newton--Girard plethystic exponential
# accumulation noise (~1e-15..1e-13):
#   _ZERO_PRUNE_TOL : prune canceled floating-point coefficients near 0
#   _IMAG_TOL       : strip negligible imaginary parts after root-of-unity sums
#   _INT_ROUND_TOL  : snap near-integer Molien--Weyl residues to exact int
#   _NEG_SYZYGY_TOL : flag genuinely negative F-term over-subtraction (< -1e-7)
_ZERO_PRUNE_TOL: float = 1e-12
_IMAG_TOL: float = 1e-10
_INT_ROUND_TOL: float = 1e-9
_NEG_SYZYGY_TOL: float = -1e-7


def _normalize_fugacity_list(fugacities: Any) -> list[Any]:
    """Normalize a fugacity specification into a list of SymPy expressions.

    Args:
        fugacities (Any): Comma/space-separated string, single symbol or
            scalar expression, or sequence of symbols/expressions.

    Returns:
        list[Any]: List of `sympy.Symbol` or `sympy.Expr` items.
    """
    if fugacities is None:
        return []
    if isinstance(fugacities, str):
        tokens = [
            tok.strip()
            for tok in re.split(r"[,\s]+", fugacities)
            if tok.strip()
        ]
        return [sp.Symbol(tok, positive=True) for tok in tokens]
    if isinstance(fugacities, (sp.Basic, int, float)):
        return [sp.sympify(fugacities)]
    if isinstance(fugacities, Sequence):
        res: list[Any] = []
        for item in fugacities:
            if isinstance(item, str):
                res.extend(_normalize_fugacity_list(item))
            elif isinstance(item, (sp.Basic, int, float)):
                res.append(sp.sympify(item))
            else:
                res.append(item)
        return res
    return [fugacities]


def _clean_scalar_coeff(val: Any, tol: float = _INT_ROUND_TOL) -> Any:
    """Clean near-integer float or complex coefficients to exact integers.

    Args:
        val (Any): Numerical or symbolic coefficient.
        tol (float, optional): Numerical rounding tolerance. Defaults to
            `_INT_ROUND_TOL` (`1e-9`).

    Returns:
        Any: Exact `int` when within `tol` of an integer, otherwise cleaned
            float, complex, or SymPy expression.
    """
    if isinstance(val, (int, sp.Integer)):
        return int(val)
    if isinstance(val, complex):
        if abs(val.imag) < tol:
            real_v = val.real
            if abs(real_v - round(real_v)) < tol:
                return int(round(real_v))
            return real_v
        return val
    if isinstance(val, (float, sp.Float)):
        fval = float(val)
        if abs(fval - round(fval)) < tol:
            return int(round(fval))
        return fval
    return val


def _normalize_ortho_group_spec(alg_clean: str) -> str:
    """Normalize `O+/-` and `Pin+/-` group strings to their `SO(N)` Lie form.

    Args:
        alg_clean (str): Stripped algebra or group identifier string.

    Returns:
        str: Group identifier with disconnected `O+/-` / `Pin+/-` prefixes
        rewritten as `SO`.
    """
    return re.sub(
        r"^(?:O\s*[+-]?|Pin\s*[+-]?)\s*\(",
        "SO(",
        alg_clean,
        flags=re.IGNORECASE,
    )


def _is_b1_ortho_spec(alg_clean: str) -> bool:
    """Return True if `alg_clean` denotes `SO(3)`/`Spin(3)`/`O+-(3)`/`Pin+-(3)`.

    Args:
        alg_clean (str): Stripped algebra or group identifier string.

    Returns:
        bool: `True` when `alg_clean` matches a rank-1 odd orthogonal group or
        `B1` / `B_1`.
    """
    return bool(
        re.match(
            r"^(?:(?:SO|Spin|O\s*[+-]?|Pin\s*[+-]?)\s*\(\s*3\s*\)|B_?1)$",
            alg_clean,
            re.IGNORECASE,
        )
    )


def _is_d1_ortho_spec(alg_clean: str) -> bool:
    """Return True if `alg_clean` denotes `SO(2)`/`Spin(2)`/`O+-(2)`/`Pin+-(2)`.

    Args:
        alg_clean (str): Stripped algebra or group identifier string.

    Returns:
        bool: `True` when `alg_clean` matches a rank-1 even orthogonal group or
        `D1` / `D_1`.
    """
    return bool(
        re.match(
            r"^(?:(?:SO|Spin|O\s*[+-]?|Pin\s*[+-]?)\s*\(\s*2\s*\)|D_?1)$",
            alg_clean,
            re.IGNORECASE,
        )
    )


def _validate_cartan_family_and_rank(fam: str, rk: int, algebra: str) -> None:
    """Validate that `(fam, rk)` lies in the Cartan classification domain.

    Args:
        fam (str): Normalized family code (`"A"`..`"G"` or abelian `"U"`).
        rk (int): Integer Cartan rank (`0` for abelian `"U"` or trivial `"A"`).
        algebra (str): Original algebra specification for error diagnostics.

    Raises:
        ValueError: If `(fam, rk)` is outside the valid Cartan rank domain.
    """
    if fam == "U":
        if rk != 0:
            raise ValueError(
                f"Invalid rank {rk} for abelian algebra {algebra!r}."
            )
        return
    if fam == "A":
        if rk < 0:
            raise ValueError(
                f"Cartan family 'A' requires rank >= 0, got {rk} "
                f"(from {algebra!r})."
            )
        return
    if fam in ("B", "C", "D"):
        if rk < 1:
            raise ValueError(
                f"Cartan family {fam!r} requires rank >= 1, got {rk} "
                f"(from {algebra!r})."
            )
        return
    if fam == "E":
        if rk not in (6, 7, 8):
            raise ValueError(
                f"Exceptional Cartan family 'E' requires rank in {{6, 7, 8}}, "
                f"got {rk} (from {algebra!r})."
            )
        return
    if fam == "F":
        if rk != 4:
            raise ValueError(
                f"Exceptional Cartan family 'F' requires rank == 4, got {rk} "
                f"(from {algebra!r})."
            )
        return
    if fam == "G":
        if rk != 2:
            raise ValueError(
                f"Exceptional Cartan family 'G' requires rank == 2, got {rk} "
                f"(from {algebra!r})."
            )
        return
    raise ValueError(f"Unrecognized algebra specification {algebra!r}.")


def _resolve_algebra_family_and_rank(
    algebra: str,
    rank: int | str | None,
    irrep: str,
) -> tuple[str, int, str]:
    """Resolve `(algebra, rank, irrep)` into `(family, rank_int, irrep_str)`.

    When `rank` is an integer, Cartan letters `"A"`..`"G"` interpret `rank` as
    the Cartan rank `r`, `"U"` and `"SU"` interpret `rank` as the defining
    dimension `N` (`SU(N) = A_{N-1}`, matching `haar_measure`), and `"USp"` /
    `"SO"` interpret `rank` as the Cartan rank `r` (`C_r` / `D_r`).

    Args:
        algebra (str): Cartan family letter (`"A"`..`"G"`), Cartan label
            (`"A2"`, `"E6"`), or group name (`"SU(3)"`, `"U(3)"`, `"O+(4)"`,
            `"Pin+(4)"`, `"SO(5)"`).
        rank (int | str | None): Integer parameter, or `irrep` string when
            `algebra` already encodes the rank.
        irrep (str): Representation selector (`"fundamental"`,
            `"antifundamental"`, `"adjoint"`, or `"trivial"`).

    Returns:
        tuple[str, int, str]: Normalized `(family, rank_int, irrep_str)`.

    Raises:
        ValueError: If `algebra` is unrecognized, has an invalid Cartan rank,
            conflicts with an explicit `rank`, or is a multi-factor composite
            direct sum without a single simple Dynkin highest weight.
    """
    if not isinstance(algebra, str) or not algebra.strip():
        raise ValueError(f"Unrecognized algebra specification {algebra!r}.")
    eff_irrep = irrep
    eff_rank = rank
    if isinstance(rank, str):
        eff_irrep = rank
        eff_rank = None

    alg_clean = algebra.strip()
    norm_alg = _normalize_ortho_group_spec(alg_clean)
    m_cartan_raw = re.fullmatch(r"([A-Za-z])_?(\d+)", alg_clean)
    if m_cartan_raw and m_cartan_raw.group(1).upper() in "ABCDEFG":
        _validate_cartan_family_and_rank(
            m_cartan_raw.group(1).upper(),
            int(m_cartan_raw.group(2)),
            algebra,
        )

    if eff_rank is None:
        if _is_b1_ortho_spec(alg_clean):
            return "B", 1, eff_irrep
        if _is_d1_ortho_spec(alg_clean):
            return "D", 1, eff_irrep
        can = canonicalize_algebra(norm_alg)
        if can == "A0":
            return "A", 0, eff_irrep
        if can == "U1":
            return "U", 0, eff_irrep
        if " + " in can:
            parts = [p.strip() for p in can.split(" + ") if p.strip()]
            if all(p in ("U1", "A0") for p in parts):
                fam_ab = "U" if "U1" in parts else "A"
                return fam_ab, 0, eff_irrep
            if (
                len(parts) != 2
                or parts[1] != "U1"
                or not re.fullmatch(r"A[1-9]\d*", parts[0])
            ):
                raise ValueError(
                    f"Composite direct-sum algebra {algebra!r} ({can!r}) does "
                    "not have a single simple Dynkin highest weight."
                )
            can = parts[0]
        if len(can) < 2 or can[0] not in "ABCDEFG":
            raise ValueError(f"Unrecognized algebra specification {algebra!r}.")
        try:
            parsed_rk = int(can[1:])
        except ValueError as exc:
            raise ValueError(
                f"Unrecognized algebra specification {algebra!r}."
            ) from exc
        _validate_cartan_family_and_rank(can[0], parsed_rk, algebra)
        return can[0], parsed_rk, eff_irrep

    if isinstance(eff_rank, bool) or not isinstance(
        eff_rank, (int, np.integer)
    ):
        raise ValueError(
            f"rank must be an integer or irrep string, got {eff_rank!r}."
        )
    rk_int = int(eff_rank)
    alg_up = re.sub(r"\s+", "", alg_clean).upper()
    if alg_up == "U":
        if rk_int < 1:
            raise ValueError(f"U(N) requires N >= 1, got {rk_int}.")
        if rk_int == 1:
            return "U", 0, eff_irrep
        return "A", rk_int - 1, eff_irrep
    if alg_up == "SU":
        if rk_int < 1:
            raise ValueError(f"SU(N) requires N >= 1, got {rk_int}.")
        return (
            ("A", 0, eff_irrep) if rk_int == 1 else ("A", rk_int - 1, eff_irrep)
        )
    if len(alg_clean) == 1 and alg_up in "ABCDEFG":
        _validate_cartan_family_and_rank(alg_up, rk_int, algebra)
        return alg_up, rk_int, eff_irrep
    if _is_b1_ortho_spec(alg_clean):
        if rk_int != 1:
            raise ValueError(
                f"Conflicting rank={rk_int} for rank-1 algebra {algebra!r}."
            )
        return "B", 1, eff_irrep
    if _is_d1_ortho_spec(alg_clean):
        if rk_int != 1:
            raise ValueError(
                f"Conflicting rank={rk_int} for rank-1 algebra {algebra!r}."
            )
        return "D", 1, eff_irrep
    if alg_up in ("USP", "SP"):
        if rk_int < 0:
            raise ValueError(f"USp requires rank >= 0, got {rk_int}.")
        return ("A", 0, eff_irrep) if rk_int == 0 else ("C", rk_int, eff_irrep)
    if alg_up in ("SO", "SPIN", "O", "O+", "O-", "PIN", "PIN+", "PIN-"):
        if rk_int < 0:
            raise ValueError(f"SO requires rank >= 0, got {rk_int}.")
        return ("A", 0, eff_irrep) if rk_int == 0 else ("D", rk_int, eff_irrep)

    can = canonicalize_algebra(norm_alg)
    if " + " in can:
        parts = [p.strip() for p in can.split(" + ") if p.strip()]
        if all(p in ("U1", "A0") for p in parts):
            can = "U1" if "U1" in parts else "A0"
        elif (
            len(parts) != 2
            or parts[1] != "U1"
            or not re.fullmatch(r"A[1-9]\d*", parts[0])
        ):
            raise ValueError(
                f"Composite direct-sum algebra {algebra!r} ({can!r}) does not "
                "have a single simple Dynkin highest weight."
            )
        else:
            can = parts[0]
    if can == "A0":
        expected_fam, expected_rk = "A", 0
    elif can == "U1":
        expected_fam, expected_rk = "U", 0
    else:
        if len(can) < 2 or can[0] not in "ABCDEFG":
            raise ValueError(f"Unrecognized algebra specification {algebra!r}.")
        try:
            expected_rk = int(can[1:])
        except ValueError as exc:
            raise ValueError(
                f"Unrecognized algebra specification {algebra!r}."
            ) from exc
        expected_fam = can[0]
    if rk_int != expected_rk:
        raise ValueError(
            f"Conflicting rank={rk_int} for algebra {algebra!r} "
            f"(expected {expected_rk})."
        )
    _validate_cartan_family_and_rank(expected_fam, expected_rk, algebra)
    return expected_fam, expected_rk, eff_irrep


def get_dynkin(
    algebra: str,
    rank: int | str | None = None,
    irrep: str = "fundamental",
    slansky: bool = False,
) -> list[int]:
    """Returns the Dynkin labels for a given representation.

    Args:
        algebra (str): The algebra family
            (`'A'`, `'B'`, `'C'`, `'D'`, `'E'`, `'F'`, `'G'`) or a full
            algebra/group identifier (`'A2'`, `'SU(3)'`, `'U(3)'`, `'E6'`).
        rank (int | str | None, optional): The rank of the algebra, or the
            `irrep` selector string when `algebra` already specifies the
            rank. Defaults to `None`.
        irrep (str, optional): `'fundamental'`, `'antifundamental'`, or
            `'adjoint'`. Defaults to `'fundamental'`.
        slansky (bool, optional): If True, returns the labels in the
            Slansky convention. Defaults to `False`.

    Returns:
        list[int]: The Dynkin labels.

    Raises:
        ValueError: If `irrep` or `(algebra, rank)` is unsupported.
    """
    fam, rk, eff_irrep = _resolve_algebra_family_and_rank(algebra, rank, irrep)
    ir_clean = str(eff_irrep).strip().lower()
    if ir_clean in ("trivial", "singlet"):
        return [0] * rk
    if ir_clean in ("adjoint", "adj"):
        is_adj = True
        is_anti = False
    elif ir_clean in ("fundamental", "fund", "vector", "defining"):
        is_adj = False
        is_anti = False
    elif ir_clean in ("antifundamental", "antifund", "conjugate", "bar"):
        is_adj = False
        is_anti = True
    else:
        raise ValueError(f"Unsupported representation {eff_irrep!r}.")

    if rk == 0:
        return []

    alg_str = f"{fam}{rk}"

    if alg_str == "D1":
        return [0] if is_adj else [1]

    if is_adj:
        if alg_str == "D2":
            raise ValueError(
                "The adjoint representation of D2 (SO(4) ~= SU(2) x SU(2)) is "
                "reducible ([2, 0] + [0, 2]) and has no single Dynkin highest "
                "weight; use adjoint_character('D2') instead."
            )
        return list(adjoint_highest_weight(alg_str, slansky=slansky))

    # Build fundamental (defining vector) representation in Bourbaki
    dynkin = [0] * rk
    if fam == "A":
        dynkin[0] = 1
    elif fam == "B":
        if rk == 1:
            dynkin[0] = 2
        else:
            dynkin[0] = 1
    elif fam == "C":
        dynkin[0] = 1
    elif fam == "D":
        if rk == 2:
            dynkin[0] = 1
            dynkin[1] = 1
        else:
            dynkin[0] = 1
    elif fam == "E":
        if rk == 6:
            dynkin[0] = 1
        elif rk == 7:
            dynkin[6] = 1
        elif rk == 8:
            dynkin[7] = 1
        else:
            raise ValueError(
                f"Exceptional Cartan family 'E' requires rank in {{6, 7, 8}}, "
                f"got {rk}."
            )
    elif fam == "F":
        if rk != 4:
            raise ValueError(
                f"Exceptional Cartan family 'F' requires rank == 4, got {rk}."
            )
        dynkin[3] = 1
    elif fam == "G":
        if rk != 2:
            raise ValueError(
                f"Exceptional Cartan family 'G' requires rank == 2, got {rk}."
            )
        dynkin[0] = 1

    # Dynamically conjugate if antifundamental is requested
    if is_anti:
        dynkin = list(
            get_conjugate_weight(alg_str, tuple(dynkin), slansky=False)
        )

    # Map to Slansky convention if requested
    if slansky:
        dynkin = list(dynkin_bourbaki_to_slansky(alg_str, tuple(dynkin)))

    return dynkin


def _snap_50digit_rational(val_50: sp.Expr) -> sp.Rational | None:
    """Snap a 50-digit real evaluation to an exact small-denominator rational.

    Uses a `1e-40` tolerance and `q <= 10**15` denominator cap so exact
    cyclotomic root-of-unity cancellations snap cleanly without collapsing
    genuine irrational algebraic constants.

    Args:
        val_50 (sp.Expr): Real SymPy value evaluated at 50 decimal digits.

    Returns:
        sp.Rational | None: Exact `sp.Rational` when within `1e-40` of a
            rational with denominator at most `10**15`, otherwise `None`.
    """
    tol_50 = sp.Float("1e-40")
    if abs(val_50) < tol_50:
        return sp.Integer(0)
    cand = sp.nsimplify(val_50, rational=True, tolerance=tol_50)
    if (
        cand.is_Rational
        and int(cand.q) <= 10**15
        and abs(val_50 - cand.evalf(50)) < tol_50
    ):
        return cand
    return None


def _finalize_laurent_coeff(
    rat_acc: int | sp.Rational,
    extra_terms: list[Any] | None,
) -> Any:
    """Combine exact rational and symbolic/cyclotomic monomial contributions.

    Args:
        rat_acc (int | sp.Rational): Exact accumulated integer or rational part.
        extra_terms (list[Any] | None): Additional symbolic, cyclotomic,
            complex, or floating-point terms for the same exponent key.

    Returns:
        Any: Simplified exact `int`, `sp.Rational`, round-trip-exact `complex`,
            cleaned `float`, or exact `sp.Expr`.
    """
    if not extra_terms:
        if isinstance(rat_acc, int):
            return rat_acc
        return int(rat_acc) if rat_acc.is_Integer else rat_acc

    extra = sp.Add(*extra_terms) if len(extra_terms) > 1 else extra_terms[0]
    if extra == 0:
        if isinstance(rat_acc, int):
            return rat_acc
        return int(rat_acc) if rat_acc.is_Integer else rat_acc

    if not extra.free_symbols and not extra.has(sp.Float):
        re_e, im_e = extra.as_real_imag()
        if im_e == 0 and re_e.is_Rational:
            tot_q = (
                sp.Integer(rat_acc) + re_e
                if isinstance(rat_acc, int)
                else rat_acc + re_e
            )
            return int(tot_q) if tot_q.is_Integer else tot_q
        if not (re_e.is_Rational and im_e.is_Rational):
            with contextlib.suppress(TypeError, ValueError, AttributeError):
                re_50, im_50 = extra.evalf(50).as_real_imag()
                r_re = _snap_50digit_rational(re_50)
                r_im = _snap_50digit_rational(im_50)
                if r_re is not None and r_im is not None:
                    if r_im == 0:
                        tot_q = (
                            sp.Integer(rat_acc) + r_re
                            if isinstance(rat_acc, int)
                            else rat_acc + r_re
                        )
                        return int(tot_q) if tot_q.is_Integer else tot_q
                    extra = r_re + r_im * sp.I

    total = (
        extra
        if rat_acc == 0
        else (
            sp.Integer(rat_acc) + extra
            if isinstance(rat_acc, int)
            else rat_acc + extra
        )
    )
    if total == 0:
        return 0
    if isinstance(total, sp.Integer) or getattr(total, "is_Integer", False):
        return int(total)
    if isinstance(total, sp.Rational) or getattr(total, "is_Rational", False):
        return total
    if total.free_symbols:
        return total

    if total.has(sp.Float):
        with contextlib.suppress(TypeError, ValueError, OverflowError):
            return _clean_scalar_coeff(complex(total))
        return total

    re_q, im_q = total.as_real_imag()
    if im_q == 0:
        if re_q.is_Integer:
            return int(re_q)
        if re_q.is_Rational:
            return re_q
    elif re_q.is_Rational and im_q.is_Rational:
        with contextlib.suppress(OverflowError):
            rf = float(re_q)
            imf = float(im_q)
            if (
                abs(imf) >= _INT_ROUND_TOL
                and (re_q == 0 or abs(rf) >= _INT_ROUND_TOL)
                and sp.Rational(rf) == re_q
                and sp.Rational(imf) == im_q
            ):
                return complex(rf, imf)
        return re_q + im_q * sp.I

    return total


def _laurent_expr_to_dict(
    expr: Any, fugacities: list[Any]
) -> dict[tuple[int, ...], Any]:
    """Convert a symbolic Laurent polynomial into an exponent-tuple dict.

    Args:
        expr (Any): Symbolic Laurent polynomial (`sympy.Expr` or
            `SeriesResult`).
        fugacities (list[Any]): Ordered coordinate symbols indexing the
            exponent tuples.

    Returns:
        dict[tuple[int, ...], Any]: Mapping from exponent tuples to cleaned
            numerical or exact symbolic coefficients.

    Raises:
        ValueError: If `expr` is not a Laurent polynomial with integer
            exponents in `fugacities`, or contains a non-finite scalar
            coefficient such as `oo`, `-oo`, `zoo`, or `nan`.
    """
    raw = expr.expr if hasattr(expr, "expr") else sp.sympify(expr)
    expanded = sp.expand(raw)
    n_vars = len(fugacities)
    if expanded == 0:
        return {}
    var_to_idx = {v: i for i, v in enumerate(fugacities)}
    name_to_idx = {
        (v.name if isinstance(v, sp.Symbol) else str(v)): i
        for i, v in enumerate(fugacities)
    }
    non_num_fugs = [
        v for v in fugacities if isinstance(v, sp.Basic) and not v.is_Number
    ]
    fug_free_syms = {s for v in non_num_fugs for s in v.free_symbols}
    fug_sym_names = {s.name for s in fug_free_syms}

    rat_map: dict[tuple[int, ...], int | sp.Rational] = {}
    extra_map: dict[tuple[int, ...], list[Any]] = {}

    for term in sp.Add.make_args(expanded):
        coeff, mono = term.as_coeff_Mul()
        exps = [0] * n_vars
        rem_factors: list[Any] = []
        for factor in sp.Mul.make_args(mono):
            if isinstance(factor, sp.Pow):
                base, exp = factor.as_base_exp()
                v_idx: int | None = None
                if base in var_to_idx:
                    v_idx = var_to_idx[base]
                elif isinstance(base, sp.Symbol) and base.name in name_to_idx:
                    v_idx = name_to_idx[base.name]
                if v_idx is not None:
                    if not exp.is_Integer:
                        raise ValueError(
                            f"Fugacity {base!r} has non-integer exponent "
                            f"{exp!r}; Laurent exponents must be integers."
                        )
                    exps[v_idx] += int(exp)
                else:
                    rem_factors.append(factor)
            elif factor in var_to_idx:
                exps[var_to_idx[factor]] += 1
            elif isinstance(factor, sp.Symbol) and factor.name in name_to_idx:
                exps[name_to_idx[factor.name]] += 1
            elif factor != 1:
                rem_factors.append(factor)

        for rem_f in rem_factors:
            if isinstance(rem_f, sp.Basic) and (
                any(
                    (s in var_to_idx or s.name in fug_sym_names)
                    for s in rem_f.free_symbols
                )
                or any(rem_f.has(v) for v in non_num_fugs)
            ):
                raise ValueError(
                    f"Expression {raw!r} is not a Laurent polynomial in "
                    f"fugacities {fugacities!r} (found non-monomial factor "
                    f"{rem_f!r})."
                )

        key = tuple(exps)
        if not rem_factors and coeff.is_Integer:
            rat_map[key] = rat_map.get(key, 0) + int(coeff)
            continue

        eff_coeff = coeff * sp.Mul(*rem_factors) if rem_factors else coeff
        if getattr(eff_coeff, "is_finite", True) is False or eff_coeff.has(
            sp.oo, -sp.oo, sp.zoo, sp.nan
        ):
            raise ValueError(
                f"Non-finite scalar coefficient {eff_coeff!r} is not "
                "valid in a Laurent polynomial."
            )
        if eff_coeff.is_Integer:
            rat_map[key] = rat_map.get(key, 0) + int(eff_coeff)
        elif eff_coeff.is_Rational:
            prev_q = rat_map.get(key, 0)
            rat_map[key] = (
                sp.Integer(prev_q) + eff_coeff
                if isinstance(prev_q, int)
                else prev_q + eff_coeff
            )
        else:
            extra_map.setdefault(key, []).append(eff_coeff)

    all_keys = list(dict.fromkeys([*rat_map.keys(), *extra_map.keys()]))
    data_dict: dict[tuple[int, ...], Any] = {}
    for key in all_keys:
        val = _finalize_laurent_coeff(rat_map.get(key, 0), extra_map.get(key))
        if val != 0:
            data_dict[key] = val
    return data_dict


class ResPoly:
    """Laurent polynomial over character fugacities using a dictionary.

    Stores Laurent polynomial expansions as mappings from integer exponent
    tuples `(e_1, ..., e_r)` to numerical coefficients, enabling O(1)
    constant-term extraction in Higgs branch Molien--Weyl contour integrals.
    Accepts either a precomputed exponent dictionary or a symbolic Laurent
    polynomial (`sympy.Expr` or `SeriesResult`).
    """

    def __init__(
        self,
        data_dict: dict[tuple[int, ...], Any] | Any,
        fugacities: Sequence[Any] | str | Any,
    ) -> None:
        """Initialize the polynomial from weight mappings or a SymPy expression.

        Args:
            data_dict (dict | sp.Expr | SeriesResult): Exponent tuples mapped
                to coefficients, or a symbolic Laurent polynomial in
                `fugacities`.
            fugacities (Sequence[Any] | str | Any): Coordinate symbols (or
                comma/space-separated symbol string) indexing the exponent
                vectors.

        Raises:
            ValueError: If any exponent-tuple key is not an integer tuple of
                length `len(fugacities)`.
        """
        norm_fugs = _normalize_fugacity_list(fugacities)
        self.fugacities = [
            sp.Symbol(v, positive=True) if isinstance(v, str) else v
            for v in norm_fugs
        ]
        n_fugs = len(self.fugacities)
        if isinstance(data_dict, Mapping):
            copied: dict[tuple[int, ...], Any] = {}
            for raw_k, raw_v in dict(data_dict).items():
                if not isinstance(raw_k, tuple):
                    raise ValueError(
                        "ResPoly exponent key must be a tuple of ints, "
                        f"got {type(raw_k).__name__}."
                    )
                if len(raw_k) != n_fugs:
                    raise ValueError(
                        f"ResPoly exponent key {raw_k!r} has length "
                        f"{len(raw_k)}, expected {n_fugs} matching fugacities."
                    )
                norm_k_list: list[int] = []
                for x in raw_k:
                    if isinstance(x, bool) or not isinstance(
                        x, (int, np.integer)
                    ):
                        raise ValueError(
                            f"ResPoly exponent key {raw_k!r} must contain "
                            f"integers, got {x!r} ({type(x).__name__})."
                        )
                    norm_k_list.append(int(x))
                copied[tuple(norm_k_list)] = raw_v
            self.data_dict = copied
        else:
            self.data_dict = _laurent_expr_to_dict(data_dict, self.fugacities)

    @property
    def vals(self) -> list[Any]:
        """Return current coefficient values from `self.data_dict`.

        Returns:
            list[Any]: Live list of values stored in `self.data_dict`.
        """
        return list(self.data_dict.values())

    @classmethod
    def from_sympy(
        cls,
        expr: Any,
        fugacities: Sequence[Any] | str | Any,
    ) -> ResPoly:
        """Construct a residue polynomial from a symbolic Laurent polynomial.

        Args:
            expr (sp.Expr | SeriesResult): Symbolic Laurent polynomial in
                `fugacities`.
            fugacities (Sequence[Any] | str | Any): Coordinate symbols (or
                comma/space-separated symbol string) indexing the exponent
                tuples.

        Returns:
            ResPoly: Sparse dictionary-backed Laurent polynomial.
        """
        return cls(expr, fugacities)

    def __eq__(self, other: object) -> bool:
        """Compare two residue polynomials or symbolic expressions.

        Args:
            other (object): Another `ResPoly`, `SeriesResult`, or SymPy
                expression.

        Returns:
            bool: True if both represent the same polynomial.
        """
        if isinstance(other, ResPoly):
            return self.to_sympy() == other.to_sympy()
        return self.to_sympy() == other

    @property
    def actual_vars(self) -> list[Any]:
        """Alias returning self.fugacities.

        Returns:
            list[Any]: Coordinate symbols indexing the exponent vectors.
        """
        return self.fugacities

    def get_constant_term(self) -> Any:
        """Return the constant term of the Laurent polynomial.

        Returns the zero-weight coefficient corresponding to the
        gauge-invariant residue evaluated over the maximal torus.

        Returns:
            Any: Zero-weight gauge-invariant residue coefficient.
        """
        if not self.fugacities:
            return _clean_scalar_coeff(sum(self.data_dict.values()))
        zero_key = tuple([0] * len(self.fugacities))
        return _clean_scalar_coeff(self.data_dict.get(zero_key, 0))

    def to_sympy(self) -> Any:
        """Converts the dictionary-based polynomial into a `sympy` expression.

        Applies exact integer and rational snapping for real and complex
        numerical coefficients evaluated within machine precision bounds.

        Returns:
            Any: Converted SymPy polynomial expression or scalar constant.
        """
        expr = 0
        for k, v in self.data_dict.items():
            term: Any = v
            if isinstance(term, complex):
                if abs(term.imag) < _IMAG_TOL:
                    term = term.real
                else:
                    re_v, im_v = term.real, term.imag
                    if abs(re_v) < _ZERO_PRUNE_TOL:
                        re_s: sp.Expr = sp.Integer(0)
                    elif abs(re_v - round(re_v)) < _INT_ROUND_TOL:
                        re_s = sp.Integer(int(round(re_v)))
                    else:
                        re_s = sp.nsimplify(
                            re_v, rational=True, tolerance=_INT_ROUND_TOL
                        )
                    if abs(im_v - round(im_v)) < _INT_ROUND_TOL:
                        im_s: sp.Expr = sp.Integer(int(round(im_v)))
                    else:
                        im_s = sp.nsimplify(
                            im_v, rational=True, tolerance=_INT_ROUND_TOL
                        )
                    term = re_s + im_s * sp.I
            if isinstance(term, int):
                term = sp.Integer(term)
            elif isinstance(term, Fraction):
                term = sp.Rational(term.numerator, term.denominator)
            elif isinstance(term, float):
                if abs(term - round(term)) < _INT_ROUND_TOL:
                    term = sp.Integer(int(round(term)))
                else:
                    term = sp.nsimplify(
                        term, rational=True, tolerance=_INT_ROUND_TOL
                    )
            for i, var in enumerate(self.fugacities):
                if k[i] != 0:
                    term *= var ** int(k[i])
            expr += term
        return expr

    def to_latex(self) -> str:
        """Return LaTeX string of the residue polynomial.

        Returns:
            str: LaTeX representation of the residue polynomial.
        """
        return SeriesResult(
            self.to_sympy(), fugacities=self.fugacities
        ).to_latex()

    def to_mathematica(self) -> str:
        """Return Mathematica string of the residue polynomial.

        Returns:
            str: Mathematica representation of the residue polynomial.
        """
        from mqtools.hilbert_series.result import SeriesResult

        return SeriesResult(
            self.to_sympy(), fugacities=self.fugacities
        ).to_mathematica()

    def __str__(self) -> str:
        """Return string representation of the residue polynomial.

        Returns:
            str: Human-readable string of the residue polynomial.
        """
        from mqtools.hilbert_series.result import SeriesResult

        return str(SeriesResult(self.to_sympy(), fugacities=self.fugacities))

    def __repr__(self) -> str:
        """Return unambiguous representation of the residue polynomial.

        Returns:
            str: Unambiguous string representation of the residue polynomial.
        """
        from mqtools.hilbert_series.result import SeriesResult

        return repr(SeriesResult(self.to_sympy(), fugacities=self.fugacities))

    def _repr_latex_(self) -> str:
        """Return math-mode LaTeX representation for Jupyter display.

        Returns:
            str: Math-mode LaTeX string for Jupyter rendering.
        """
        from mqtools.hilbert_series.result import SeriesResult

        return SeriesResult(
            self.to_sympy(), fugacities=self.fugacities
        )._repr_latex_()


def _eval_bifund_leg(
    algebra: str,
    highest_weight: Sequence[int] | Mapping[str, Any] | int | str,
    fugacities: Any,
    slansky: bool,
    default_prefix: str = "z",
) -> tuple[Any, Any, list[sp.Symbol]]:
    """Evaluate `(char, char_bar, symbols)` for one bifundamental endpoint.

    Args:
        algebra (str): Family letter (`"A"`..`"G"`), Cartan string (`"A2"`),
            or group string (`"SU(3)"`, `"U(3)"`, `"U(1)"`, `"SU(1)"`).
        highest_weight (Sequence[int] | Mapping[str, Any] | int | str): Dynkin
            weight vector (including explicit `U(1)` charge `q` for `U(N)`),
            `{"dynkin": [...], "q": q}` mapping, integer `U(1)` charge, or
            representation name (`"fundamental"`, `"antifundamental"`,
            `"adjoint"`, `"trivial"`).
        fugacities (Any): Fugacity variables, string prefix, or `1` (unrefined)
            for this endpoint.
        slansky (bool): Whether `highest_weight` is in Slansky numbering.
        default_prefix (str, optional): Default fugacity prefix when
            `fugacities` is `None`. Defaults to `"z"`.

    Returns:
        tuple[Any, Any, list[sp.Symbol]]: `(char, char_bar, sym_list)`.

    Raises:
        ValueError: If `algebra` is unrecognized or an unsupported composite
            direct sum, if `highest_weight` has invalid length or omits the
            `U(1)` charge on `U(N)`, or if `Z_N` `N`-ality congruence fails.
    """
    if not isinstance(algebra, str) or not algebra.strip():
        raise ValueError(f"Unrecognized algebra specification {algebra!r}.")
    if isinstance(highest_weight, bool):
        raise ValueError(
            f"Unsupported boolean highest_weight {highest_weight!r} for "
            f"{algebra!r}."
        )
    alg_clean = algebra.strip()
    norm_alg = _normalize_ortho_group_spec(alg_clean)
    is_b1 = _is_b1_ortho_spec(alg_clean)
    is_d1 = _is_d1_ortho_spec(alg_clean)
    if len(alg_clean) == 1 and alg_clean in "ABCDEFG":
        raw_fugs = _normalize_fugacity_list(fugacities)
        if isinstance(highest_weight, str):
            rk = len(raw_fugs)
        elif isinstance(highest_weight, Mapping):
            raw_d = highest_weight.get("dynkin", highest_weight.get("hw", ()))
            rk = len(raw_d)
        elif isinstance(highest_weight, (int, np.integer)) and not isinstance(
            highest_weight, bool
        ):
            rk = 1
        else:
            rk = len(highest_weight)
        try:
            _validate_cartan_family_and_rank(alg_clean, rk, algebra)
        except ValueError as exc:
            raise ValueError(
                f"Unrecognized algebra specification {algebra!r}: {exc}"
            ) from exc
        if alg_clean == "B" and rk == 1:
            is_b1 = True
        if alg_clean == "D" and rk == 1:
            is_d1 = True
        alg_str = "A0" if rk == 0 else canonicalize_algebra(f"{alg_clean}{rk}")
    else:
        m_cartan_raw = re.fullmatch(r"([A-Za-z])_?(\d+)", alg_clean)
        if m_cartan_raw and m_cartan_raw.group(1).upper() in "ABCDEFG":
            try:
                _validate_cartan_family_and_rank(
                    m_cartan_raw.group(1).upper(),
                    int(m_cartan_raw.group(2)),
                    algebra,
                )
            except ValueError as exc:
                raise ValueError(
                    f"Unrecognized algebra specification {algebra!r}: {exc}"
                ) from exc
        try:
            alg_str = canonicalize_algebra(norm_alg)
        except ValueError as exc:
            raise ValueError(
                f"Unrecognized algebra specification {algebra!r}: {exc}"
            ) from exc
        if " + " in alg_str:
            parts = [p.strip() for p in alg_str.split(" + ") if p.strip()]
            if (
                len(parts) != 2
                or parts[1] != "U1"
                or not re.fullmatch(r"A[1-9]\d*", parts[0])
            ):
                raise ValueError(
                    f"Unrecognized algebra specification {algebra!r}: "
                    f"composite direct-sum algebra {alg_str!r} is not "
                    "supported on a single bifundamental endpoint (expected "
                    "a simple Lie algebra, U(1), SO(2), or U(N))."
                )

    # Trivial A0 endpoint (SU(1), SO(1))
    if alg_str == "A0":
        if isinstance(highest_weight, bool):
            raise ValueError(
                f"Unsupported representation {highest_weight!r} for "
                f"{algebra!r}."
            )
        if isinstance(highest_weight, str):
            hw_low = highest_weight.strip().lower()
            if hw_low not in (
                "fundamental",
                "fund",
                "vector",
                "defining",
                "antifundamental",
                "antifund",
                "conjugate",
                "bar",
                "adjoint",
                "adj",
                "trivial",
                "singlet",
                "0",
                "1",
            ):
                raise ValueError(
                    f"Unsupported representation {highest_weight!r} for "
                    f"{algebra!r}."
                )
        elif isinstance(highest_weight, int):
            if highest_weight not in (0, 1):
                raise ValueError(
                    f"Unsupported dimension/charge {highest_weight!r} for "
                    f"trivial algebra {algebra!r}."
                )
        elif isinstance(highest_weight, Sequence):
            if len(highest_weight) != 0:
                raise ValueError(
                    f"Trivial algebra {algebra!r} expects 0 Dynkin labels, "
                    f"got {len(highest_weight)}."
                )
        elif highest_weight is not None:
            raise ValueError(
                f"Unsupported representation {highest_weight!r} for "
                f"{algebra!r}."
            )
        return (
            SeriesResult(sp.Integer(1), fugacities=[]),
            SeriesResult(sp.Integer(1), fugacities=[]),
            [],
        )

    if alg_str == "U1":
        expected_len = 1
    elif " + " in alg_str:
        non_u1 = [p.strip() for p in alg_str.split(" + ") if p.strip() != "U1"]
        if not non_u1 or len(non_u1[0]) < 2 or non_u1[0][0] not in "ABCDEFG":
            raise ValueError(f"Unrecognized algebra specification {algebra!r}.")
        try:
            expected_len = int(non_u1[0][1:]) + 1
        except ValueError as exc:
            raise ValueError(
                f"Unrecognized algebra specification {algebra!r}."
            ) from exc
    else:
        if len(alg_str) < 2 or alg_str[0] not in "ABCDEFG":
            raise ValueError(f"Unrecognized algebra specification {algebra!r}.")
        try:
            expected_len = int(alg_str[1:])
        except ValueError as exc:
            raise ValueError(
                f"Unrecognized algebra specification {algebra!r}."
            ) from exc

    if fugacities is None:
        fugs: list[Any] = [
            sp.Symbol(f"{default_prefix}_{i + 1}", positive=True)
            for i in range(expected_len)
        ]
    elif fugacities == 1 or fugacities is sp.Integer(1):
        fugs = [sp.Integer(1)] * expected_len
    elif (
        isinstance(fugacities, str)
        and "," not in fugacities
        and " " not in fugacities.strip()
    ):
        p_str = fugacities.strip()
        if expected_len == 1:
            if alg_str == "U1" or re.search(r"\d", p_str):
                fugs = [sp.Symbol(p_str, positive=True)]
            else:
                fugs = [sp.Symbol(f"{p_str}_1", positive=True)]
        else:
            fugs = [
                sp.Symbol(f"{p_str}_{i + 1}", positive=True)
                for i in range(expected_len)
            ]
    else:
        fugs = _normalize_fugacity_list(fugacities)

    sym_list = [s for s in fugs if isinstance(s, sp.Symbol)]

    # Abelian U(1) or D_1 / SO(2) endpoint
    if alg_str == "U1":
        if isinstance(highest_weight, str):
            hw_low = highest_weight.strip().lower()
            if hw_low in ("antifundamental", "antifund", "conjugate", "bar"):
                q = -1
            elif hw_low in ("adjoint", "adj", "trivial", "singlet"):
                q = 0
            elif hw_low in ("fundamental", "fund", "vector", "defining"):
                q = 1
            else:
                q = int(highest_weight)
        elif isinstance(highest_weight, Mapping):
            if "q" in highest_weight:
                q = int(highest_weight["q"])
            elif "charge" in highest_weight:
                q = int(highest_weight["charge"])
            elif is_d1 and (
                "dynkin" in highest_weight or "hw" in highest_weight
            ):
                raw_d1 = highest_weight.get("dynkin", highest_weight.get("hw"))
                if len(raw_d1) != 1:
                    raise ValueError(
                        "Sequence highest_weight for SO(2)/D1 must have "
                        f"length 1, got {len(raw_d1)}."
                    )
                q = int(raw_d1[0])
            else:
                raise ValueError(
                    "Mapping highest_weight for U(1) requires key 'q' or "
                    "'charge'."
                )
        elif isinstance(highest_weight, (int, np.integer)) and not isinstance(
            highest_weight, bool
        ):
            q = int(highest_weight)
        elif isinstance(highest_weight, Sequence):
            if len(highest_weight) != 1:
                raise ValueError(
                    "Sequence highest_weight for U(1) must have length 1, "
                    f"got {len(highest_weight)}."
                )
            q = int(highest_weight[0])
        else:
            raise ValueError(
                f"Unsupported highest_weight {highest_weight!r} for U(1)."
            )
        x_var = fugs[0] if fugs else sp.Integer(1)
        if is_d1:
            abs_q = abs(q)
            c_expr = (
                (x_var**abs_q + x_var ** (-abs_q))
                if abs_q != 0
                else sp.Integer(1)
            )
            cb_expr = c_expr
        else:
            c_expr = x_var**q
            cb_expr = x_var ** (-q)
        return (
            SeriesResult(c_expr, fugacities=sym_list),
            SeriesResult(cb_expr, fugacities=sym_list),
            sym_list,
        )

    # Reductive U(N) = A_{N-1} + U1 endpoint
    if " + " in alg_str:
        non_u1 = [p.strip() for p in alg_str.split(" + ") if p.strip() != "U1"]
        alg_semi = non_u1[0]
        semi_rk = int(alg_semi[1:])
        n_u = semi_rk + 1
        u1_var = sp.Integer(1)
        fugs_semi = fugs
        if len(fugs) == semi_rk + 1:
            u1_var = fugs[-1]
            fugs_semi = fugs[:semi_rk]

        if isinstance(highest_weight, str):
            hw_low = highest_weight.strip().lower()
            if hw_low in ("fundamental", "fund", "vector", "defining"):
                hw_list = get_dynkin(
                    alg_semi, irrep="fundamental", slansky=slansky
                )
                q_u1 = 1
            elif hw_low in ("antifundamental", "antifund", "conjugate", "bar"):
                hw_list = get_dynkin(
                    alg_semi, irrep="antifundamental", slansky=slansky
                )
                q_u1 = -1
            elif hw_low in ("adjoint", "adj"):
                adj_hw = get_dynkin(alg_semi, irrep="adjoint", slansky=slansky)
                c_adj = irrep_character(
                    alg_semi, adj_hw, fugs_semi, slansky=slansky
                )
                full_adj = sp.expand(c_adj.expr + 1)
                return (
                    SeriesResult(full_adj, fugacities=sym_list),
                    SeriesResult(full_adj, fugacities=sym_list),
                    sym_list,
                )
            elif hw_low in ("trivial", "singlet"):
                hw_list = [0] * semi_rk
                q_u1 = 0
            else:
                raise ValueError(
                    f"Unsupported representation {highest_weight!r} for "
                    f"{algebra!r}."
                )
        elif isinstance(highest_weight, Mapping):
            raw_dyn = highest_weight.get("dynkin", highest_weight.get("hw"))
            raw_q = highest_weight.get("q", highest_weight.get("charge"))
            if raw_dyn is None or raw_q is None:
                raise ValueError(
                    f"Mapping highest_weight for U({n_u}) requires both "
                    "'dynkin' (or 'hw') and 'q' (or 'charge')."
                )
            if len(raw_dyn) != semi_rk:
                raise ValueError(
                    f"Dynkin weights for U({n_u}) must have length "
                    f"{semi_rk}, got {len(raw_dyn)}."
                )
            hw_list = [int(x) for x in raw_dyn]
            q_u1 = int(raw_q)
        elif isinstance(highest_weight, Sequence):
            if len(highest_weight) == semi_rk + 1:
                hw_list = [int(x) for x in highest_weight[:semi_rk]]
                q_u1 = int(highest_weight[semi_rk])
            else:
                raise ValueError(
                    f"Specifying Dynkin weights on U({n_u}) requires an "
                    f"explicit (w_1, ..., w_{semi_rk}, q) tuple of length "
                    f"{n_u} or {{'dynkin': [...], 'q': q}} with U(1) charge "
                    f"q; got length {len(highest_weight)}."
                )
        else:
            raise ValueError(
                f"Unsupported highest_weight {highest_weight!r} for U({n_u})."
            )

        if not isinstance(highest_weight, str):
            if any(w < 0 for w in hw_list):
                raise ValueError(
                    f"Dynkin labels must be non-negative, got {hw_list}."
                )
            hw_b = (
                dynkin_slansky_to_bourbaki(alg_semi, tuple(hw_list))
                if slansky
                else tuple(hw_list)
            )
            n_ality = sum((j + 1) * int(hw_b[j]) for j in range(semi_rk))
            if (q_u1 - n_ality) % n_u != 0:
                raise ValueError(
                    f"Invalid U({n_u}) representation (dynkin={hw_list}, "
                    f"q={q_u1}): Z_{n_u} center congruence requires "
                    f"q == {n_ality} (mod {n_u})."
                )

        char_semi = irrep_character(
            alg_semi, hw_list, fugs_semi, slansky=slansky
        )
        bar_dynkin = get_conjugate_weight(alg_semi, hw_list, slansky=slansky)
        char_semi_bar = irrep_character(
            alg_semi, bar_dynkin, fugs_semi, slansky=slansky
        )
        u1_f = u1_var**q_u1 if u1_var != 1 else sp.Integer(1)
        u1_fb = u1_var ** (-q_u1) if u1_var != 1 else sp.Integer(1)
        return (
            SeriesResult(sp.expand(char_semi.expr * u1_f), fugacities=sym_list),
            SeriesResult(
                sp.expand(char_semi_bar.expr * u1_fb), fugacities=sym_list
            ),
            sym_list,
        )

    # Semisimple endpoint
    if isinstance(highest_weight, str):
        hw_low = highest_weight.strip().lower()
        if alg_str == "D2" and hw_low in ("adjoint", "adj"):
            c_left = irrep_character("D2", [2, 0], fugs, slansky=slansky)
            c_right = irrep_character("D2", [0, 2], fugs, slansky=slansky)
            res_d2 = SeriesResult(
                sp.expand(c_left.expr + c_right.expr), fugacities=sym_list
            )
            return res_d2, res_d2, sym_list
        alg_for_dyn = "B1" if is_b1 else alg_str
        hw_list = get_dynkin(alg_for_dyn, irrep=highest_weight, slansky=slansky)
    elif isinstance(highest_weight, Mapping):
        raw_dyn = highest_weight.get("dynkin", highest_weight.get("hw"))
        if raw_dyn is None:
            raise ValueError(
                f"Mapping highest_weight for {algebra!r} requires 'dynkin' "
                "or 'hw'."
            )
        hw_list = [int(x) for x in raw_dyn]
    elif isinstance(highest_weight, (int, np.integer)) and not isinstance(
        highest_weight, bool
    ):
        if expected_len != 1:
            raise ValueError(
                f"Expected {expected_len} Dynkin labels for {algebra!r}, "
                "got scalar integer."
            )
        hw_list = [int(highest_weight)]
    else:
        hw_list = [int(x) for x in highest_weight]

    if len(hw_list) != expected_len:
        raise ValueError(
            f"Expected {expected_len} Dynkin labels for {algebra!r}, "
            f"got {len(hw_list)}."
        )
    if any(w < 0 for w in hw_list):
        raise ValueError(f"Dynkin labels must be non-negative, got {hw_list}.")

    char_semi = irrep_character(alg_str, hw_list, fugs, slansky=slansky)
    bar_dynkin = get_conjugate_weight(alg_str, hw_list, slansky=slansky)
    char_semi_bar = irrep_character(alg_str, bar_dynkin, fugs, slansky=slansky)
    return char_semi, char_semi_bar, sym_list


def higgs_bifundamental_character(
    u_algebra: str,
    u_highest_weight: (
        Sequence[int] | Mapping[str, Any] | int | str
    ) = "fundamental",
    v_algebra: str | Any = None,
    v_highest_weight: (
        Sequence[int] | Mapping[str, Any] | int | str | Any
    ) = None,
    u_fugacities: Sequence[Any] | str | Any = None,
    v_fugacities: Sequence[Any] | str | Any = None,
    slansky: bool = False,
) -> SeriesResult:
    """Compute the character polynomial for a bifundamental hypermultiplet.

    The character is given by `chi_U chi_{bar(V)} + chi_{bar(U)} chi_V`.
    Supports the explicit 6-argument signature
    `higgs_bifundamental_character(u_alg, u_hw, v_alg, v_hw, u_fugs, v_fugs)`,
    the concise 4-argument shorthand
    `higgs_bifundamental_character(u_alg, v_alg, u_fugs, v_fugs)`, and the
    2-argument form `higgs_bifundamental_character(u_alg, v_alg)` where both
    endpoints default to `"fundamental"` and fugacity prefixes `"u"`, `"v"`.

    Args:
        u_algebra (str): Lie algebra identifier `g_u` of node `u` (e.g.,
            `"A2"`, `"SU(3)"`, `"U(3)"`, or family letter `"A"`).
        u_highest_weight (Sequence[int] | Mapping | int | str, optional):
            Dominant highest weight `lambda_u`, `{"dynkin": [...], "q": q}`
            mapping, integer `U(1)` charge, representation selector
            (`"fundamental"`, `"antifundamental"`, `"adjoint"`, `"trivial"`),
            or `v_algebra` in the 4-argument shorthand. Defaults to
            `"fundamental"`.
        v_algebra (str | Any, optional): Lie algebra identifier `g_v` of node
            `v`, or `u_fugacities` in the 4-argument shorthand. Defaults to
            `None`.
        v_highest_weight (Sequence[int] | Mapping | int | str | Any, optional):
            Dominant highest weight `lambda_v`, mapping, representation
            selector, or `v_fugacities` in the 4-argument shorthand. Defaults
            to `None` (resolved to `"fundamental"`).
        u_fugacities (Sequence[sp.Expr | sp.Symbol] | str | Any, optional):
            Fugacity variables, prefix string, or `1` (unrefined) for node `u`.
            Defaults to `None`.
        v_fugacities (Sequence[sp.Expr | sp.Symbol] | str | Any, optional):
            Fugacity variables, prefix string, or `1` (unrefined) for node `v`.
            Defaults to `None`.
        slansky (bool, optional): If True, uses Slansky Dynkin numbering.
            Defaults to False.

    Returns:
        SeriesResult: The bifundamental hypermultiplet character polynomial.

    Raises:
        ValueError: If `v_algebra` is omitted when passing an explicit
            `u_highest_weight`, or if any algebra or weight is invalid.
    """
    _irrep_keywords = {
        "fundamental",
        "fund",
        "vector",
        "defining",
        "antifundamental",
        "antifund",
        "conjugate",
        "bar",
        "adjoint",
        "adj",
        "trivial",
        "singlet",
    }
    if (
        isinstance(u_highest_weight, str)
        and u_highest_weight.strip().lower() not in _irrep_keywords
        and not re.match(r"^[+-]?\d+$", u_highest_weight.strip())
    ):
        # 2- or 4-argument shorthand: (u_algebra, v_algebra, [u_fugs, v_fugs])
        eff_u_alg = u_algebra
        eff_u_hw: Sequence[int] | Mapping[str, Any] | int | str = "fundamental"
        eff_v_alg = u_highest_weight
        eff_v_hw: Sequence[int] | Mapping[str, Any] | int | str = "fundamental"
        eff_u_fugs = u_fugacities if u_fugacities is not None else v_algebra
        eff_v_fugs = (
            v_fugacities if v_fugacities is not None else v_highest_weight
        )
    else:
        if v_algebra is None:
            raise ValueError(
                "v_algebra is required when calling "
                "higgs_bifundamental_character with an explicit "
                "u_highest_weight."
            )
        eff_u_alg = u_algebra
        eff_u_hw = u_highest_weight
        eff_v_alg = str(v_algebra)
        eff_v_hw = (
            "fundamental" if v_highest_weight is None else v_highest_weight
        )
        eff_u_fugs = u_fugacities
        eff_v_fugs = v_fugacities

    char_u, char_u_bar, _ = _eval_bifund_leg(
        eff_u_alg, eff_u_hw, eff_u_fugs, slansky, default_prefix="u"
    )
    char_v, char_v_bar, _ = _eval_bifund_leg(
        eff_v_alg, eff_v_hw, eff_v_fugs, slansky, default_prefix="v"
    )

    res = char_u * char_v_bar + char_u_bar * char_v
    return res._clone(sp.expand(res.expr))
