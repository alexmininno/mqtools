"""Auxiliary polynomials and Dynkin representation helpers for Higgs branches.

Provides residue polynomial classes and Dynkin label generators for fundamental
and adjoint representations of classical and exceptional gauge algebras.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Sequence
from typing import Any

import sympy as sp

from mqtools.liealgebras import (
    adjoint_highest_weight,
    canonicalize_algebra,
    dynkin_bourbaki_to_slansky,
    get_conjugate_weight,
)
from mqtools.liealgebras.characters import irrep_character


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


def _clean_scalar_coeff(val: Any, tol: float = 1e-9) -> Any:
    """Clean near-integer float or complex coefficients to exact integers.

    Args:
        val (Any): Numerical or symbolic coefficient.
        tol (float, optional): Numerical rounding tolerance. Defaults to
            `1e-9`.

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


def _resolve_algebra_family_and_rank(
    algebra: str,
    rank: int | str | None,
    irrep: str,
) -> tuple[str, int, str]:
    """Resolve `(algebra, rank, irrep)` into `(family, rank_int, irrep_str)`.

    Args:
        algebra (str): Cartan family letter (`"A"`..`"G"`), Cartan label
            (`"A2"`, `"E6"`), or group name (`"SU(3)"`, `"U(3)"`, `"SO(5)"`).
        rank (int | str | None): Rank integer, or `irrep` string when
            `algebra` already encodes the rank.
        irrep (str): Representation selector (`"fundamental"`,
            `"antifundamental"`, or `"adjoint"`).

    Returns:
        tuple[str, int, str]: Normalized `(family, rank_int, irrep_str)`.
    """
    eff_irrep = irrep
    eff_rank = rank
    if isinstance(rank, str):
        eff_irrep = rank
        eff_rank = None

    alg_clean = algebra.strip()
    if eff_rank is None:
        can = canonicalize_algebra(alg_clean)
        if can in ("U1", "A0"):
            return "U", 0, eff_irrep
        if " + " in can:
            non_u1 = [p.strip() for p in can.split(" + ") if p.strip() != "U1"]
            if not non_u1:
                return "U", 0, eff_irrep
            can = non_u1[0]
        return can[0], int(can[1:]), eff_irrep

    rk_int = int(eff_rank)
    if alg_clean.upper() == "U":
        if rk_int <= 1:
            return "U", 0, eff_irrep
        return "A", rk_int - 1, eff_irrep
    if len(alg_clean) == 1 and alg_clean in "ABCDEFG":
        return alg_clean, rk_int, eff_irrep

    can = canonicalize_algebra(alg_clean)
    if " + " in can:
        non_u1 = [p.strip() for p in can.split(" + ") if p.strip() != "U1"]
        can = non_u1[0] if non_u1 else "U1"
    if can in ("U1", "A0"):
        return "U", 0, eff_irrep
    return can[0], rk_int, eff_irrep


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
    """
    fam, rk, eff_irrep = _resolve_algebra_family_and_rank(
        algebra, rank, irrep
    )
    if rk == 0:
        return []

    alg_str = f"{fam}{rk}"

    if eff_irrep == "adjoint":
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
    elif fam == "F":
        dynkin[3] = 1
    elif fam == "G":
        dynkin[0] = 1

    # Dynamically conjugate if antifundamental is requested
    if eff_irrep == "antifundamental":
        dynkin = list(
            get_conjugate_weight(alg_str, tuple(dynkin), slansky=False)
        )

    # Map to Slansky convention if requested
    if slansky:
        dynkin = list(dynkin_bourbaki_to_slansky(alg_str, tuple(dynkin)))

    return dynkin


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
            numerical or symbolic coefficients.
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
    data_dict: dict[tuple[int, ...], Any] = {}
    for term in sp.Add.make_args(expanded):
        coeff, mono = term.as_coeff_Mul()
        exps = [0] * n_vars
        rem_factors: list[Any] = []
        for factor in sp.Mul.make_args(mono):
            if isinstance(factor, sp.Pow):
                base, exp = factor.as_base_exp()
                if base in var_to_idx:
                    exps[var_to_idx[base]] = int(exp)
                elif isinstance(base, sp.Symbol) and base.name in name_to_idx:
                    exps[name_to_idx[base.name]] = int(exp)
                else:
                    rem_factors.append(factor)
            elif factor in var_to_idx:
                exps[var_to_idx[factor]] = 1
            elif isinstance(factor, sp.Symbol) and factor.name in name_to_idx:
                exps[name_to_idx[factor.name]] = 1
            elif factor != 1:
                rem_factors.append(factor)
        eff_coeff = coeff * sp.Mul(*rem_factors) if rem_factors else coeff
        if not eff_coeff.free_symbols:
            with contextlib.suppress(TypeError, ValueError):
                eff_coeff = _clean_scalar_coeff(complex(eff_coeff))
        key = tuple(exps)
        prev = data_dict.get(key, 0)
        new_val = _clean_scalar_coeff(prev + eff_coeff)
        if new_val == 0:
            data_dict.pop(key, None)
        else:
            data_dict[key] = new_val
    return data_dict


class ResPoly:
    """Dictionary-backed Laurent polynomial over character fugacities.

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
        """
        norm_fugs = _normalize_fugacity_list(fugacities)
        self.fugacities = [
            sp.Symbol(v, positive=True) if isinstance(v, str) else v
            for v in norm_fugs
        ]
        if isinstance(data_dict, dict):
            self.data_dict = data_dict
        else:
            self.data_dict = _laurent_expr_to_dict(data_dict, self.fugacities)
        self.vals = list(self.data_dict.values())

    @classmethod
    def from_sympy(
        cls,
        expr: Any,
        fugacities: Sequence[Any] | str | Any,
    ) -> ResPoly:
        """Construct a `ResPoly` from a symbolic Laurent polynomial.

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
        """Compatibility property for legacy actual_vars attribute.

        Returns:
            list[Any]: Coordinate symbols indexing the exponent vectors.
        """
        return self.fugacities

    def get_constant_term(self) -> Any:
        """Evaluates and returns the constant term of the polynomial.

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

        Applies exact integer casting for numerical coefficients evaluated
        within machine precision bounds.

        Returns:
            Any: Converted SymPy polynomial expression or scalar constant.
        """
        import sympy as sp

        expr = 0
        for k, v in self.data_dict.items():
            term = v
            if isinstance(term, complex) and abs(term.imag) < 1e-10:
                term = term.real
            if isinstance(term, float):
                if abs(term - round(term)) < 1e-9:
                    term = int(round(term))
                else:
                    term = sp.nsimplify(term, rational=True)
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
        from mqtools.hilbert_series.result import SeriesResult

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
    highest_weight: Sequence[int] | str,
    fugacities: Any,
    slansky: bool,
    default_prefix: str = "z",
) -> tuple[Any, Any, list[sp.Symbol]]:
    """Evaluate `(char, char_bar, symbols)` for one bifundamental endpoint.

    Args:
        algebra (str): Family letter (`"A"`..`"G"`), Cartan string (`"A2"`),
            or group string (`"SU(3)"`, `"U(3)"`, `"U(1)"`).
        highest_weight (Sequence[int] | str): Dynkin weight vector or
            representation name (`"fundamental"`, `"antifundamental"`,
            `"adjoint"`).
        fugacities (Any): Fugacity variables, string prefix, or `1` (unrefined)
            for this endpoint.
        slansky (bool): Whether `highest_weight` is in Slansky numbering.
        default_prefix (str, optional): Default fugacity prefix when
            `fugacities` is `None`. Defaults to `"z"`.

    Returns:
        tuple[Any, Any, list[sp.Symbol]]: `(char, char_bar, sym_list)`.
    """
    from mqtools.hilbert_series.result import SeriesResult

    alg_clean = algebra.strip()
    if len(alg_clean) == 1 and alg_clean in "ABCDEFG":
        raw_fugs = _normalize_fugacity_list(fugacities)
        rk = (
            len(raw_fugs)
            if isinstance(highest_weight, str)
            else len(highest_weight)
        )
        alg_str = f"{alg_clean}{rk}"
    else:
        alg_str = canonicalize_algebra(alg_clean)

    if alg_str in ("U1", "A0"):
        expected_len = 1
    elif " + " in alg_str:
        non_u1 = [p.strip() for p in alg_str.split(" + ") if p.strip() != "U1"]
        expected_len = int(non_u1[0][1:]) + 1
    else:
        expected_len = int(alg_str[1:])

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
            fugs = [sp.Symbol(p_str, positive=True)]
        else:
            fugs = [
                sp.Symbol(f"{p_str}_{i + 1}", positive=True)
                for i in range(expected_len)
            ]
    else:
        fugs = _normalize_fugacity_list(fugacities)

    sym_list = [s for s in fugs if isinstance(s, sp.Symbol)]

    # Abelian U(1) endpoint
    if alg_str in ("U1", "A0"):
        x_var = fugs[0] if fugs else sp.Integer(1)
        if highest_weight == "antifundamental":
            c_expr, cb_expr = x_var ** (-1), x_var
        elif highest_weight == "adjoint":
            c_expr, cb_expr = sp.Integer(1), sp.Integer(1)
        else:
            c_expr, cb_expr = x_var, x_var ** (-1)
        return (
            SeriesResult(c_expr, fugacities=sym_list),
            SeriesResult(cb_expr, fugacities=sym_list),
            sym_list,
        )

    # Reductive U(N) = A_{N-1} + U1 endpoint
    u1_var = sp.Integer(1)
    if " + " in alg_str:
        non_u1 = [p.strip() for p in alg_str.split(" + ") if p.strip() != "U1"]
        alg_str = non_u1[0]
        semi_rk = int(alg_str[1:])
        if len(fugs) == semi_rk + 1:
            u1_var = fugs[-1]
            fugs = fugs[:semi_rk]

    if isinstance(highest_weight, str):
        hw_list = get_dynkin(alg_str, irrep=highest_weight, slansky=slansky)
    else:
        hw_list = [int(x) for x in highest_weight]

    char_semi = irrep_character(alg_str, hw_list, fugs, slansky=slansky)
    bar_dynkin = get_conjugate_weight(alg_str, hw_list, slansky=slansky)
    char_semi_bar = irrep_character(alg_str, bar_dynkin, fugs, slansky=slansky)

    if u1_var != 1:
        if highest_weight == "antifundamental":
            u1_f, u1_fb = u1_var ** (-1), u1_var
        elif highest_weight == "adjoint":
            u1_f, u1_fb = sp.Integer(1), sp.Integer(1)
        else:
            u1_f, u1_fb = u1_var, u1_var ** (-1)
        char_semi = SeriesResult(
            sp.expand(char_semi.expr * u1_f), fugacities=sym_list
        )
        char_semi_bar = SeriesResult(
            sp.expand(char_semi_bar.expr * u1_fb), fugacities=sym_list
        )

    return char_semi, char_semi_bar, sym_list


def higgs_bifundamental_character(
    u_algebra: str,
    u_highest_weight: Sequence[int] | str = "fundamental",
    v_algebra: str | Any = None,
    v_highest_weight: Sequence[int] | str | Any = None,
    u_fugacities: Sequence[Any] | str | Any = None,
    v_fugacities: Sequence[Any] | str | Any = None,
    slansky: bool = False,
) -> Any:
    """Evaluates the character polynomial for a bifundamental hypermultiplet.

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
        u_highest_weight (Sequence[int] | str, optional): Dominant highest
            weight `lambda_u`, representation selector (`"fundamental"`,
            `"antifundamental"`, `"adjoint"`), or `v_algebra` in the 4-argument
            shorthand. Defaults to `"fundamental"`.
        v_algebra (str | Any, optional): Lie algebra identifier `g_v` of node
            `v`, or `u_fugacities` in the 4-argument shorthand. Defaults to
            `None`.
        v_highest_weight (Sequence[int] | str | Any, optional): Dominant
            highest weight `lambda_v`, representation selector, or
            `v_fugacities` in the 4-argument shorthand. Defaults to
            `None` (resolved to `"fundamental"`).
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
    }
    if (
        isinstance(u_highest_weight, str)
        and u_highest_weight.strip().lower() not in _irrep_keywords
    ):
        # 2- or 4-argument shorthand: (u_algebra, v_algebra, [u_fugs, v_fugs])
        eff_u_alg = u_algebra
        eff_u_hw: Sequence[int] | str = "fundamental"
        eff_v_alg = u_highest_weight
        eff_v_hw: Sequence[int] | str = "fundamental"
        eff_u_fugs = u_fugacities if u_fugacities is not None else v_algebra
        eff_v_fugs = (
            v_fugacities if v_fugacities is not None else v_highest_weight
        )
    else:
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
