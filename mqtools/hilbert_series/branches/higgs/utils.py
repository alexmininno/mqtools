"""Auxiliary polynomials and Dynkin representation helpers for Higgs branches.

Provides residue polynomial classes and Dynkin label generators for fundamental
and adjoint representations of classical and exceptional gauge algebras.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from mqtools.liealgebras import (
    adjoint_highest_weight,
    canonicalize_algebra,
    dynkin_bourbaki_to_slansky,
    get_conjugate_weight,
)
from mqtools.liealgebras.characters import irrep_character


def _resolve_algebra_family_and_rank(
    algebra: str,
    rank: int | str | None,
    irrep: str,
) -> tuple[str, int, str]:
    """Resolve `(algebra, rank, irrep)` into `(family, rank_int, irrep_str)`.

    Args:
        algebra (str): Cartan family letter (`"A"`..`"G"`), Cartan label
            (`"A2"`, `"E6"`), or group name (`"SU(3)"`, `"SO(5)"`).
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
        return can[0], int(can[1:]), eff_irrep

    rk_int = int(eff_rank)
    if len(alg_clean) == 1 and alg_clean in "ABCDEFG":
        return alg_clean, rk_int, eff_irrep

    can = canonicalize_algebra(alg_clean)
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
            algebra/group identifier (`'A2'`, `'SU(3)'`, `'E6'`).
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
        elif rk == 3:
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


class ResPoly:
    """Dictionary-backed multivariate polynomial over character fugacities.

    Stores polynomial expansions as mappings from exponent tuples to
    numerical coefficients, used to track terms prior to constant-term
    extraction in Higgs branch contour integrals.
    """

    def __init__(
        self,
        data_dict: dict[tuple[int, ...], Any],
        fugacities: list[Any],
    ) -> None:
        """Initializes the polynomial from monomial weight mappings.

        Args:
            data_dict (dict): Exponent tuples mapped to numerical
                coefficients.
            fugacities (list): Coordinate symbols indexing the exponent
                vectors.
        """
        import sympy as sp

        self.data_dict = data_dict
        self.fugacities = [
            sp.Symbol(v, positive=True) if isinstance(v, str) else v
            for v in fugacities
        ]
        self.vals = list(data_dict.values())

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
            return sum(self.data_dict.values())
        zero_key = tuple([0] * len(self.fugacities))
        return self.data_dict.get(zero_key, 0.0)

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


def _normalize_bifund_leg(
    algebra: str,
    highest_weight: Sequence[int] | str,
    fugacities: Sequence[Any],
    slansky: bool,
) -> tuple[str, list[int]]:
    """Normalize `(algebra, highest_weight)` for a bifundamental endpoint.

    Args:
        algebra (str): Family letter (`"A"`..`"G"`), Cartan string (`"A2"`),
            or group string (`"SU(3)"`).
        highest_weight (Sequence[int] | str): Dynkin weight vector or
            representation name (`"fundamental"`, `"antifundamental"`,
            `"adjoint"`).
        fugacities (Sequence[Any]): Fugacity variables for this endpoint.
        slansky (bool): Whether `highest_weight` is in Slansky numbering.

    Returns:
        tuple[str, list[int]]: Normalized `(cartan_algebra, dynkin_list)`.
    """
    alg_clean = algebra.strip()
    if len(alg_clean) == 1 and alg_clean in "ABCDEFG":
        rk = (
            len(fugacities)
            if isinstance(highest_weight, str)
            else len(highest_weight)
        )
        alg_str = f"{alg_clean}{rk}"
    else:
        alg_str = canonicalize_algebra(alg_clean)

    if isinstance(highest_weight, str):
        hw_list = get_dynkin(
            alg_str, irrep=highest_weight, slansky=slansky
        )
    else:
        hw_list = [int(x) for x in highest_weight]
    return alg_str, hw_list


def higgs_bifundamental_character(
    u_algebra: str,
    u_highest_weight: Sequence[int] | str,
    v_algebra: str,
    v_highest_weight: Sequence[int] | str,
    u_fugacities: Sequence[Any],
    v_fugacities: Sequence[Any],
    slansky: bool = False,
) -> Any:
    """Evaluates the character polynomial for a bifundamental hypermultiplet.

    The character is given by `chi_U chi_{bar(V)} + chi_{bar(U)} chi_V`.

    Args:
        u_algebra (str): Lie algebra identifier `g_u` of node `u` (e.g.,
            `"A2"`, `"SU(3)"`, or family letter `"A"`).
        u_highest_weight (Sequence[int] | str): Dominant highest weight
            `lambda_u` or representation selector (`"fundamental"`,
            `"antifundamental"`, `"adjoint"`).
        v_algebra (str): Lie algebra identifier `g_v` of node `v` (e.g.,
            `"A1"`, `"SU(2)"`, or family letter `"A"`).
        v_highest_weight (Sequence[int] | str): Dominant highest weight
            `lambda_v` or representation selector.
        u_fugacities (Sequence[sp.Expr | sp.Symbol]): Fugacity variables for
            node `u`.
        v_fugacities (Sequence[sp.Expr | sp.Symbol]): Fugacity variables for
            node `v`.
        slansky (bool, optional): If True, uses Slansky Dynkin numbering.
            Defaults to False.

    Returns:
        SeriesResult: The bifundamental hypermultiplet character polynomial.
    """
    u_alg, u_hw = _normalize_bifund_leg(
        u_algebra, u_highest_weight, u_fugacities, slansky
    )
    v_alg, v_hw = _normalize_bifund_leg(
        v_algebra, v_highest_weight, v_fugacities, slansky
    )

    char_u = irrep_character(u_alg, u_hw, u_fugacities, slansky=slansky)
    char_v = irrep_character(v_alg, v_hw, v_fugacities, slansky=slansky)

    u_bar_dynkin = get_conjugate_weight(u_alg, u_hw, slansky=slansky)
    v_bar_dynkin = get_conjugate_weight(v_alg, v_hw, slansky=slansky)

    char_u_bar = irrep_character(
        u_alg, u_bar_dynkin, u_fugacities, slansky=slansky
    )
    char_v_bar = irrep_character(
        v_alg, v_bar_dynkin, v_fugacities, slansky=slansky
    )

    import sympy as sp

    res = char_u * char_v_bar + char_u_bar * char_v
    return res._clone(sp.expand(res.expr))
