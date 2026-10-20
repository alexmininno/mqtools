r"""Auxiliary polynomials and Dynkin representation helpers for Higgs branches.

Provides residue polynomial classes and Dynkin label generators for fundamental
and adjoint representations of classical and exceptional gauge algebras.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from mqtools.liealgebras import (
    adjoint_highest_weight,
    dynkin_bourbaki_to_slansky,
    get_conjugate_weight,
)
from mqtools.liealgebras.characters import irrep_character


def get_dynkin(
    algebra: str,
    rank: int,
    irrep: str = "fundamental",
    slansky: bool = False,
) -> list[int]:
    """Returns the Dynkin labels for a given representation.

    Args:
        algebra (str): The algebra family
            ('A', 'B', 'C', 'D', 'E', 'F', 'G').
        rank (int): The rank of the algebra.
        irrep (str): 'fundamental', 'antifundamental', or 'adjoint'.
        slansky (bool): If True, returns the labels in the Slansky convention.

    Returns:
        list: The Dynkin labels.
    """
    if rank == 0:
        return []

    alg_str = f"{algebra}{rank}"

    if irrep == "adjoint":
        return list(adjoint_highest_weight(alg_str, slansky=slansky))

    # Build fundamental (defining vector) representation in Bourbaki
    dynkin = [0] * rank
    if algebra == "A":
        dynkin[0] = 1
    elif algebra == "B":
        if rank == 1:
            dynkin[0] = 2
        else:
            dynkin[0] = 1
    elif algebra == "C":
        dynkin[0] = 1
    elif algebra == "D":
        if rank == 2:
            dynkin[0] = 1
            dynkin[1] = 1
        elif rank == 3:
            dynkin[1] = 1
        else:
            dynkin[0] = 1
    elif algebra == "E":
        if rank == 6:
            dynkin[0] = 1
        elif rank == 7:
            dynkin[6] = 1
        elif rank == 8:
            dynkin[7] = 1
    elif algebra == "F":
        dynkin[3] = 1
    elif algebra == "G":
        dynkin[0] = 1

    # Dynamically conjugate if antifundamental is requested
    if irrep == "antifundamental":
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
        self.data_dict = data_dict
        self.fugacities = fugacities
        self.vals = list(data_dict.values())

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


def higgs_bifundamental_character(
    u_algebra: str,
    u_highest_weight: Sequence[int],
    v_algebra: str,
    v_highest_weight: Sequence[int],
    u_fugacities: Sequence[Any],
    v_fugacities: Sequence[Any],
    slansky: bool = False,
) -> Any:
    r"""Evaluates the character polynomial for a bifundamental hypermultiplet.

    The character is given by $\chi_U \chi_{\bar{V}} + \chi_{\bar{U}} \chi_V$.

    Args:
        u_algebra (str): Lie algebra identifier $\mathfrak{g}_u$ of node $u$.
        u_highest_weight (Sequence[int]): Dominant highest weight $\lambda_u$.
        v_algebra (str): Lie algebra identifier $\mathfrak{g}_v$ of node $v$.
        v_highest_weight (Sequence[int]): Dominant highest weight $\lambda_v$.
        u_fugacities (Sequence[sp.Expr | sp.Symbol]): Fugacity variables for
            node $u$.
        v_fugacities (Sequence[sp.Expr | sp.Symbol]): Fugacity variables for
            node $v$.
        slansky (bool, optional): If True, uses Slansky Dynkin numbering.
            Defaults to False.

    Returns:
        sp.Expr: The bifundamental hypermultiplet character polynomial.
    """
    char_u = irrep_character(
        u_algebra, u_highest_weight, u_fugacities, slansky=slansky
    )
    char_v = irrep_character(
        v_algebra, v_highest_weight, v_fugacities, slansky=slansky
    )

    u_bar_dynkin = get_conjugate_weight(
        u_algebra, u_highest_weight, slansky=slansky
    )
    v_bar_dynkin = get_conjugate_weight(
        v_algebra, v_highest_weight, slansky=slansky
    )

    char_u_bar = irrep_character(
        u_algebra, u_bar_dynkin, u_fugacities, slansky=slansky
    )
    char_v_bar = irrep_character(
        v_algebra, v_bar_dynkin, v_fugacities, slansky=slansky
    )

    return char_u * char_v_bar + char_u_bar * char_v
