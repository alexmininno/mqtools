r"""Auxiliary polynomials and Dynkin representation helpers for Higgs branches.

Provides residue polynomial classes and Dynkin label generators for fundamental
and adjoint representations of classical and exceptional gauge algebras.
"""

from mqtools.liealgebras import (
    adjoint_highest_weight,
    dynkin_bourbaki_to_slansky,
    get_conjugate_weight,
)
from mqtools.liealgebras.characters import irrep_character


def get_dynkin(
    algebra, rank, rep_type="fundamental", slansky: bool = False
):
    """Returns the Dynkin labels for a given representation.

    Args:
        algebra (str): The algebra family
            ('A', 'B', 'C', 'D', 'E', 'F', 'G').
        rank (int): The rank of the algebra.
        rep_type (str): 'fundamental', 'antifundamental', or 'adjoint'.
        slansky (bool): If True, returns the labels in the Slansky convention.

    Returns:
        list: The Dynkin labels.
    """
    if rank == 0:
        return []

    alg_str = f"{algebra}{rank}"

    if rep_type == "adjoint":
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
    if rep_type == "antifundamental":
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

    def __init__(self, data_dict, actual_vars):
        """Initializes the polynomial from monomial weight mappings.

        Args:
            data_dict (dict): Exponent tuples mapped to numerical
                coefficients.
            actual_vars (list): Coordinate symbols indexing the exponent
                vectors.
        """
        self.data_dict = data_dict
        self.actual_vars = actual_vars
        self.vals = list(data_dict.values())

    def get_constant_term(self):
        """Evaluates and returns the constant term of the polynomial.

        Returns the zero-weight coefficient corresponding to the
        gauge-invariant residue evaluated over the maximal torus.
        """
        if not self.actual_vars:
            return sum(self.data_dict.values())
        zero_key = tuple([0] * len(self.actual_vars))
        return self.data_dict.get(zero_key, 0.0)

    def to_sympy(self):
        """Converts the dictionary-based polynomial into a `sympy` expression.

        Applies exact integer casting for numerical coefficients evaluated
        within machine precision bounds.
        """
        expr = 0
        for k, v in self.data_dict.items():
            term = v
            if isinstance(term, complex) and abs(term.imag) < 1e-10:
                term = term.real
                if abs(term - round(term)) < 1e-10:
                    term = round(term)
            for i, var in enumerate(self.actual_vars):
                if k[i] != 0:
                    term *= var ** int(k[i])
            expr += term
        return expr


def higgs_bifundamental_character(
    u_algebra,
    u_highest_weight,
    v_algebra,
    v_highest_weight,
    x_vars_u,
    x_vars_v,
    slansky: bool = False,
):
    r"""Evaluates the character polynomial for a bifundamental hypermultiplet.

    The character is given by $\chi_U \chi_{\bar{V}} + \chi_{\bar{U}} \chi_V$.
    """
    char_u = irrep_character(
        u_algebra, u_highest_weight, x_vars_u, slansky=slansky
    )
    char_v = irrep_character(
        v_algebra, v_highest_weight, x_vars_v, slansky=slansky
    )

    u_bar_dynkin = get_conjugate_weight(
        u_algebra, u_highest_weight, slansky=slansky
    )
    v_bar_dynkin = get_conjugate_weight(
        v_algebra, v_highest_weight, slansky=slansky
    )

    char_u_bar = irrep_character(
        u_algebra, u_bar_dynkin, x_vars_u, slansky=slansky
    )
    char_v_bar = irrep_character(
        v_algebra, v_bar_dynkin, x_vars_v, slansky=slansky
    )

    return char_u * char_v_bar + char_u_bar * char_v
