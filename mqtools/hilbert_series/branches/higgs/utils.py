def get_dynkin(algebra_fam, rank, rep_type="fundamental"):
    """
    Returns the Dynkin labels for a given representation.

    Args:
        algebra_fam (str): The algebra family ('A', 'B', 'C', 'D').
        rank (int): The rank of the algebra.
        rep_type (str): 'fundamental', 'antifundamental', or 'adjoint'.
    
    Returns:
        list: The Dynkin labels.
    """
    if rank == 0:
        return []
    dynkin = [0] * rank
    if rep_type == "fundamental":
        if algebra_fam == "B" and rank == 1:
            dynkin[0] = 2
        elif algebra_fam == "D":
            if rank == 2:
                dynkin[0] = 1
                dynkin[1] = 1
            elif rank == 3:
                dynkin[1] = 1
            else:
                dynkin[0] = 1
        else:
            dynkin[0] = 1
    elif rep_type == "antifundamental":
        if algebra_fam == "A":
            dynkin[-1] = 1
        else:
            if algebra_fam == "B" and rank == 1:
                dynkin[0] = 2
            elif algebra_fam == "D":
                if rank == 2:
                    dynkin[0] = 1
                    dynkin[1] = 1
                elif rank == 3:
                    dynkin[1] = 1
                else:
                    dynkin[0] = 1
            else:
                dynkin[0] = 1
    elif rep_type == "adjoint":
        if algebra_fam == "A":
            if rank == 1:
                dynkin[0] = 2
            else:
                dynkin[0] = 1
                dynkin[-1] = 1
        elif algebra_fam == "C":
            dynkin[0] = 2
        elif algebra_fam in ("B", "D"):
            if rank == 1:
                dynkin[0] = 2
            else:
                dynkin[1] = 1
    return dynkin


class ResPoly:
    """
    A dictionary-backed representation of multivariate polynomials over character fugacities. It stores polynomial expansions as mappings from exponent tuples to numerical coefficients, used to track terms prior to constant-term extraction in Higgs branch contour integrals.
    """

    def __init__(self, data_dict, actual_vars):
        self.data_dict = data_dict
        self.actual_vars = actual_vars
        self.vals = list(data_dict.values())

    def get_constant_term(self):
        """
        Evaluates and returns the constant term (zero-weight coefficient) of the polynomial, corresponding to the gauge-invariant residue evaluated over the maximal torus.
        """
        if not self.actual_vars:
            return sum(self.data_dict.values())
        zero_key = tuple([0] * len(self.actual_vars))
        return self.data_dict.get(zero_key, 0.0)

    def to_sympy(self):
        """
        Converts the dictionary-based polynomial into a `sympy` algebraic expression, applying exact integer casting for numerical coefficients evaluated within machine precision bounds.
        """
        expr = 0
        for k, v in self.data_dict.items():
            term = v
            if isinstance(term, complex) and abs(term.imag) < 1e-10:
                term = term.real
                if abs(term - round(term)) < 1e-10:
                    term = int(round(term))
            for i, var in enumerate(self.actual_vars):
                if k[i] != 0:
                    term *= var ** int(k[i])
            expr += term
        return expr
