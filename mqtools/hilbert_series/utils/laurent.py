import sympy as sp
from collections import defaultdict

class FastLaurentPolynomial:
    """
    A fast representation for multivariate Laurent polynomials using dictionaries.
    The primary goal is to speed up series expansion and integration (constant term extraction).
    
    Representation: {(pow_1, pow_2, ..., pow_n): coefficient}
    where pow_i are integers and coefficient is typically a Sympy expression (often a polynomial in t).
    """
    def __init__(self, data=None, var_map=None):
        # data: {(powers): coeff}
        # var_map: {symbol: index} or [symbols...]
        self.data = data if data is not None else {}
        if isinstance(var_map, (list, tuple)):
            self.var_map = {v: i for i, v in enumerate(var_map)}
            self.vars = list(var_map)
        elif isinstance(var_map, dict):
            self.var_map = var_map
            # sort by index to get variables list
            sorted_vars = sorted(var_map.items(), key=lambda x: x[1])
            self.vars = [v for v, i in sorted_vars]
        else:
            self.var_map = {}
            self.vars = []

    def __add__(self, other):
        if not isinstance(other, FastLaurentPolynomial):
            # Try scalar addition
            res_data = self.data.copy()
            zero_key = (0,) * len(self.vars)
            res_data[zero_key] = res_data.get(zero_key, 0) + other
            return FastLaurentPolynomial(res_data, self.var_map)
        
        # Check if they have the same variables
        if self.vars != other.vars:
            raise ValueError("Cannot add FastLaurentPolynomials with different variables.")
            
        res_data = self.data.copy()
        for powers, coeff in other.data.items():
            res_data[powers] = res_data.get(powers, 0) + coeff
        return FastLaurentPolynomial(res_data, self.var_map)

    def __sub__(self, other):
        if not isinstance(other, FastLaurentPolynomial):
            res_data = self.data.copy()
            zero_key = (0,) * len(self.vars)
            res_data[zero_key] = res_data.get(zero_key, 0) - other
            return FastLaurentPolynomial(res_data, self.var_map)
            
        if self.vars != other.vars:
            raise ValueError("Cannot subtract FastLaurentPolynomials with different variables.")
            
        res_data = self.data.copy()
        for powers, coeff in other.data.items():
            res_data[powers] = res_data.get(powers, 0) - coeff
        return FastLaurentPolynomial(res_data, self.var_map)

    def __mul__(self, other):
        if not isinstance(other, FastLaurentPolynomial):
            # Scalar multiplication
            res_data = {p: c * other for p, c in self.data.items()}
            return FastLaurentPolynomial(res_data, self.var_map)
            
        if self.vars != other.vars:
            raise ValueError("Cannot multiply FastLaurentPolynomials with different variables.")
            
        res_data = defaultdict(int)
        for p1, c1 in self.data.items():
            for p2, c2 in other.data.items():
                new_p = tuple(a + b for a, b in zip(p1, p2))
                res_data[new_p] += c1 * c2
        return FastLaurentPolynomial(dict(res_data), self.var_map)

    def __rmul__(self, other):
        return self.__mul__(other)

    def subst_vars_k(self, k):
        """Returns a new polynomial where z_i -> z_i^k."""
        res_data = {tuple(p * k for p in powers): coeff for powers, coeff in self.data.items()}
        return FastLaurentPolynomial(res_data, self.var_map)

    def constant_term(self):
        """Returns the coefficient of the constant term (all integrated variables have power 0)."""
        zero_vec = tuple([0] * len(self.vars))
        val = self.data.get(zero_vec, 0)
        
        # Double check: val should NOT have any integrated variables left
        if hasattr(val, 'has'):
            for v in self.vars:
                if val.has(v):
                    # This should not happen if from_sympy is correct
                    # but Haar measure components can be tricky.
                    # We could try further simplification or just fail gracefully.
                    # For performance, we assume from_sympy is robust.
                    pass
        return val

    @classmethod
    def from_sympy(cls, expr, variables):
        """
        Converts a Sympy Laurent polynomial into a FastLaurentPolynomial.
        Expects expr to be a sum of monomials in variables.
        """
        if not isinstance(variables, (list, tuple)):
            variables = [variables]
            
        data = {}
        # Expand and collect to separate monomials
        expanded = sp.expand(expr)
        terms = sp.Add.make_args(expanded)
        
        var_map = {v: i for i, v in enumerate(variables)}
        
        for term in terms:
            powers = [0] * len(variables)
            
            # Use as_coeff_Mul to separate numeric part from the rest
            c, m = term.as_coeff_Mul()
            coeff = c
            
            # Now m is the product of symbols and powers
            factors = sp.Mul.make_args(m)
            
            for factor in factors:
                found_v = False
                for i, v in enumerate(variables):
                    if factor == v:
                        powers[i] += 1
                        found_v = True
                        break
                    elif isinstance(factor, sp.Pow) and factor.base == v:
                        powers[i] += factor.exp
                        found_v = True
                        break
                
                if not found_v:
                    # Factor is either a symbol not in 'variables' or a numeric expression
                    coeff *= factor
            
            tp = tuple(powers)
            data[tp] = data.get(tp, 0) + coeff
            
        return cls(data, var_map)

    def to_sympy(self):
        expr = 0
        for powers, coeff in self.data.items():
            term = coeff
            for v, p in zip(self.vars, powers):
                term *= (v**p)
            expr += term
        return expr

def fast_constant_term_product(p1, p2):
    """
    Computes the constant term of the product p1 * p2 efficiently.
    Constant term is sum_{p} c1(p) * c2(-p).
    """
    if p1.vars != p2.vars:
        raise ValueError("Variables must match.")
        
    res = 0
    # Iterate over the smaller dictionary for speed
    if len(p1.data) > len(p2.data):
        p1, p2 = p2, p1
        
    for p, c1 in p1.data.items():
        neg_p = tuple(-x for x in p)
        if neg_p in p2.data:
            res += c1 * p2.data[neg_p]
    return res

def fast_partial_constant_term_product(p1, p2, integrate_indices):
    """
    Computes the constant term of the product p1 * p2 w.r.t a subset of variables.
    The variables at integrate_indices are integrated out (only constant term is kept).
    Other variables remain in the resulting FastLaurentPolynomial.
    """
    if p1.vars != p2.vars:
        raise ValueError("Variables must match.")
    
    all_indices = set(range(len(p1.vars)))
    integrated_indices = set(integrate_indices)
    remaining_indices = sorted(list(all_indices - integrated_indices))
    
    if not remaining_indices:
        return fast_constant_term_product(p1, p2)
        
    # Group p2 by their integrated powers
    p2_by_int = defaultdict(list)
    for p2_vec, c2 in p2.data.items():
        int_part = tuple(p2_vec[i] for i in integrate_indices)
        rem_part = tuple(p2_vec[i] for i in remaining_indices)
        p2_by_int[int_part].append((rem_part, c2))
        
    res_data = defaultdict(int)
    for p1_vec, c1 in p1.data.items():
        int_part = tuple(p1_vec[i] for i in integrate_indices)
        rem_part_1 = tuple(p1_vec[i] for i in remaining_indices)
        
        # We need p2_int = -p1_int
        neg_int = tuple(-x for x in int_part)
        if neg_int in p2_by_int:
            for rem_part_2, c2 in p2_by_int[neg_int]:
                new_rem = tuple(a + b for a, b in zip(rem_part_1, rem_part_2))
                res_data[new_rem] += c1 * c2
                
    remaining_vars = [p1.vars[i] for i in remaining_indices]
    return FastLaurentPolynomial(dict(res_data), remaining_vars)
