import sympy as sp
import numpy as np
import itertools
from .lieart import (
    FugRoots,
    FugRep,
    TFRep,
    FindWeylMapping,
    IdentifyAndMap,
    find_lie_algebras_by_dimension,
    MakeItCharacter,
    RootSpace,
)

__all__ = [
    "FugRoots",
    "FugRep",
    "TFRep",
    "FindWeylMapping",
    "IdentifyAndMap",
    "find_lie_algebras_by_dimension",
    "MakeItCharacter",
    "monomial_coefficient",
    "char",
    "highest_weights_from",
    "character_decomposition",
]


def monomial_coefficient(expr, vars, exponents):
    """
    Extracts the coefficient of the monomial product(vars[i]**exponents[i]) from expr.
    Matches Mathematica's MonomialCoefficient.
    """
    if len(vars) != len(exponents):
        raise ValueError(f"Length of variables ({len(vars)}) and exponents ({len(exponents)}) do not match.")

    res = expr
    for v, n in zip(vars, exponents):
        res = res.coeff(v, n)
    return res


def char(algebra, weights, vars=None):
    """
    Returns the character of the representation with given highest weights.
    algebra: str (e.g. "A2") or RootSpace object.
    weights: list of integers (Dynkin labels).
    vars: list of sympy variables. If None, uses default variables.
    """
    if vars is None:
        # Heuristic to find variables or create them
        rank = len(weights)
        vars = [sp.Symbol(f"z{i+1}") for i in range(rank)]

    return TFRep(algebra, weights, vars)


def highest_weights_from(expr, vars, algebra="A"):
    """
    Identifies the highest weights of a polynomial given the algebra.
    Matches Mathematica's HighestWeightsFrom.
    """
    expr = sp.expand(expr)

    # Handle algebra string vs RootSpace
    if isinstance(algebra, str):
        if len(algebra) == 1:
            # e.g. "A" -> "A{rank}"
            algebra = f"{algebra}{len(vars)}"
        rs = RootSpace(algebra)
    else:
        rs = algebra

    # Extract all exponents
    def get_exponents(poly, variables):
        if poly.is_Add:
            terms = poly.args
        else:
            terms = [poly]

        exps = []
        for term in terms:
            e = []
            powers_dict = term.as_powers_dict()
            for v in variables:
                p = powers_dict.get(v, 0)
                e.append(int(p))
            # We only care about non-negative exponents if we want highest weights
            if all(x >= 0 for x in e):
                exps.append(tuple(e))
        return list(set(exps))

    dom_w = get_exponents(expr, vars)
    if not dom_w:
        return [tuple([0] * rs.rank)]

    # Convert to Simple Root basis for partial ordering
    # lambda = sum w_i omega_i = sum w_i (A^-1)_ij alpha_j
    # coefficients in alpha_j basis are w * (A^-1)^T = w * (A^T)^-1
    # Actually, in our Cartan matrix definition, A_ij = <alpha_i, alpha_j^v>
    # Simple roots are expansion of fundamental weights?
    # No, weights are expansion of simple roots.
    inv_cartan = rs.cartan_matrix_inv
    
    # Simple basis representation: w @ inv_cartan
    simple_basis = [np.array(w) @ inv_cartan for w in dom_w]

    # Partial ordering: w1 >= w2 if w1 - w2 is a sum of simple roots with non-negative coefficients.
    n = len(dom_w)
    drop_indices = set()
    for i, j in itertools.combinations(range(n), 2):
        diff = simple_basis[i] - simple_basis[j]
        # Check if diff is all >= 0 (up to small epsilon)
        if all(x > -1e-9 for x in diff):
            # w[i] >= w[j]
            if not all(abs(x) < 1e-9 for x in diff):
                drop_indices.add(j)
        elif all(x < 1e-9 for x in diff):
            # w[i] <= w[j]
            drop_indices.add(i)

    highest = [dom_w[i] for i in range(n) if i not in drop_indices]
    return highest


def character_decomposition(expr, vars, algebra="A", max_iter=30):
    """
    Decomposes a polynomial into a sum of characters of the given algebra.
    Returns an association (dictionary) of {weight: multiplicity}.
    Matches Mathematica's CharacterDecomposition.
    """
    expr = sp.expand(expr)
    chars = {}
    
    curr_expr = expr
    iteration = 0
    while curr_expr != 0 and iteration < max_iter:
        ws = highest_weights_from(curr_expr, vars, algebra)
        
        # In each iteration, we might find multiple "highest" weights if the expression 
        # is a sum of independent representations.
        for w in ws:
            coef = monomial_coefficient(curr_expr, vars, w)
            if coef == 0:
                continue
            
            w_tuple = tuple(w)
            chars[w_tuple] = chars.get(w_tuple, 0) + coef
            
            # Subtract the character
            char_val = char(algebra, w, vars)
            curr_expr = sp.expand(curr_expr - coef * char_val)
        
        iteration += 1
        if curr_expr.is_number and abs(curr_expr) < 1e-9:
            break

    return chars


def higgs_bifundamental_character(
    u_rep_str, u_dynkin, v_rep_str, v_dynkin, x_vars_u, x_vars_v
):
    r"""
    Computes \sum_a \sum_b (u_a/v_b + v_b/u_a)
    using the characters FugRep.
    Actually, character of Bifundamental is Character(U) * Character(V_bar)
    For hypermultiplet it is T * (Char(U)Char(Vbar) + Char(Ubar)Char(V)).
    """
    char_u = FugRep(u_rep_str, u_dynkin, x_vars_u)
    char_v = FugRep(v_rep_str, v_dynkin, x_vars_v)

    # We may need to know how to conjugate representations (e.g. x_i -> 1/x_i)
    # or just use the Character!
    # For now, just expose the LieART equivalents.
    return char_u, char_v
