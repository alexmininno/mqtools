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

def FindWeylMapping(poly_src, vars_src, poly_tgt, vars_tgt):
    """
    Finds an isomorphic variable mapping between two characters by aligning
    their simple roots using Weyl permutations.
    """
    import sympy as sp
    import numpy as np
    import itertools

    poly_src = sp.expand(poly_src)
    poly_tgt = sp.expand(poly_tgt)

    def extract_exponents(poly, variables):
        if poly.is_Add:
            terms = poly.args
        else:
            terms = [poly]
        exps = []
        for term in terms:
            powers = term.as_powers_dict()
            exp_vec = [int(powers.get(v, 0)) for v in variables]
            if any(e != 0 for e in exp_vec):
                exps.append(exp_vec)
        # Remove duplicates
        unique_exps = []
        for e in exps:
            if e not in unique_exps:
                unique_exps.append(e)
        return np.array(unique_exps)

    exps_src = extract_exponents(poly_src, vars_src)
    exps_tgt = extract_exponents(poly_tgt, vars_tgt)

    if len(exps_src) == 0 or len(exps_tgt) == 0:
        return "Failed: Extracted empty root systems."

    target_sorted = sorted([tuple(x) for x in exps_tgt])

    def get_simple_roots(roots):
        k = roots.shape[1]
        while True:
            t = np.random.uniform(-1, 1, k)
            projections = roots @ t
            if np.min(np.abs(projections)) > 1e-5:
                break
        
        pos_roots = roots[projections > 0]
        
        simple_roots = []
        for v in pos_roots:
            is_simple = True
            for r in pos_roots:
                if not np.array_equal(v, r):
                    diff = v - r
                    # Check if diff is in pos_roots
                    if any(np.array_equal(diff, pr) for pr in pos_roots):
                        is_simple = False
                        break
            if is_simple:
                simple_roots.append(v)
        return np.array(simple_roots)

    basisX = get_simple_roots(exps_src)
    basisY = get_simple_roots(exps_tgt)

    if len(basisX) != len(vars_src) or len(basisY) != len(vars_tgt):
        return f"Failed: Extracted {len(basisX)} and {len(basisY)} simple roots instead of {len(vars_src)}."

    final_M = None
    for p in itertools.permutations(range(len(basisY))):
        basisY_perm = basisY[list(p)]
        try:
            M = np.linalg.solve(basisX, basisY_perm)
        except np.linalg.LinAlgError:
            continue
            
        M_round = np.round(M)
        if np.allclose(M, M_round, atol=1e-5):
            M_int = M_round.astype(int)
            mapped_src = exps_src @ M_int
            mapped_sorted = sorted([tuple(x) for x in mapped_src])
            if mapped_sorted == target_sorted:
                final_M = M_int
                break

    if final_M is None:
        return "Failed: No isomorphic mapping found between the root systems."

    rules = {}
    for i in range(len(vars_src)):
        mapped_val = 1
        for j in range(len(vars_tgt)):
            if final_M[i, j] != 0:
                mapped_val *= vars_tgt[j] ** int(final_M[i, j])
        rules[vars_src[i]] = mapped_val

    return rules
