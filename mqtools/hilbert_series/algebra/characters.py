import sympy as sp
import numpy as np
import itertools
from .lieart import RootSpace, Representation, find_lie_algebras_by_dimension, dynkin_slansky_to_bourbaki, get_conjugate_weight, dynkin_bourbaki_to_slansky

__all__ = [
    "FugRoots",
    "FugRep",
    "TFRep",
    "FindWeylMapping",
    "IdentifyAndMap",
    "find_lie_algebras_by_dimension",
    "MakeItCharacter",
    "monomial_coefficient",
    "highest_weights_from",
    "character_decomposition",
    "haar_measure",
]


def StarProduct(A_matrix, T_vars):
    r"""
    Given a matrix `A_matrix` where each row corresponds to a root or weight vector $\alpha$, this function computes the monomial $\prod_i T_i^{\alpha_i}$ for each row.
    It returns a list of these monomials.
    """
    if not isinstance(T_vars, (list, tuple)):
        T_vars = [T_vars]

    result = []
    for row in A_matrix:
        term = 1
        for i, val in enumerate(row):
            term *= T_vars[i] ** val
        result.append(term)
    return result


def FugRoots(G, x_vars, slansky: bool = False):
    r"""
    Evaluates the sum over all non-zero roots $\alpha \in \Phi$ of the corresponding fugacity monomials $\prod_i x_i^{\alpha_i}$.
    Cartan elements (which evaluate to 1) are explicitly excluded from the summation.
    """
    if isinstance(G, str):
        if G == "U1":
            return 0
        rs = RootSpace(G)
        alg_str = G
    else:
        rs = G
        alg_str = rs.alg_str

    pos_roots = rs.get_positive_roots_dynkin()
    if slansky:
        pos_roots = [tuple(dynkin_bourbaki_to_slansky(alg_str, tuple(r))) for r in pos_roots]
        
    all_roots = pos_roots + [tuple(-x for x in r) for r in pos_roots]

    star_prod = StarProduct(all_roots, x_vars)
    # DeleteCases[..., 1]
    filtered = [term for term in star_prod if term != 1]

    return sp.Add(*filtered) if filtered else 0


def FugRep(G, dynkin, x_vars, slansky: bool = False):
    r"""
    Generates the list of weight monomials $\prod_i x_i^{w_i}$ for a representation of the Lie algebra $G$ characterized by the highest weight `dynkin`.
    The weights are expanded according to their multiplicities.
    """
    if isinstance(G, str):
        if G == "U1":
            charge = dynkin[0]
            return [x_vars[0] ** charge]
        if G == "A0":
            return [1]
        rs = RootSpace(G)
    else:
        rs = G

    rep = Representation(rs, dynkin, slansky=slansky)
    sys = rep.generate_full_weight_system(slansky=slansky)

    # Expand the weights by their multiplicity to match List@@@WeightSystem
    weights = []
    for w, m in sys:
        for _ in range(int(m)):
            weights.append(w)

    return StarProduct(weights, x_vars)


def TFRep(G, dynkin, vars=None, slansky: bool = False):
    r"""
    Computes the character $\chi_R = \sum_{w \in R} \dim(w) \prod_i z_i^{w_i}$ of the representation $R$ of the Lie algebra $G$ characterized by the highest weight `dynkin`.
    If no variables are provided, generic variables $z_i$ are generated.
    """
    if vars is None:
        rank = len(dynkin)
        vars = [sp.Symbol(f"z{i+1}") for i in range(rank)]
    return sp.Add(*FugRep(G, dynkin, vars, slansky=slansky))


def GetAdjointChar(alg_str, x_vars, slansky: bool = False):
    r"""
    Computes the character of the adjoint representation for the Lie algebra `alg_str`.
    It evaluates the sum over all roots and includes the Cartan elements by adding the rank of the algebra.
    """
    if alg_str == "U1":
        return 1
    rs = RootSpace(alg_str)
    # Adjoint = FugRoots + rank (Cartans)
    return FugRoots(rs, x_vars, slansky=slansky) + rs.rank


def MakeItCharacter(configs, vars_list):
    r"""
    Evaluates the composite adjoint character for a list of algebra configurations (e.g., `["A2 + B2"]`).
    It partitions the flattened list `vars_list` according to the rank of each component algebra and sums the individual adjoint characters.
    """
    results = []
    for config in configs:
        alg_strings = config.split(" + ")
        char_val = 0
        var_idx = 0
        for alg in alg_strings:
            if alg == "U1":
                r = 1
            else:
                r = RootSpace(alg).rank
            sub_vars = vars_list[var_idx : var_idx + r]
            char_val += GetAdjointChar(alg, sub_vars)
            var_idx += r
        results.append(char_val)
    return results


def IdentifyAndMap(poly, vars_source, vars_target):
    r"""
    Identifies the Lie algebra corresponding to the character polynomial `poly` and computes the Weyl mapping from `vars_source` to `vars_target`.
    It determines the dimension by evaluating the character at $1$, determines candidate algebras, and attempts to find a matching simple root basis.
    """
    import sympy as sp

    poly = sp.expand(poly)
    # Convert any 1.0 to 1 in coeffs
    poly = sp.expand(poly)
    poly = poly.xreplace(
        {c: int(c) for c in poly.atoms(sp.Float) if abs(c - round(c)) < 1e-9}
    )

    # Use the explicitly provided vars_source. Filter out 't' if it's there.
    vars_source_found = sorted(
        [v for v in vars_source if str(v) != "t"], key=lambda x: str(x)
    )
    r_source = len(vars_source_found)

    # Target variables for candidate matching
    r_target_init = len(vars_target)

    # We evaluator dimension at 1 to find candidates
    try:
        d = int(poly.subs({v: 1 for v in vars_source_found}))
    except Exception:
        # Fallback if subsidy fails due to 0/0 or other symbolic issues
        from sympy import limit

        d = d_val = poly.subs({v: 1 for v in vars_source_found})
        if not d.is_number:
            for v in vars_source_found:
                d = limit(d, v, 1)
        d = int(d)

    print(
        f"Input Source Rank (found): {r_source} | Init Target Rank: {r_target_init} | Dimension: {d}"
    )

    # Try different target ranks. Often U(N) flavor results in SU(N) adjoint (rank-1 reduction)
    # or U(1) gauge node adds a global U(1) variable (like baryon number).
    # We try ranks near r_source.
    ranks_to_try = sorted(
        list(set([r_source, r_source - 1, r_source + 1, r_target_init])), reverse=True
    )
    ranks_to_try = [r for r in ranks_to_try if r >= 1]

    successful_matches = []

    for r_test in ranks_to_try:
        print(f"Testing configurations for rank {r_test}...", flush=True)
        candidates = find_lie_algebras_by_dimension(d, r=r_test, include_u1=True)
        if r_test == 3 and d == 15 and "A3" in candidates and "D3" in candidates:
            # Reorder to try D3 first
            candidates = ["D3"] + [c for c in candidates if c != "D3"]

        test_vars = [sp.Symbol(f"y{i+1}") for i in range(r_test)]
        for cand_str in candidates:
            print(f"  -> Testing config: {cand_str}", flush=True)
            try:
                tgt_chars = MakeItCharacter([cand_str], test_vars)
                if tgt_chars:
                    tgt_char = tgt_chars[0]
                    mapping = FindWeylMapping(
                        poly, vars_source_found, tgt_char, test_vars
                    )
                    if mapping is not None:
                        print(
                            f"Match Found with {cand_str}! Mapping: {mapping}",
                            flush=True,
                        )
                        successful_matches.append(
                            {"config": cand_str, "mapping": mapping}
                        )
                    else:
                        print(f"    Mapping failed for {cand_str}", flush=True)
            except Exception as e:
                print(f"    Error testing {cand_str}: {e}")

    if successful_matches:
        return successful_matches

    return "No isomorphic mapping found."


def monomial_coefficient(expr, vars, exponents):
    r"""
    Extracts the coefficient of the monomial $\prod_i \text{vars}_i^{\text{exponents}_i}$ from the polynomial expression `expr`.
    """
    if len(vars) != len(exponents):
        raise ValueError(
            f"Length of variables ({len(vars)}) and exponents ({len(exponents)}) do not match."
        )

    res = expr
    for v, n in zip(vars, exponents):
        res = res.coeff(v, n)
    return res


def highest_weights_from(expr, vars, algebra="A", slansky: bool = False):
    r"""
    Identifies the highest weights of the character polynomial `expr` for the specified `algebra`.
    It extracts all weight vectors and determines the maximal elements under the partial ordering induced by the simple roots.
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
    if slansky:
        bourbaki_ws = [dynkin_slansky_to_bourbaki(rs.alg_str, w) for w in dom_w]
        simple_basis = [np.array(w) @ inv_cartan for w in bourbaki_ws]
    else:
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


def character_decomposition(expr, vars, algebra="A", max_iter=30, slansky: bool = False):
    r"""
    Decomposes a polynomial `expr` into a sum of irreducible characters of the specified `algebra`.
    It iteratively identifies highest weights, extracts their coefficients, and subtracts the corresponding irreducible characters. Returns a dictionary mapping highest weights to their multiplicities.
    """
    if isinstance(algebra, str) and " + " in algebra:
        algs = algebra.split(" + ")
        alg_first = algs[0]
        if alg_first == "U1":
            r_first = 1
        else:
            r_first = RootSpace(alg_first).rank

        vars_first = vars[:r_first]
        vars_rest = vars[r_first:]
        algebra_rest = " + ".join(algs[1:])

        decomp_first = character_decomposition(expr, vars_first, alg_first, max_iter, slansky=slansky)

        final_chars = {}
        for w_first, coef_expr in decomp_first.items():
            if coef_expr == 0:
                continue
            decomp_rest = character_decomposition(
                coef_expr, vars_rest, algebra_rest, max_iter, slansky=slansky
            )
            for w_rest, mult in decomp_rest.items():
                if mult == 0:
                    continue
                if " + " in algebra_rest:
                    w_combined = (w_first,) + w_rest
                else:
                    w_combined = (w_first, w_rest)
                final_chars[w_combined] = final_chars.get(w_combined, 0) + mult

        return final_chars

    if algebra == "U1":
        u = vars[0]
        expr = sp.expand(expr)
        if expr == 0:
            return {}

        if expr.is_Add:
            terms = expr.args
        else:
            terms = [expr]

        chars = {}
        processed_qs = set()
        for term in terms:
            powers = term.as_powers_dict()
            q = int(powers.get(u, 0))
            if q not in processed_qs:
                processed_qs.add(q)
                c = sp.simplify(expr.coeff(u, q))
                if c != 0:
                    chars[(q,)] = c
        return chars

    expr, reps = sp.posify(expr)
    expr = sp.expand(expr).subs(reps)
    chars = {}

    rs = RootSpace(algebra) if isinstance(algebra, str) else algebra
    inv_cartan = rs.cartan_matrix_inv

    poly_dict = {}
    if expr != 0:
        terms = expr.args if expr.is_Add else [expr]
        for term in terms:
            coeff, term_no_coeff = term.as_coeff_Mul()
            powers = term_no_coeff.as_powers_dict()
            w = tuple(int(powers.get(v, 0)) for v in vars)
            poly_dict[w] = poly_dict.get(w, 0) + coeff

    poly_dict = {w: c for w, c in poly_dict.items() if c != 0}

    iteration = 0
    while poly_dict and iteration < max_iter:
        dom_ws = [w for w in poly_dict.keys() if all(x >= 0 for x in w)]
        if not dom_ws:
            break

        # O(N) Highest Weight Search
        def get_level(w):
            w_b = dynkin_slansky_to_bourbaki(rs.alg_str, w) if slansky else w
            return sum(np.array(w_b) @ inv_cartan)

        highest_w = max(dom_ws, key=get_level)
        coef = poly_dict.get(highest_w, 0)

        if coef == 0:
            break

        w_tuple = tuple(highest_w)
        chars[w_tuple] = chars.get(w_tuple, 0) + coef

        # O(1) Dictionary Subtraction
        rep = Representation(rs, highest_w, slansky=slansky)
        for weight, mult in rep.generate_full_weight_system(slansky=slansky):
            poly_dict[weight] = poly_dict.get(weight, 0) - coef * mult
            if poly_dict[weight] == 0:
                del poly_dict[weight]

        iteration += 1

    return chars


def higgs_bifundamental_character(
    u_rep_str, u_dynkin, v_rep_str, v_dynkin, x_vars_u, x_vars_v, slansky: bool = False
):
    r"""
    Evaluates the character polynomial for a bifundamental hypermultiplet.
    The character is given by $\chi_U \chi_{\bar{V}} + \chi_{\bar{U}} \chi_V$.
    """
    char_u = TFRep(u_rep_str, u_dynkin, x_vars_u, slansky=slansky)
    char_v = TFRep(v_rep_str, v_dynkin, x_vars_v, slansky=slansky)

    u_bar_dynkin = get_conjugate_weight(u_dynkin, u_rep_str, slansky=slansky)
    v_bar_dynkin = get_conjugate_weight(v_dynkin, v_rep_str, slansky=slansky)

    char_u_bar = TFRep(u_rep_str, u_bar_dynkin, x_vars_u, slansky=slansky)
    char_v_bar = TFRep(v_rep_str, v_bar_dynkin, x_vars_v, slansky=slansky)

    return char_u * char_v_bar + char_u_bar * char_v


def FindWeylMapping(poly_src, vars_src, poly_tgt, vars_tgt):
    r"""
    Determines the variable transformation from `vars_src` to `vars_tgt` that maps the character polynomial `poly_src` to `poly_tgt`.
    It extracts the exponent matrices for both polynomials and reconstructs the corresponding simple root bases to identify the permutation matrix.
    """
    import sympy as sp
    import numpy as np
    import itertools
    import random

    poly_src = sp.expand(poly_src)
    poly_tgt = sp.expand(poly_tgt)

    def extract_exponents(poly, variables):
        if poly.is_Add:
            terms = poly.args
        else:
            terms = [poly]

        exps = []
        for term in terms:
            e = []
            is_const = True
            powers_dict = term.as_powers_dict()
            for v in variables:
                p = powers_dict.get(v, 0)
                if p != 0:
                    is_const = False
                e.append(float(p))
            if not is_const:
                exps.append(e)

        # Remove duplicates
        unique_exps = []
        for e in exps:
            found = False
            for ue in unique_exps:
                if np.allclose(e, ue):
                    found = True
                    break
            if not found:
                unique_exps.append(e)
        return np.array(unique_exps)

    exps_src = extract_exponents(poly_src, vars_src)
    exps_tgt = extract_exponents(poly_tgt, vars_tgt)

    if len(exps_src) == 0 or len(exps_tgt) == 0:
        return None

    tgt_sorted = sorted([tuple(np.round(x, 6)) for x in exps_tgt])

    n_src = len(vars_src)
    n_tgt = len(vars_tgt)

    def get_simple_roots(roots):
        # Generate random t vector
        while True:
            t = np.array([random.uniform(-1, 1) for _ in range(roots.shape[1])])
            projs = roots.dot(t)
            if np.min(np.abs(projs)) >= 1e-5:
                break

        pos_roots = roots[projs > 0]

        # A root v is simple if it cannot be written as a sum of two positive roots.
        # i.e., there is no u in pos_roots such that v - u is also in pos_roots.
        simple = []
        for v in pos_roots:
            is_simple = True
            for u in pos_roots:
                if not np.allclose(u, v):
                    diff = v - u
                    # check if diff is in pos_roots
                    for pr in pos_roots:
                        if np.allclose(diff, pr):
                            is_simple = False
                            break
                if not is_simple:
                    break
            if is_simple:
                simple.append(v)
        return np.array(simple)

    basis_x = get_simple_roots(exps_src)
    basis_y = get_simple_roots(exps_tgt)

    if len(basis_x) != len(basis_y):
        return None

    # If the number of simple roots is less than the number of variables,
    # it means there are U(1) factors (which have 0 roots).
    # We augment the basis with the null space to make the matrix square and invertible.
    if len(basis_x) < n_src:
        try:
            null_x = [
                np.array(v.tolist(), dtype=float).flatten()
                for v in sp.Matrix(basis_x).nullspace()
            ]
            null_y = [
                np.array(v.tolist(), dtype=float).flatten()
                for v in sp.Matrix(basis_y).nullspace()
            ]
            if (
                len(null_x) + len(basis_x) == n_src
                and len(null_y) + len(basis_y) == n_tgt
            ):
                basis_x_aug = np.vstack([basis_x, np.array(null_x)])
                null_y_arr = np.array(null_y)
            else:
                return None
        except Exception:
            return None
    elif len(basis_x) == n_src and len(basis_y) == n_tgt:
        basis_x_aug = basis_x
        null_y_arr = np.empty((0, n_tgt))
    else:
        return None

    final_M = None
    num_roots = len(basis_y)
    for p_idx in itertools.permutations(range(num_roots)):
        basis_y_perm = basis_y[list(p_idx)]
        if len(null_y_arr) > 0:
            basis_y_aug = np.vstack([basis_y_perm, null_y_arr])
        else:
            basis_y_aug = basis_y_perm

        try:
            M = np.linalg.solve(basis_x_aug, basis_y_aug)
            # check if M maps exps_src to exps_tgt
            mapped = exps_src.dot(M)
            mapped_sorted = sorted([tuple(np.round(x, 6)) for x in mapped])
            if mapped_sorted == tgt_sorted:
                final_M = M
                break
        except np.linalg.LinAlgError:
            continue

    if final_M is None:
        return None

    # Construct rules: vars_src[i] -> prod vars_tgt[j] ** M[i, j]
    rules = {}
    for i in range(len(vars_src)):
        val = 1
        for j in range(len(vars_tgt)):
            power = final_M[i, j]
            if abs(power - round(power)) < 1e-6:
                power = int(round(power))
            else:
                power = sp.Rational(str(np.round(power, 6))).limit_denominator(100)
            val *= vars_tgt[j] ** power
        rules[vars_src[i]] = val
    return rules


def haar_measure(group_type: str, rank: int, epsilon: int = 0, vars_prefix: str = "z", slansky: bool = False):
    """
    Returns the Haar measure and the variables for the specified group.
    Implementation matches LieART positive roots mapping.

    Args:
        group_type: "U", "SU", "USp", "SO" (case insensitive).
        rank: Rank of the group (N).
        epsilon: 0 for SO(2N), 1 for SO(2N+1). Ignored for other groups.
        vars_prefix: Prefix for the fugacities (default 'z').
        slansky: If True, evaluates the Haar measure in the Slansky basis.

    Returns:
        (measure_expr, variables_list)
    """
    if group_type.upper() == "USP":
        group_type = "USp"
    else:
        group_type = group_type.upper()

    if group_type == "U" or group_type == "SU":
        # Create variables z_1 ... z_N
        vars_list = [sp.Symbol(f"{vars_prefix}_{i+1}") for i in range(rank)]
        # U(N) and SU(N) both have an SU(N) factor which corresponds to A_{N-1}.
        su_rank = rank - 1

        if su_rank == 0:
            # U(1) case, one variable
            return 1, vars_list

        alg_str = f"A{su_rank}"
        rs = RootSpace(alg_str)
        pos_roots = rs.get_positive_roots_dynkin()
        if slansky:
            pos_roots = [tuple(dynkin_bourbaki_to_slansky(alg_str, tuple(r))) for r in pos_roots]

        # We need su_rank variables for the Haar measure
        su_vars = vars_list[:su_rank]

        # fugroots = StarProduct[roots, fug]
        fugroots = StarProduct(pos_roots, su_vars)

        # result = Product[1 - fugroots[[i]]]
        measure = 1
        for fr in fugroots:
            measure *= 1 - fr

        return measure, vars_list

    elif group_type == "USp":
        vars_list = [sp.Symbol(f"{vars_prefix}_{i+1}") for i in range(rank)]
        if rank == 0:
            return 1, vars_list

        alg_str = f"C{rank}"
        rs = RootSpace(alg_str)
        pos_roots = rs.get_positive_roots_dynkin()
        if slansky:
            pos_roots = [tuple(dynkin_bourbaki_to_slansky(alg_str, tuple(r))) for r in pos_roots]
            
        fugroots = StarProduct(pos_roots, vars_list)

        measure = 1
        for fr in fugroots:
            measure *= 1 - fr

        return measure, vars_list

    elif group_type == "SO":
        vars_list = [sp.Symbol(f"{vars_prefix}_{i+1}") for i in range(rank)]
        if rank == 0:
            return 1, vars_list

        alg_fam = "B" if epsilon == 1 else "D"
        alg_str = f"{alg_fam}{rank}"
        rs = RootSpace(alg_str)
        pos_roots = rs.get_positive_roots_dynkin()
        if slansky:
            pos_roots = [tuple(dynkin_bourbaki_to_slansky(alg_str, tuple(r))) for r in pos_roots]
            
        fugroots = StarProduct(pos_roots, vars_list)

        measure = 1
        for fr in fugroots:
            measure *= 1 - fr

        return measure, vars_list

    raise NotImplementedError(
        f"Haar measure for {group_type} not yet supported in this way."
    )
