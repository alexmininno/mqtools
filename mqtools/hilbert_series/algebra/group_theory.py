import sympy as sp
from .lieart import RootSpace, StarProduct
from ..utils.laurent import FastLaurentPolynomial, fast_constant_term_product


def haar_measure(group_type: str, rank: int, vars_prefix: str = "z"):
    """
    Returns the Haar measure and the variables for the specified group.
    Implementation matches LieART positive roots mapping.

    Args:
        group_type: "U", "SU", "Sp", "SO" (case insensitive).
        rank: Rank of the group (N).
        vars_prefix: Prefix for the fugacities (default 'z').

    Returns:
        (measure_expr, variables_list)
    """
    group_type = group_type.upper()

    # Create variables z_1 ... z_N
    vars_list = [sp.Symbol(f"{vars_prefix}_{i+1}") for i in range(rank)]

    if group_type == "U" or group_type == "SU":
        # U(N) and SU(N) both have an SU(N) factor which corresponds to A_{N-1}.
        # For our Molien integration, we use the character of the SU(N) adjoint/fundamental reps.
        su_rank = rank - 1

        if su_rank == 0:
            # U(1) case
            if group_type == "U":
                # U(1) case, one variable
                if any(isinstance(v, FastLaurentPolynomial) for v in vars_list):
                   # Should not happen as input, but just for safety
                   pass
                return 1, vars_list
            return 1, vars_list

        rs = RootSpace(f"A{su_rank}")
        pos_roots = rs.get_positive_roots_dynkin()

        # We need su_rank variables for the Haar measure
        su_vars = vars_list[:su_rank]

        # fugroots = StarProduct[roots, fug]
        fugroots = StarProduct(pos_roots, su_vars)

        # result = Product[1 - fugroots[[i]]]
        measure = 1
        for fr in fugroots:
            measure *= 1 - fr

        return measure, vars_list

    raise NotImplementedError(
        f"Haar measure for {group_type} not yet supported in this way."
    )


def complex_integration(integrand_series, vars_list):
    """
    Performs the Molien integration for the Hilbert Series over the given variables.
    This effectively picks out the constant term (coefficient of x^0)
    in the LAURENT series for each variable by evaluating coeff(v, 0).

    Args:
        integrand_series: A sympy expression that represents the expanded series in `t`.
        vars_list: List of sympy symbols to integrate out.
    """
    # Assuming integrand_series is an expansion in `t`
    # We want to keep the term-by-term dependency on `t`.
    # A robust way is to isolate the constant term in z variables.

    t = sp.Symbol("t")

    print("DEBUG: [complex_integration] Starting integration.")
    # Extract the coefficients of t directly
    try:
        # Assuming integrand_series is already a series in t with .removeO() called.
        # It's a polynomial in t with rational functions as coefficients.
        t_poly = sp.Poly(integrand_series, t)
        coeffs = t_poly.coeffs()
        monoms = t_poly.monoms()
    except sp.PolynomialError:
        print(
            "DEBUG: [complex_integration] Polynomial creation failed, resorting to collect."
        )
        collected = sp.collect(integrand_series, t, evaluate=False)
        coeffs = []
        monoms = []
        for k_expr, coeff_expr in collected.items():
            if k_expr == 1:
                k_power = 0
            elif k_expr == t:
                k_power = 1
            elif isinstance(k_expr, sp.Pow) and k_expr.base == t:
                k_power = k_expr.exp
            else:
                continue
            coeffs.append(coeff_expr)
            monoms.append((k_power,))

    integrated_result = 0

    print(
        f"DEBUG: [complex_integration] Extracting constant term for {len(coeffs)} t-orders."
    )
    # For each order in t
    for idx, coeff_expr in enumerate(coeffs):
        k = monoms[idx][0]
        term_const = coeff_expr

        # Now extract constant term relative to all integration vars
        for var in vars_list:
            # We need the z^0 coefficient of term_const exactly.
            term_const = sp.expand(term_const).coeff(var, 0)

        integrated_result += term_const * (t**k)

    print("DEBUG: [complex_integration] Finished integration.")
    return integrated_result

def complex_integration_fast(haar_polys, pe_list, integrate_vars=None):
    """
    Fast version of complex integration using FastLaurentPolynomials.
    If integrate_vars is None, it integrates over ALL variables in haar_polys.
    Otherwise, it integrates only over the specified variables.
    """
    from ..utils.laurent import fast_constant_term_product, fast_partial_constant_term_product
    
    # haar_polys is typically a single poly if we pre-multiplied them.
    if isinstance(haar_polys, (list, tuple)):
        total_haar = haar_polys[0]
        for h in haar_polys[1:]:
            total_haar = total_haar * h
    else:
        total_haar = haar_polys
        
    if integrate_vars is None:
        integrate_vars = total_haar.vars
        
    # Get indices of variables to integrate over
    integrate_indices = [total_haar.var_map[v] for v in integrate_vars if v in total_haar.var_map]

    res_list = []
    for pe_n in pe_list:
        if pe_n is None:
            res_list.append(0)
        else:
            if len(integrate_indices) == len(total_haar.vars):
                val = fast_constant_term_product(total_haar, pe_n)
                # Final sanity check for lingering symbols if any
                if hasattr(val, 'free_symbols'):
                    lingering = [s for s in val.free_symbols if s in integrate_vars]
                    if lingering:
                        for s in lingering:
                            val = sp.expand(val).coeff(s, 0)
            else:
                # Partial integration
                val = fast_partial_constant_term_product(total_haar, pe_n, integrate_indices)
                
            res_list.append(val)
            
    return res_list
